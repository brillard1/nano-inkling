"""CPU-assisted experts at batch 1: the experts that do not fit on the GPU run on the CPU, where their weights already
are, so only hidden states cross PCIe (as llama.cpp's --n-cpu-moe, Fiddler, KTransformers).

Decode: a GPU pool holds the experts routed to most often per byte (placement); each layer's CPU experts run in
csrc/cpu_moe.cpp while the GPU runs the resident ones, the step captured as CUDA graphs cut at the host work. Prefill:
per chunk, each routed expert is resident, staged to the GPU (copied in pieces, converted to the kernels' layout) or run
on the CPU, as a cost model decides.

Environment: NANO_INKLING_CPU_ISA (auto | avx512 | avx2), NANO_INKLING_CPU_PREFETCH (bytes, 0 = off),
NANO_INKLING_STAGE_SRC (auto | pinned | bounce), NANO_INKLING_HOST_WEIGHTS (mmap | copy), NANO_INKLING_BUILD (where the
library is built), CXX.
"""

import atexit
import math
import contextlib
import ctypes
from dataclasses import dataclass, field
from functools import partial
import gc
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import struct
import subprocess
import time
import warnings

import numpy as np
import torch
from torch import Tensor

from nano_inkling.host_experts import GB, HostExperts, PageLocked
from nano_inkling.kernels import moe as moe_kernels
from nano_inkling.kernels import moe_w4
from nano_inkling.model import PackedExperts
from nano_inkling.weights import MXFP8Weight, NVFP4Weight

# ---- The CPU kernel library
PACKAGE_DIR = Path(__file__).resolve().parent  # nano_inkling/
ROOT = PACKAGE_DIR.parent
SRC = PACKAGE_DIR / "csrc" / "cpu_moe.cpp"

ISA_NAMES = {0: "none", 1: "avx2", 2: "avx512"}

NVFP4, MXFP8 = 0, 1

_INIT_ERRORS = {-1: "cm_init: unsupported model dimensions",
                -2: "the CPU experts need AVX2 + FMA + F16C (x86-64: Intel Haswell (2013) / AMD "
                    "Zen or newer) or AVX-512; this CPU has neither",
                -3: "NANO_INKLING_CPU_ISA=avx512, but this CPU has no AVX-512 F/BW/DQ/VL"}

_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
_VOID = None
# name: (argument types, return type). Pointers are passed as integers (address_of).
_SIGNATURES = {
    "cm_init": ([_I, _I, _I, _I, _I, _P, _I, _F, _F], _I),  # layers, E, H, I, threads, cpus, caps
    "cm_load_layer": ([_I, _I, _P, _P, _P, _P, _P, _P], _I),  # copy a layer's experts in
    "cm_set_layer": ([_I, _I, _P, _P, _P, _P, _P, _P], _I),  # use a layer's experts in place
    "cm_touch_layer": ([_I], ctypes.c_long),  # fault a layer in, thread by thread
    "cm_layer_ptr": ([_I, _I], _P),
    "cm_copy": ([_I, _P, _P, _P], _VOID),  # scattered memcpy on the threads
    "cm_visit": ([_I, _I, _P, _P, _P, _P, _P], _I),  # one token's CPU experts
    "cm_experts": ([_I, _I, _P, _P, _P, _P], _VOID),
    "cm_pairs": ([_I, _I, _P, _P, _P, _I, _P, _P], _VOID),  # many rows, grouped by expert
    "cm_set_prefetch": ([_I], _VOID),
    "cm_isa": ([], _I),
    "cm_isa_max": ([], _I),
    "cm_set_isa": ([_I], _I),
    "cm_shutdown": ([], _VOID),
}

_LIB: ctypes.CDLL | None = None


def init_error(rc: int) -> str:
    return _INIT_ERRORS.get(rc, f"cm_init failed ({rc})")


def build_library() -> Path:
    src = SRC.read_bytes()
    tag = hashlib.sha1(src + os.uname().nodename.encode()).hexdigest()[:12]
    out = Path(os.environ.get("NANO_INKLING_BUILD", ROOT / ".build")) / f"libcpu_moe_{tag}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        # renamed when complete: safe for parallel builds
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        cmd = [os.environ.get("CXX", "g++"), "-O3", "-mtune=native", "-std=c++17", "-fPIC",
               "-shared", "-pthread", str(SRC), "-o", str(tmp)]
        subprocess.run(cmd, check=True)
        tmp.rename(out)
    return out


def load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(build_library()))
        for name, (argtypes, restype) in _SIGNATURES.items():
            function = getattr(lib, name)
            function.argtypes = argtypes
            function.restype = restype
        atexit.register(lib.cm_shutdown)  # join the worker threads (else std::terminate at exit)
        _LIB = lib
    return _LIB


def address_of(t) -> int:
    return t.data_ptr() if isinstance(t, Tensor) else t.ctypes.data


_lib = load_library
_ptr = address_of


# ---- Host memory: the mapped checkpoint, RAM limits
PAGE = mmap.PAGESIZE

_DTYPES = {"U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16,
           "F16": torch.float16, "F32": torch.float32, "I32": torch.int32, "I64": torch.int64}


def page_floor(address: int) -> int:
    return address // PAGE * PAGE


def page_ceil(address: int) -> int:
    return -(-address // PAGE) * PAGE


def host_view(address: int, nbytes: int) -> Tensor:
    if nbytes == 0:
        return torch.empty(0, dtype=torch.uint8)
    return torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(address), dtype=torch.uint8)


class MappedCheckpoint:
    """A safetensors file mapped read-only: tensors are views into the OS page cache.

    Never write through them.
    """

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as fh:
            header_size = struct.unpack("<Q", fh.read(8))[0]
            self.header = json.loads(fh.read(header_size))
            self.header.pop("__metadata__", None)
            self.data_start = 8 + header_size
            self.mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._array = np.frombuffer(self.mm, dtype=np.uint8)
        self.base = self._array.ctypes.data  # address of the file's first byte
        self.size = len(self.mm)

    def keys(self):
        return self.header.keys()

    def info(self, name: str) -> tuple[int, int, torch.dtype, tuple]:
        entry = self.header[name]
        start, end = entry["data_offsets"]
        address = self.base + self.data_start + start
        return address, end - start, _DTYPES[entry["dtype"]], tuple(entry["shape"])

    def tensor(self, name: str) -> Tensor:
        address, nbytes, dtype, shape = self.info(name)
        return host_view(address, nbytes).view(dtype).view(shape)

    def advise(self, address: int, nbytes: int, advice: int) -> None:
        start = page_floor(address - self.base)
        end = min(self.size, page_ceil(address - self.base + nbytes))
        if end > start:
            self.mm.madvise(advice, start, end - start)

    def drop_cache(self, address: int, nbytes: int) -> None:
        with open(self.path, "rb") as fh:
            os.posix_fadvise(fh.fileno(), address - self.base, nbytes, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        self._array = None
        self.mm.close()


def merged_ranges(ranges: list[tuple[int, int]], gap: int = 2 << 20) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for address, nbytes in sorted(ranges):
        start, end = page_floor(address), page_ceil(address + nbytes)
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end - start) for start, end in merged]


def _cgroup_limits():
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().split("\n")
    except OSError:
        return
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if "memory" in controllers.split(","):  # cgroup v1
            root, name = Path("/sys/fs/cgroup/memory"), "memory.limit_in_bytes"
        elif controllers == "":  # cgroup v2
            root, name = Path("/sys/fs/cgroup"), "memory.max"
        else:
            continue
        group = root / path.lstrip("/")
        while True:
            try:
                value = (group / name).read_text().strip()
                if value.isdigit():  # v2 writes "max" for no limit
                    yield int(value)
            except OSError:
                pass
            if group == root or group == group.parent:
                break
            group = group.parent


def ram_limit_bytes() -> int:
    with open("/proc/meminfo") as f:
        limit = next((int(line.split()[1]) * 1024 for line in f if line.startswith("MemTotal:")), None)
    for value in _cgroup_limits():
        limit = min(limit, value) if limit else value
    return limit or 0


def clear_cuda_last_error() -> int:
    paths = []
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.rstrip("\n").split(maxsplit=5)
            if len(parts) == 6 and "libcudart.so" in parts[5]:
                path = parts[5].removesuffix(" (deleted)")
                if path not in paths:
                    paths.append(path)
    paths.sort(key=lambda p: not ("torch" in p or "cuda_runtime" in p))
    for path in paths or ["libcudart.so.12"]:
        try:
            return int(ctypes.CDLL(path).cudaGetLastError())
        except (OSError, AttributeError):
            continue
    return -1


# ---- Checkpoint bytes -> the GPU kernels' layouts (on the GPU)
def convert_experts(fmt: int, I: int, H: int, src: dict, dst: dict, j: int) -> None:
    """k experts' checkpoint bytes src {"w13", "s13", "w2", "s2"} (uint8 [k, rows, bytes]) -> experts j .. j + k - 1
    of the stacks dst {"gate_up", "down"}; I is the experts' intermediate size, H the hidden size."""
    gate_up, down = dst["gate_up"], dst["down"]
    if fmt == NVFP4:  # (global scales are not touched)
        moe_kernels.tile_nvfp4_experts(src, gate_up, down, j, I, H)
        return
    k = src["w13"].shape[0]
    gate_up.data[j : j + k].view(torch.uint8).view(k, 2, I, H).copy_(src["w13"].view(k, I, 2, H).transpose(1, 2))
    gate_up.block_scale[j : j + k].view(k, 2, I, H // 32).copy_(src["s13"].view(k, I, 2, H // 32).transpose(1, 2))
    down.data[j : j + k].view(torch.uint8).copy_(src["w2"].view(k, H, I))
    down.block_scale[j : j + k].copy_(src["s2"].view(k, H, I // 32))


# ---- One layer's experts in host memory
RAW_KEYS = ("w13", "s13", "w2", "s2")
GPU_ALIGN = 256  # bytes: raw tensors in a piece, fields of a staged expert
MAX_PIECE_EXPERTS = 127  # local expert ids stay below 128 (DROPPED is 127)
PIECE_MB = 64  # a piece: at least this many MB (or one expert)


def align(nbytes: int, to: int = GPU_ALIGN) -> int:
    return -(-nbytes // to) * to


@dataclass
class HostLayer:
    fmt: int  # NVFP4 or MXFP8
    hidden: int  # H
    inter: int  # I, the experts' intermediate size
    n_experts: int
    raw: dict[str, tuple[int, int]]  # raw key -> (address, bytes) of all experts
    dtypes: dict[str, torch.dtype]  # raw key -> dtype
    global_scale: dict[str, Tensor]  # "w13", "w2" -> [E] fp32 (ones for MXFP8)
    global_scale_gpu: dict[str, Tensor] = field(default_factory=dict)

    @property
    def raw_per_expert(self) -> dict[str, int]:
        return {key: nbytes // self.n_experts for key, (_, nbytes) in self.raw.items()}

    @property
    def bytes_per_expert(self) -> float:
        nbytes = sum(n for _, n in self.raw.values())
        if self.fmt == NVFP4:
            nbytes += self.global_scale["w13"].nbytes + self.global_scale["w2"].nbytes
        return nbytes / self.n_experts

    def gpu_fields(self) -> list[tuple[str, str, tuple, torch.dtype]]:
        H, I, dt = self.hidden, self.inter, self.dtypes
        if self.fmt == NVFP4:
            return [("gate_up", "packed", (2 * I, H // 2), dt["w13"]),
                    ("gate_up", "block_scale", (2 * I, H // 16), dt["s13"]),
                    ("gate_up", "global_scale", (), torch.float32), ("down", "packed", (H, I // 2), dt["w2"]),
                    ("down", "block_scale", (H, I // 16), dt["s2"]), ("down", "global_scale", (), torch.float32)]
        return [("gate_up", "data", (2 * I, H), dt["w13"]), ("gate_up", "block_scale", (2 * I, H // 32), dt["s13"]),
                ("down", "data", (H, I), dt["w2"]), ("down", "block_scale", (H, I // 32), dt["s2"])]

    def field_bytes(self) -> list[int]:
        return [math.prod(shape) * dtype.itemsize for _, _, shape, dtype in self.gpu_fields()]

    def make_weights(self, tensors: dict[tuple[str, str], Tensor]) -> dict:
        cls = NVFP4Weight if self.fmt == NVFP4 else MXFP8Weight
        weights = {}
        for which in ("gate_up", "down"):
            fields = {name: t for (w, name), t in tensors.items() if w == which}
            weights[which] = cls(**fields)
            if cls is NVFP4Weight:
                weights[which].tiled = True
        return weights

    def empty_gpu_weights(self, n_experts: int, device) -> dict:
        return self.make_weights({(which, name): torch.empty((n_experts, *shape), dtype=dtype, device=device)
                                  for which, name, shape, dtype in self.gpu_fields()})

    def piece_layout(self, k: int) -> tuple[dict[str, int], int]:
        offsets, size = {}, 0
        for key in RAW_KEYS:
            offsets[key] = size
            size += align(k * self.raw_per_expert[key])
        return offsets, size

    def experts_per_piece(self, piece_bytes: int) -> int:
        k = 0
        while k < MAX_PIECE_EXPERTS and self.piece_layout(k + 1)[1] <= piece_bytes:
            k += 1
        return k

    def min_piece_bytes(self) -> int:
        return max(PIECE_MB << 20, self.piece_layout(1)[1])

    def raw_views(self, piece: Tensor, k: int) -> dict[str, Tensor]:
        offsets, _ = self.piece_layout(k)
        per_expert = self.raw_per_expert
        rows = {"w13": 2 * self.inter, "s13": 2 * self.inter, "w2": self.hidden, "s2": self.hidden}
        return {key: piece[offsets[key] : offsets[key] + k * per_expert[key]].view(k, rows[key], -1)
                for key in RAW_KEYS}

    def piece_copies(self, ids: np.ndarray, base: int) -> tuple[list[tuple[int, int, int]], int]:
        offsets, size = self.piece_layout(len(ids))
        per_expert = self.raw_per_expert
        copies, position = [], 0
        for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
            first, n = int(run[0]), len(run)
            for key in RAW_KEYS:
                destination = base + offsets[key] + position * per_expert[key]
                source = self.raw[key][0] + first * per_expert[key]
                copies.append((destination, source, n * per_expert[key]))
            position += n
        return copies, size

    def copy_to_gpu(self, ids: np.ndarray, weights: dict, device) -> None:
        piece_bytes = self.min_piece_bytes()
        per_piece = self.experts_per_piece(piece_bytes)
        scratch = torch.empty(piece_bytes, dtype=torch.uint8, device=device)
        base = scratch.data_ptr()
        for i in range(0, len(ids), per_piece):
            part = ids[i : i + per_piece]
            copies, _ = self.piece_copies(part, base)
            for destination, source, nbytes in copies:
                start = destination - base
                scratch[start : start + nbytes].copy_(host_view(source, nbytes))
            convert_experts(self.fmt, self.inter, self.hidden, self.raw_views(scratch, len(part)), weights, i)
        if self.fmt == NVFP4:
            idx = torch.from_numpy(np.asarray(ids, dtype=np.int64)).to(device)
            for which, key in (("gate_up", "w13"), ("down", "w2")):
                weights[which].global_scale[: len(ids)].copy_(self.global_scale_gpu[key].index_select(0, idx))
        torch.cuda.synchronize()
        del scratch


# ---- Placement (decode) and the CPU / staged split (prefill)
DEFAULT_COUNTS = PACKAGE_DIR / "data" / "expert_counts.npz"
# Added to every count: experts never routed to on the reference text go last, in a stable order.
UNSEEN_PRIOR = 1e-3


def placement(mode: str, counts: np.ndarray, bytes_per_expert: list[float], budget: float,
              core: set[int]) -> np.ndarray:
    """bool [layers, experts]: which experts live on the GPU, within a budget in bytes."""
    n_layers, n_experts = counts.shape
    on_gpu = np.zeros((n_layers, n_experts), dtype=bool)
    if mode == "freq":
        # greedy: most routed per byte first, skipping experts that no longer fit
        score = (counts + UNSEEN_PRIOR) / np.asarray(bytes_per_expert)[:, None]
        used = 0.0
        for flat in np.argsort(-score, axis=None, kind="stable"):
            layer, e = divmod(int(flat), n_experts)
            if used + bytes_per_expert[layer] > budget:
                continue
            on_gpu[layer, e] = True
            used += bytes_per_expert[layer]
        return on_gpu
    if mode == "layers":
        layers = sorted(core) + [layer for layer in range(n_layers) if layer not in core]
    elif mode == "llamacpp":
        layers = list(range(n_layers - 1, -1, -1))
    else:
        raise ValueError(mode)
    used = 0.0
    for layer in layers:
        layer_bytes = n_experts * bytes_per_expert[layer]
        if used + layer_bytes > budget:
            break
        on_gpu[layer] = True
        used += layer_bytes
    return on_gpu


@dataclass
class PrefillCosts:
    cpu_fixed_s: dict[int, float]  # per format: CPU seconds per expert, + cpu_row_s per row
    cpu_row_s: dict[int, float]
    expert_bytes: dict[int, float]  # per format: bytes of one expert
    copy_bytes_per_s: float  # host -> GPU
    cpu_copy_bytes_per_s: float  # into the bounce buffer (inf when copies are direct)
    source: str  # the staging source they were measured with


def split_cpu_and_staged(counts: np.ndarray, candidates: np.ndarray, costs: PrefillCosts,
                         fmt: int) -> tuple[np.ndarray, np.ndarray]:
    """Experts not on the GPU -> (run on the CPU, staged to the GPU), both sorted.

    All start staged; the least-routed move to the CPU one by one while that lowers max(CPU time, copy time). The CPU
    also does the bounce copies of staged experts.
    """
    copy_s = costs.expert_bytes[fmt] / costs.copy_bytes_per_s
    cpu_copy_s = costs.expert_bytes[fmt] / costs.cpu_copy_bytes_per_s
    order = candidates[np.argsort(counts[candidates], kind="stable")]
    t_cpu, t_copy, n_cpu = cpu_copy_s * len(order), copy_s * len(order), 0
    for e in order:
        cpu_s = costs.cpu_fixed_s[fmt] + costs.cpu_row_s[fmt] * counts[e]
        new_cpu, new_copy = t_cpu + cpu_s - cpu_copy_s, t_copy - copy_s
        if max(new_cpu, new_copy) >= max(t_cpu, t_copy):
            break
        t_cpu, t_copy, n_cpu = new_cpu, new_copy, n_cpu + 1
    return np.sort(order[:n_cpu]), np.sort(order[n_cpu:])


# ---- Prefill
RAW_PIECES = 2  # raw pieces on the GPU: one is copied while the other is converted
BOUNCE_SLOTS = 4  # page-locked slots of the bounce ring
DEFAULT_STAGE_MB = 256  # staging buffer (two halves), when cfg.stage_mb is 0
HALF_ALIGN = 512
LOCAL_EXPERTS = 128  # local expert ids of a round or of the resident pool: 0 .. 127
DROPPED = 127  # the local id of a pair that is not in this round
MAX_ROUND_EXPERTS = MAX_PIECE_EXPERTS  # = DROPPED: a round's ids stay below it
MAX_MAPS = 16  # local-id maps per chunk: the resident pool + up to 15 rounds
PLAN_SLACK = 4096  # spare bytes in the page-locked plan buffer
MANY_ROWS = 1 << 20  # ask the MoE kernels for their path for long chunks
BOUNCE_CPU_CHUNK = 8  # bounce: CPU experts run between two staged pieces
SUM_BLOCK = 256  # columns per program of the kernel that sums the top-k outputs
CUDA_HOST_REGISTER_READ_ONLY = 8
REGISTER_GAP = 2 << 20  # mapped checkpoint: register ranges closer than this as one

# Cost measurement: CPU experts of 1 and 64 rows; staging of 8 pieces; best of the timed repeats.
COST_EXPERTS, COST_ROWS, COST_REPEATS = 8, (1, 64), 6
STAGE_PIECES, STAGE_REPEATS = 8, 3
MIN_SECONDS = 1e-9


class PinnedScratch:
    def __init__(self):
        self.memory: PageLocked | None = None

    def get(self, nbytes: int) -> Tensor:
        size = 0 if self.memory is None else self.memory.buf.numel()
        if size < nbytes:
            torch.cuda.synchronize()  # the GPU may still be reading the old buffer
            self.memory = None
            self.memory = PageLocked(max(nbytes, 2 * size))
        return self.memory.buf[:nbytes]


@dataclass
class ChunkPlan:
    counts: np.ndarray  # [E] rows routed to each expert
    resident: np.ndarray  # [E] bool: in the GPU pool
    cpu_experts: np.ndarray  # sorted ids run on the CPU
    rounds: list[np.ndarray]  # staged ids, one array per round
    maps: np.ndarray  # [1 + rounds, E] int32: local id (or DROPPED) in the pool, each round
    pairs: np.ndarray  # (row * top_k + k) of the CPU pairs, grouped by expert
    group_ids: np.ndarray | None = None  # int32 cpu_experts, for the library
    group_start: np.ndarray | None = None  # per CPU expert: the first of its pairs
    group_len: np.ndarray | None = None  # ... and how many


def new_stats() -> dict:
    return dict(visits=0, cpu_pairs=0, cpu_experts=0, staged_experts=0, staged_bytes=0, resident_pairs=0, cpu_s=0.0,
                wait_s=0.0, route_wait_s=0.0, copy_s=0.0, stall_s=0.0, host_s=0.0, moe_host_s=0.0)


class PrefillStaging:
    def __init__(self, experts):
        self.experts = experts
        self.registered: list[int] = []  # host addresses registered with CUDA
        self.source = self._choose_source(experts.cfg.stage_src)
        self.copy_stream = torch.cuda.Stream()
        # conversions on a high-priority stream, so the next copy never waits long for a raw piece
        self.convert_stream = torch.cuda.Stream(priority=-1)
        self.half_free = [torch.cuda.Event(), torch.cuda.Event()]
        self.costs: PrefillCosts | None = None
        self.plan_buffer, self.x_buffer, self.y_buffer = (PinnedScratch(), PinnedScratch(), PinnedScratch())
        self.piece_bytes = max(layer.min_piece_bytes() for layer in experts.layers)
        if self.source == "bounce":
            self.ring = PageLocked(BOUNCE_SLOTS * self.piece_bytes)
            self.slot_done = [torch.cuda.Event() for _ in range(BOUNCE_SLOTS)]
            for event in self.slot_done:
                event.record()
            self.slot = 0
        self.buffer = self.raw_pieces = None
        self.stats = new_stats()

    def _choose_source(self, want: str) -> str:
        if want not in ("auto", "pinned", "bounce"):
            raise ValueError(f"stage_src={want!r}: 'auto', 'pinned' or 'bounce'")
        if want == "auto":
            want = "pinned" if self.experts.plenty else "bounce"
        if want == "pinned" and self._register_host_experts():
            return "pinned"
        return "bounce"

    def _register_host_experts(self) -> bool:
        mapped = self.experts.host_weights == "mmap"
        ranges = [r for layer in self.experts.layers for r in layer.raw.values()]
        flags = CUDA_HOST_REGISTER_READ_ONLY if mapped else 0
        cudart = torch.cuda.cudart()
        for address, nbytes in merged_ranges(ranges, gap=REGISTER_GAP if mapped else 0):
            if int(cudart.cudaHostRegister(address, nbytes, flags)) != 0:
                for registered in self.registered:
                    cudart.cudaHostUnregister(registered)
                self.registered = []
                # clear CUDA's sticky last error, else PyTorch raises it after its next launch
                if clear_cuda_last_error() == -1:
                    warnings.warn("cudaHostRegister failed and libcudart was not found to clear its error; set "
                                  "NANO_INKLING_STAGE_SRC=bounce if the next CUDA call fails")
                torch.cuda.synchronize()
                return False
            self.registered.append(address)
        return True

    def begin(self, stage_mb: int) -> None:
        experts = self.experts
        half = ((stage_mb or DEFAULT_STAGE_MB) << 20) // 2 // HALF_ALIGN * HALF_ALIGN
        piece = self.piece_bytes
        self.half_bytes = half
        self.buffer = torch.empty(2 * half + RAW_PIECES * piece, dtype=torch.uint8, device=experts.device)
        self.raw_pieces = [self.buffer[2 * half + i * piece : 2 * half + (i + 1) * piece] for i in range(RAW_PIECES)]
        self.raw_free = [torch.cuda.Event() for _ in range(RAW_PIECES)]
        for event in self.raw_free:
            event.record()
        self.next_raw = 0
        staged_bytes = [sum(align(nbytes) for nbytes in layer.field_bytes()) for layer in experts.layers]
        self.round_experts = [min(MAX_ROUND_EXPERTS, half // b - 1) for b in staged_bytes]
        self.piece_experts = [layer.experts_per_piece(piece) for layer in experts.layers]
        need = max(-(-experts.E // (MAX_MAPS - 1)) + 1, 2) * max(staged_bytes)
        if half < need:
            raise ValueError(f"stage_mb={stage_mb} is too small: needs at least {2 * need / 2**20:.0f} MB (two halves "
                             "of 1/15 of a layer's experts each)")
        assert min(self.piece_experts) >= 1
        self.round = 0
        for event in self.half_free:
            event.record()
        if self.costs is None:
            self.costs = self.measure_costs()
        self.stats = new_stats()

    def end(self) -> None:
        torch.cuda.synchronize()
        self.buffer = self.raw_pieces = None
        torch.cuda.empty_cache()

    def carve(self, half: int, layer: int, k: int) -> dict:
        host = self.experts.layers[layer]
        region = self.buffer[half * self.half_bytes : (half + 1) * self.half_bytes]
        tensors, offset = {}, 0
        for (which, name, shape, dtype), nbytes in zip(host.gpu_fields(), host.field_bytes()):
            tensors[(which, name)] = region[offset : offset + nbytes * k].view(dtype).view(k, *shape)
            offset += align(nbytes * k)
        assert offset <= self.half_bytes
        return host.make_weights(tensors)

    def stage_piece(self, layer: int, ids: np.ndarray, weights: dict, j: int) -> None:
        host = self.experts.layers[layer]
        b = self.next_raw
        self.next_raw = (b + 1) % RAW_PIECES
        raw = self.raw_pieces[b]
        t0 = time.perf_counter()
        # wait until the previous conversion out of this raw piece is done
        self.copy_stream.wait_event(self.raw_free[b])
        if self.source == "pinned":
            base = raw.data_ptr()
            copies, _ = host.piece_copies(ids, base)
            with torch.cuda.stream(self.copy_stream):
                for destination, source, nbytes in copies:
                    start = destination - base
                    raw[start : start + nbytes].copy_(host_view(source, nbytes), non_blocking=True)
        else:
            self._copy_through_bounce(host, ids, raw, t0)
        copied = torch.cuda.Event()
        copied.record(self.copy_stream)
        self.convert_stream.wait_event(copied)
        with torch.cuda.stream(self.convert_stream):
            convert_experts(host.fmt, host.inter, host.hidden, host.raw_views(raw, len(ids)), weights, j)
            self.raw_free[b].record()
        self.stats["host_s"] += time.perf_counter() - t0

    def _copy_through_bounce(self, host, ids: np.ndarray, raw: Tensor, t0: float) -> None:
        s = self.slot
        self.slot = (s + 1) % BOUNCE_SLOTS
        slot = self.ring.buf[s * self.piece_bytes : (s + 1) * self.piece_bytes]
        copies, total = host.piece_copies(ids, slot.data_ptr())
        self.slot_done[s].synchronize()  # its previous piece has reached the GPU
        t1 = time.perf_counter()
        destinations, sources, sizes = (np.array([c[i] for c in copies], dtype=np.uint64) for i in range(3))
        self.experts.lib.cm_copy(len(copies), destinations.ctypes.data, sources.ctypes.data, sizes.ctypes.data)
        self.stats["stall_s"] += t1 - t0
        self.stats["copy_s"] += time.perf_counter() - t1
        with torch.cuda.stream(self.copy_stream):
            raw[:total].copy_(slot[:total], non_blocking=True)
            self.slot_done[s].record()

    def slot_free(self) -> bool:
        return self.source == "pinned" or self.slot_done[self.slot].query()

    @torch.no_grad()
    def measure_costs(self) -> PrefillCosts:
        """CPU time per expert for n rows = fixed + per_row * n, and the copy speeds."""
        experts = self.experts
        fixed, per_row, expert_bytes = {}, {}, {}
        for fmt in (NVFP4, MXFP8):
            layers = [i for i, layer in enumerate(experts.layers) if layer.fmt == fmt]
            if not layers:
                continue
            seconds = {n: self._time_cpu_experts(layers[0], n) for n in COST_ROWS}
            low, high = COST_ROWS
            per_row[fmt] = max((seconds[high] - seconds[low]) / (high - low), 0.0)
            fixed[fmt] = max(seconds[low] - per_row[fmt], 0.0)
            expert_bytes[fmt] = experts.bytes_per_expert[layers[0]]
        copy_bytes_per_s, cpu_copy_bytes_per_s = self._time_staging()
        return PrefillCosts(cpu_fixed_s=fixed, cpu_row_s=per_row, expert_bytes=expert_bytes,
                            copy_bytes_per_s=copy_bytes_per_s,
                            cpu_copy_bytes_per_s=cpu_copy_bytes_per_s, source=self.source)

    def _time_cpu_experts(self, layer: int, n_rows: int) -> float:
        experts, k = self.experts, COST_EXPERTS
        lengths = np.full(k, n_rows, dtype=np.int32)
        starts = (np.arange(k) * n_rows).astype(np.int32)
        x = torch.randn(k * n_rows, experts.H, dtype=torch.bfloat16)
        y = torch.empty(k * n_rows, experts.H, dtype=torch.float32)
        expert_sets = [np.arange(k * r, k * r + k, dtype=np.int32) % experts.E for r in range(COST_REPEATS)]
        experts.lib.cm_touch_layer(layer)
        best = float("inf")
        for r, ids in enumerate(expert_sets):
            t0 = time.perf_counter()
            experts.lib.cm_pairs(layer, k, address_of(ids), address_of(starts), address_of(lengths),
                                 k * n_rows, address_of(x.view(torch.int16)), address_of(y))
            if r > 0:  # the first is a warm-up
                best = min(best, time.perf_counter() - t0)
        return best / k

    def _time_staging(self) -> tuple[float, float]:
        experts, layer = self.experts, 0
        k = min(self.piece_experts[layer], self.round_experts[layer])
        weights = self.carve(0, layer, k)
        self.convert_stream.wait_event(self.half_free[0])
        nbytes = STAGE_PIECES * k * experts.bytes_per_expert[layer]
        best = (float("inf"), float("inf"), float("inf"))  # (total, drain, CPU copy) seconds
        for r in range(STAGE_REPEATS):
            self.stats = new_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(STAGE_PIECES):
                self.stage_piece(layer, (np.arange(k) + i * k) % experts.E, weights, 0)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            if r > 0:  # the first is a warm-up
                best = min(best, (time.perf_counter() - t0, time.perf_counter() - t1, self.stats["copy_s"]))
        total_s, _, cpu_copy_s = best
        if self.source == "bounce":
            cpu_copy = nbytes / max(cpu_copy_s, MIN_SECONDS)
            # the GPU copies overlap the CPU copies but for the first piece's
            return nbytes / max(total_s - cpu_copy_s / STAGE_PIECES, MIN_SECONDS), cpu_copy
        return nbytes / max(total_s, MIN_SECONDS), float("inf")

    @torch.no_grad()
    def run_moe(self, layer: int, x: Tensor) -> Tensor:
        experts, stats = self.experts, self.stats
        host = experts.layers[layer]
        E, H, I, top_k = experts.E, experts.H, experts.I, experts.top_k
        device = experts.device
        t_start = time.perf_counter()
        x = x.contiguous()
        N = x.shape[0]

        # 1. Route on the GPU, read the routing on the host, and plan where each expert runs.
        w = experts.eng.model.layers[layer]
        idx, top_w = moe_kernels.route(x, w.router, w.router_bias)
        idx = idx.to(torch.int32).contiguous()
        pair_experts = idx.view(-1).long()
        top_w = top_w.float().contiguous()
        compute = torch.cuda.current_stream()
        plan_bytes = 2 * N * top_k * 4 + MAX_MAPS * E * 4 + MAX_MAPS * LOCAL_EXPERTS * 4 + PLAN_SLACK
        buf = self.plan_buffer.get(plan_bytes)
        routed = buf[: N * top_k * 4].view(torch.int32)
        routed.copy_(idx.view(-1), non_blocking=True)
        t0 = time.perf_counter()
        compute.synchronize()
        stats["route_wait_s"] += time.perf_counter() - t0
        plan = self._plan(layer, routed.numpy())

        # 2. Send the plan to the GPU, and the CPU pairs' rows to the host.
        maps, round_ids, pairs = self._upload(plan, buf, N * top_k * 4)
        h = torch.empty(N, top_k, I, device=device, dtype=torch.float16 if host.fmt == NVFP4 else torch.bfloat16)
        y = torch.empty(N, top_k, H, dtype=torch.bfloat16, device=device)
        n_pairs = len(plan.pairs)
        if n_pairs:
            pairs_gpu = pairs.to(device, non_blocking=True).long()
            x_cpu = self.x_buffer.get(n_pairs * H * 2).view(torch.bfloat16).view(n_pairs, H)
            x_cpu.copy_(x.index_select(0, pairs_gpu // top_k), non_blocking=True)
            x_sent = torch.cuda.Event()
            x_sent.record()

        # 3. The resident experts.
        path = moe_kernels._path_for(None, MANY_ROWS, "nvfp4" if host.fmt == NVFP4 else "mxfp8")
        x_kernel = x
        if path == "marlin_sorted":
            x_kernel = moe_w4.to_wg_order(x) if moe_w4.wgmma_available() else moe_w4.to_frag_order(x)
        n_resident = int(experts.n_resident[layer])
        resident_pairs = int(plan.counts[plan.resident].sum())
        if n_resident and resident_pairs:
            local = maps[0].index_select(0, pair_experts).view(N, top_k)
            self._sorted_pairs(x, x_kernel, local, n_resident, experts.pool[layer], h, y, path)
            stats["resident_pairs"] += resident_pairs

        # 4. Staged pieces and CPU experts, interleaved: stage when a ring slot is free.
        per_piece = self.piece_experts[layer]
        pieces = [(r, j) for r, ids in enumerate(plan.rounds) for j in range(0, len(ids), per_piece)]
        n_cpu = len(plan.cpu_experts)
        chunk = BOUNCE_CPU_CHUNK if self.source == "bounce" else max(1, n_cpu)
        cpu_chunks = [(a, min(a + chunk, n_cpu)) for a in range(0, n_cpu, chunk)]
        if n_pairs:
            y_cpu = self.y_buffer.get(n_pairs * H * 4).view(torch.float32).view(n_pairs, H)
        open_rounds = {}  # round -> (half, weights)
        next_piece = next_chunk = 0
        x_ready = False
        while next_piece < len(pieces) or next_chunk < len(cpu_chunks):
            stage_now = next_piece < len(pieces) and (next_chunk >= len(cpu_chunks) or self.slot_free())
            if stage_now:
                r, j = pieces[next_piece]
                next_piece += 1
                ids = plan.rounds[r]
                if j == 0:
                    open_rounds[r] = self._open_round(layer, len(ids), round_ids[r, : len(ids)])
                half, weights = open_rounds[r]
                self.stage_piece(layer, ids[j : j + per_piece], weights, j)
                if j + per_piece >= len(ids):  # the round is complete: run it
                    done = torch.cuda.Event()
                    done.record(self.convert_stream)
                    compute.wait_event(done)
                    local = maps[1 + r].index_select(0, pair_experts).view(N, top_k)
                    self._sorted_pairs(x, x_kernel, local, len(ids), weights, h, y, path)
                    self.half_free[half].record()
                    stats["staged_experts"] += len(ids)
                    stats["staged_bytes"] += len(ids) * experts.bytes_per_expert[layer]
                continue
            a, b = cpu_chunks[next_chunk]
            next_chunk += 1
            t0 = time.perf_counter()
            if not x_ready:
                x_sent.synchronize()
                x_ready = True
            t1 = time.perf_counter()
            self._run_cpu_chunk(layer, plan, a, b, x_cpu, y_cpu)
            stats["wait_s"] += t1 - t0
            stats["cpu_s"] += time.perf_counter() - t1

        # 5. The CPU's outputs into y, then the weighted sum over each token's top_k outputs.
        if n_pairs:
            stats["cpu_pairs"] += n_pairs
            stats["cpu_experts"] += n_cpu
            y.view(N * top_k, H).index_copy_(0, pairs_gpu, y_cpu.to(device, non_blocking=True).to(torch.bfloat16))
        stats["visits"] += 1
        stats["moe_host_s"] += time.perf_counter() - t_start
        out = torch.empty(N, H, dtype=torch.bfloat16, device=device)
        moe_kernels._sum_slots_kernel[(N, H // SUM_BLOCK)](
            y, top_w, out, N=H, TOP_K=top_k, BLOCK_N=SUM_BLOCK, WEIGHTED=True)
        return out

    def _plan(self, layer: int, routed: np.ndarray) -> ChunkPlan:
        experts = self.experts
        E = experts.E
        counts = np.bincount(routed, minlength=E)
        resident = experts.on_gpu[layer].astype(bool)
        candidates = np.flatnonzero((counts > 0) & ~resident)
        if len(candidates):
            cpu, staged = split_cpu_and_staged(counts, candidates, self.costs, experts.layers[layer].fmt)
        else:
            cpu, staged = candidates, candidates
        k = self.round_experts[layer]
        rounds = [staged[i : i + k] for i in range(0, len(staged), k)]
        maps = np.full((1 + len(rounds), E), DROPPED, dtype=np.int32)
        if experts.n_resident[layer]:
            maps[0][resident] = experts.table_host[layer][resident]
        for r, ids in enumerate(rounds):
            maps[1 + r][ids] = np.arange(len(ids), dtype=np.int32)
        plan = ChunkPlan(counts, resident, cpu, rounds, maps, pairs=np.zeros(0, dtype=np.int32))
        if len(cpu):
            is_cpu = np.zeros(E, dtype=bool)
            is_cpu[cpu] = True
            selected = np.flatnonzero(is_cpu[routed])
            plan.pairs = selected[np.argsort(routed[selected], kind="stable")].astype(np.int32)
            plan.group_ids = cpu.astype(np.int32)
            plan.group_len = counts[cpu].astype(np.int32)
            plan.group_start = (np.cumsum(plan.group_len) - plan.group_len).astype(np.int32)
        return plan

    def _upload(self, plan: ChunkPlan, buf: Tensor, offset: int) -> tuple[Tensor, Tensor, Tensor]:
        E = self.experts.E
        maps = plan.maps
        host_maps = buf[offset : offset + maps.nbytes].view(torch.int32)
        host_maps.copy_(torch.from_numpy(maps.reshape(-1)))
        assert maps.nbytes <= MAX_MAPS * E * 4 and len(plan.rounds) <= MAX_MAPS, (
            "too many staging rounds for the map buffer")
        offset += MAX_MAPS * E * 4
        round_ids = np.zeros((max(1, len(plan.rounds)), LOCAL_EXPERTS), dtype=np.int32)
        for r, ids in enumerate(plan.rounds):
            round_ids[r, : len(ids)] = ids
        host_rounds = buf[offset : offset + round_ids.nbytes].view(torch.int32)
        host_rounds.copy_(torch.from_numpy(round_ids.reshape(-1)))
        offset += MAX_MAPS * LOCAL_EXPERTS * 4
        host_pairs = buf[offset : offset + len(plan.pairs) * 4].view(torch.int32)
        host_pairs.copy_(torch.from_numpy(plan.pairs))
        device = self.experts.device
        maps_gpu = host_maps.to(device, non_blocking=True).view(-1, E)
        rounds_gpu = host_rounds.to(device, non_blocking=True).view(-1, LOCAL_EXPERTS).long()
        return maps_gpu, rounds_gpu, host_pairs

    def _open_round(self, layer: int, k: int, ids_gpu: Tensor) -> tuple[int, dict]:
        half = self.round % 2
        self.round += 1
        weights = self.carve(half, layer, k)
        self.convert_stream.wait_event(self.half_free[half])
        host = self.experts.layers[layer]
        if host.fmt == NVFP4:
            for which, key in (("gate_up", "w13"), ("down", "w2")):
                torch.index_select(host.global_scale_gpu[key], 0, ids_gpu, out=weights[which].global_scale)
        return half, weights

    def _run_cpu_chunk(self, layer: int, plan: ChunkPlan, a: int, b: int, x_cpu: Tensor, y_cpu: Tensor) -> None:
        H = self.experts.H
        start, length = plan.group_start, plan.group_len
        row0, row1 = int(start[a]), int(start[b - 1] + length[b - 1])
        ids = plan.group_ids[a:b]
        lengths = length[a:b]
        starts = (start[a:b] - row0).astype(np.int32)
        x_rows = x_cpu.view(torch.int16).data_ptr() + 2 * H * row0  # bf16 rows
        y_rows = y_cpu.data_ptr() + 4 * H * row0  # fp32 rows
        self.experts.lib.cm_pairs(layer, b - a, address_of(ids), address_of(starts),
                                  address_of(lengths), row1 - row0, x_rows, y_rows)

    def _sorted_pairs(self, x: Tensor, x_kernel: Tensor, local: Tensor, n_local: int, weights: dict,
                      h: Tensor, y: Tensor, path: str) -> None:
        H, I, top_k = self.experts.H, self.experts.I, self.experts.top_k
        wg, sg, gg, nvfp4, fmt = moe_kernels._packed_views(weights["gate_up"])
        wd, sd, gd, _, _ = moe_kernels._packed_views(weights["down"])
        t1 = moe_kernels._tiles("gate_up", path, fmt, I, H)
        t2 = moe_kernels._tiles("down", path, fmt, H, I)
        block_ms = tuple(dict.fromkeys((t1["BLOCK_M"], t2["BLOCK_M"])))
        order, tables = moe_kernels.align_by_expert(local, LOCAL_EXPERTS, block_ms)
        if n_local < LOCAL_EXPERTS:
            for blocks, _ in tables.values():
                blocks[0].masked_fill_(blocks[0] >= n_local, -1)  # skip the other experts' blocks
        (b1, nb1), (b2, nb2) = tables[t1["BLOCK_M"]], tables[t2["BLOCK_M"]]
        N = x.shape[0]
        if path == "marlin_sorted":
            launch = moe_w4.launch_wgmma if moe_w4.wgmma_available() else moe_w4.launch_sorted
            launch(0, x_kernel, order, b1, nb1, wg, sg, gg, h)
            launch(1, h.view(N * top_k, I), order, b2, nb2, wd, sd, gd, y)
        else:
            moe_kernels._gate_up_sorted_kernel[(I // t1["BLOCK_N"], nb1)](
                x, order, b1, nb1, wg, sg, gg, h, K=H, I=I, TOP_K=top_k, NVFP4=nvfp4,
                GATE_CAP=moe_kernels.GATE_SOFTCAP, UP_CAP=moe_kernels.UP_SOFTCAP, **t1)
            moe_kernels._down_sorted_kernel[(H // t2["BLOCK_N"], nb2)](
                h, order, b2, nb2, wd, sd, gd, y, K=I, N=H, TOP_K=top_k, NVFP4=nvfp4, **t2)


# ---- The backend
# RAM to spare beyond the host experts: then they are faulted in at load, and stage_src="auto" registers them with CUDA
# ("pinned").
PLENTY_GB = 8.0
EXPERT_TENSOR = "model.llm.layers.{layer}.mlp.experts.{which}_weight"
LAYER_RE = re.compile(r"model\.llm\.layers\.(\d+)\.")
VISIT_ALIGN = 256
NOT_RESIDENT = -1
ANY_SLOT = 0  # stands in for a CPU expert's slot in the GPU kernel (its weight there is 0)
# The resident experts run on the GEMV path: every row computed as in decoding, any slot count.
RESIDENT_PATH = "gemv"


def _env_default(name: str, default: str):
    return field(default_factory=partial(os.environ.get, name, default))


@dataclass(frozen=True)
class CpuExpertsConfig:
    budget_gb: float = 0.0  # GB of GPU memory for resident experts; 0 = every expert on the CPU
    placement: str = "freq"  # "freq" | "layers" | "llamacpp" (see placement)
    counts: str = str(DEFAULT_COUNTS)
    threads: int = 0  # 0 = one per CPU this process may run on
    embed_on_host: bool = False  # the embedding table in host memory (decode steps of 1 row)
    prefill: str = "batched"  # "batched" (CPU and staged experts per chunk) | "decode"
    prefill_chunk: int = 4096
    stage_mb: int = 0  # prefill staging buffer on the GPU; 0 = 256
    # "mmap" (read in place from the mapped checkpoint) | "copy" (into the library's memory)
    host_weights: str = _env_default("NANO_INKLING_HOST_WEIGHTS", "mmap")
    stage_src: str = _env_default("NANO_INKLING_STAGE_SRC", "auto")  # auto | pinned | bounce


class _NoGpuExperts:
    def __getattr__(self, name):
        raise RuntimeError("cpu_experts: the experts are in host memory; the MoE runs through "
                           "CpuExperts.moe / prefill_moe")


class CpuExperts(HostExperts):
    MAX_ROWS = 8  # rows of a step: 1 when decoding, up to 8 in a speculative verify block
    runs_prefill_moe = True

    def __init__(self, eng, ckpt, cfg: CpuExpertsConfig):
        self.eng, self.device, self.ckpt = eng, eng.device, ckpt
        model_cfg = eng.cfg
        self.E, self.top_k, self.H = model_cfg.n_experts, model_cfg.top_k, model_cfg.hidden_size
        self.core = set(range(model_cfg.loop_start, model_cfg.loop_end))
        self.plan = [layer for layer, _ in model_cfg.visit_plan()]
        if cfg.host_weights not in ("mmap", "copy"):
            raise ValueError(f"host_weights={cfg.host_weights!r}: 'mmap' or 'copy'")
        self.host_weights = cfg.host_weights
        self.lib = load_library()
        cpus = sorted(os.sched_getaffinity(0))
        self.threads = cfg.threads or len(cpus)
        torch.set_num_threads(1)  # the library's threads do the CPU work
        self.ram_limit = ram_limit_bytes()
        self.checkpoint = MappedCheckpoint(ckpt)
        self.L = 1 + max(int(m.group(1)) for name in self.checkpoint.keys() if (m := LAYER_RE.match(name)))
        self.I = self._init_library(cpus, model_cfg)
        self.layers: list[HostLayer] = [self._load_layer(layer) for layer in range(self.L)]
        if self.host_weights == "copy":
            self.checkpoint.close()
            self.checkpoint = None
        self.host_bytes = sum(n for layer in self.layers for _, n in layer.raw.values())
        self.plenty = self.ram_limit - self.host_bytes >= PLENTY_GB * GB
        if self.host_weights == "mmap" and self.plenty:
            # fault the mapped experts in now, each CPU thread its own rows (NUMA first touch)
            for layer in range(self.L):
                self.lib.cm_touch_layer(layer)
        for layer in self.layers:
            layer.global_scale_gpu = {key: g.to(self.device) for key, g in layer.global_scale.items()}
        self.bytes_per_expert = [layer.bytes_per_expert for layer in self.layers]
        self.host_gb = sum(self.bytes_per_expert) * self.E / GB
        self._allocate_visit_buffers()
        self.y_dev = torch.zeros(self.MAX_ROWS * self.H, dtype=torch.float32, device=self.device)
        self.inputs_sent = torch.cuda.Event()  # the routing and hidden states are in host memory
        self.embed_host = None
        self.pool: list[dict | None] = []  # per layer: resident weight stacks, or None
        self.pool_packed: list[dict | None] = []  # ... as PackedExperts
        self.staging: PrefillStaging | None = None
        self.cfg, self.configured = cfg, False  # the pool is built at the first step or configure()
        self.n_resident = np.zeros(self.L, dtype=np.int64)
        self.pool_gb = 0.0
        self.reset()

    def _init_library(self, cpus: list[int], model_cfg) -> int:
        w13 = self.checkpoint.info(EXPERT_TENSOR.format(layer=0, which="w13"))
        inter = w13[3][1] // 2  # w13 [E, 2I, .]
        cpu_list = (ctypes.c_int * len(cpus))(*cpus)
        rc = self.lib.cm_init(self.L, self.E, self.H, inter, self.threads, cpu_list, len(cpus),
                              float(model_cfg.gate_softcap), float(model_cfg.up_softcap))
        if rc != 0:
            raise RuntimeError(init_error(rc))
        self.isa = ISA_NAMES[self.lib.cm_isa()]
        self.lib.cm_set_prefetch(int(os.environ.get("NANO_INKLING_CPU_PREFETCH", "0")))
        return inter

    def _load_layer(self, layer: int) -> HostLayer:
        ck, lib = self.checkpoint, self.lib
        info, global_scale = {}, {}
        for which in ("w13", "w2"):
            name = EXPERT_TENSOR.format(layer=layer, which=which)
            info[which] = ck.info(name)
            info["s" + which[1:]] = ck.info(name + "_scale")
            if info[which][2] == torch.uint8:  # NVFP4 (two codes per byte): amax / denominator
                amax = ck.tensor(name + "_amax").float()
                denominator = ck.tensor(name + "_outer_scale_denominator").float()
                global_scale[which] = (amax / denominator).reshape(-1).contiguous()
        fmt = NVFP4 if info["w13"][2] == torch.uint8 else MXFP8
        ones = torch.ones(self.E)
        g13, g2 = global_scale.get("w13", ones), global_scale.get("w2", ones)
        addresses = [info[key][0] for key in RAW_KEYS]
        if self.host_weights == "copy":
            rc = lib.cm_load_layer(layer, fmt, *addresses, address_of(g13), address_of(g2))
            assert rc == 0, "cm_load_layer: out of host memory"
            for key in RAW_KEYS:  # the file's pages are no longer needed
                ck.advise(info[key][0], info[key][1], mmap.MADV_DONTNEED)
                ck.drop_cache(info[key][0], info[key][1])
            addresses = [lib.cm_layer_ptr(layer, i) for i in range(len(RAW_KEYS))]
        else:
            lib.cm_set_layer(layer, fmt, *addresses, address_of(g13), address_of(g2))
        return HostLayer(fmt=fmt, hidden=self.H, inter=self.I, n_experts=self.E,
                         raw={key: (addresses[i], info[key][1]) for i, key in enumerate(RAW_KEYS)},
                         dtypes={key: info[key][2] for key in RAW_KEYS}, global_scale={"w13": g13, "w2": g2})

    def _allocate_visit_buffers(self) -> None:
        pairs, values = self.MAX_ROWS * self.top_k, self.MAX_ROWS * self.H
        # expert ids, routing weights, hidden states in, the CPU experts' weighted sum out, a token's embedding
        parts = [(pairs, torch.int32), (pairs, torch.float32), (values, torch.bfloat16), (values, torch.float32),
                 (self.H, torch.bfloat16)]
        self._visit_memory = PageLocked(sum(align(count * dt.itemsize, VISIT_ALIGN) for count, dt in parts))
        views, offset = [], 0
        for count, dtype in parts:
            views.append(self._visit_memory.buf[offset : offset + count * dtype.itemsize].view(dtype))
            offset = align(offset + count * dtype.itemsize, VISIT_ALIGN)
        self.h_idx, self.h_weights, self.h_x, self.h_y, self.h_embed = views

    def experts_for_model(self, layer: int) -> tuple:
        return _NoGpuExperts(), _NoGpuExperts()

    def configure(self, cfg: CpuExpertsConfig, on_gpu: np.ndarray | None = None) -> None:
        torch.cuda.synchronize()
        self.cfg, self.configured = cfg, True
        self.decode_graphs = None
        self.pool, self.pool_packed = [], []  # free the old pool first
        gc.collect()
        torch.cuda.empty_cache()
        if cfg.embed_on_host and self.embed_host is None:
            self._embed_to_host()
        if on_gpu is None:
            on_gpu = self._place(cfg)
        self.on_gpu = on_gpu.astype(np.uint8)  # the library reads a layer's row at every visit
        self.n_resident = on_gpu.sum(1)
        # table[l, e]: expert e's index in layer l's GPU stack, or NOT_RESIDENT
        self.table_host = np.full((self.L, self.E), NOT_RESIDENT, dtype=np.int32)
        for layer in range(self.L):
            ids = np.flatnonzero(on_gpu[layer])
            self.table_host[layer, ids] = np.arange(len(ids))
        self.table = torch.from_numpy(self.table_host).to(self.device)
        self.pool_gb = sum(self.n_resident[l] * self.bytes_per_expert[l] for l in range(self.L)) / GB
        self.pool = self._build_pool(on_gpu)
        self.pool_packed = [None if w is None else {which: PackedExperts(s) for which, s in w.items()}
                            for w in self.pool]
        self.reset()

    def _place(self, cfg: CpuExpertsConfig) -> np.ndarray:
        if cfg.budget_gb <= 0:
            return np.zeros((self.L, self.E), dtype=bool)
        counts = np.ones((self.L, self.E))
        if cfg.placement == "freq":
            if not Path(cfg.counts).exists():
                raise FileNotFoundError(f"{cfg.counts}: routing counts for placement='freq'")
            counts = np.load(cfg.counts)["counts"].astype(np.float64)
            assert counts.shape == (self.L, self.E), counts.shape
        return placement(cfg.placement, counts, self.bytes_per_expert, cfg.budget_gb * GB, self.core)

    def _build_pool(self, on_gpu: np.ndarray) -> list[dict | None]:
        pool: list[dict | None] = [None] * self.L
        by_size = sorted(range(self.L), key=lambda l: -self.n_resident[l] * self.bytes_per_expert[l])
        for layer in by_size:
            ids = np.flatnonzero(on_gpu[layer])
            if len(ids) == 0:
                continue
            weights = self.layers[layer].empty_gpu_weights(len(ids), self.device)
            self.layers[layer].copy_to_gpu(ids, weights, self.device)
            pool[layer] = weights
        torch.cuda.synchronize()
        return pool

    def _configure_once(self) -> None:
        if not self.configured:
            self.configure(self.cfg)

    def _embed_to_host(self) -> None:
        table = self.eng.model.embed_tokens
        if table.device.type == "cpu":
            self.embed_host = table
        else:
            self.embed_host = table.cpu()
            table.untyped_storage().resize_(0)  # frees the GPU copy: reference.py cannot run
        self.embed_gpu = torch.zeros(1, self.H, dtype=torch.bfloat16, device=self.device)
        torch.cuda.empty_cache()

    def decode_embedding(self, n_rows: int) -> Tensor:
        assert n_rows == 1, "embed_on_host: 1-row steps only"
        if self.capturing is None:
            self._stage_embedding()
        self.embed_gpu.copy_(self.h_embed.view(1, -1), non_blocking=True)
        return self.embed_gpu

    def _stage_embedding(self) -> None:
        token = int(self.eng.tok[0])  # waits for the previous step (its argmax)
        self.h_embed.copy_(self.embed_host[token])

    def reset(self) -> None:
        torch.cuda.synchronize()
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = dict(visits=0, cpu_visits=0, cpu_experts=0, wait_s=0.0, cpu_s=0.0)

    def moe(self, layer: int, x: Tensor, moe_path: str | None = None) -> Tensor:
        M = x.shape[0]
        assert M <= self.MAX_ROWS, f"cpu_experts: at most {self.MAX_ROWS} rows per step"
        idx, top_w = self.route(layer, x)
        if self.n_resident[layer] == self.E:  # every expert on the GPU
            slots = self.table[layer].index_select(0, idx.view(-1)).view(idx.shape)
            return self._resident_experts(layer, x, slots, top_w)
        n = M * self.top_k
        self.h_idx[:n].copy_(idx.view(-1), non_blocking=True)
        self.h_weights[:n].copy_(top_w.view(-1), non_blocking=True)
        self.h_x[: M * self.H].copy_(x.view(-1), non_blocking=True)
        y_cpu = self.y_dev[: M * self.H].view(M, -1)
        if self.n_resident[layer] == 0:  # every expert on the CPU
            self._host_work(layer, M, record_event=True, run_cpu=True)
            return y_cpu.to(x.dtype)
        slots = self.table[layer].index_select(0, idx.view(-1)).view(idx.shape)
        on_gpu = slots >= 0
        slots = torch.where(on_gpu, slots, ANY_SLOT)
        gpu_weights = torch.where(on_gpu, top_w, 0.0)
        self._host_work(layer, M, record_event=True, run_cpu=False)  # the inputs are on their way
        y = self._resident_experts(layer, x, slots, gpu_weights)
        self._host_work(layer, M, record_event=False, run_cpu=True)  # CPU and GPU experts overlap
        return (y.float() + y_cpu).to(x.dtype)

    def _resident_experts(self, layer: int, x: Tensor, slots: Tensor, weights: Tensor) -> Tensor:
        experts = self.pool_packed[layer]
        return self.run_gpu_experts(x, slots, weights, experts["gate_up"], experts["down"], RESIDENT_PATH)

    def _host_work(self, layer: int, n_rows: int, record_event: bool, run_cpu: bool) -> None:
        """Host work after the GPU work queued so far: capturing, cut the graph here; else run it.

        record_event: mark that the inputs have been sent (only needed between graphs). run_cpu: run the CPU experts,
        then queue their output's copy to the GPU.
        """
        if self.capturing is not None:
            self.capturing.cut(partial(self._replay_host_work, layer, n_rows, record_event, run_cpu))
        elif run_cpu:
            torch.cuda.current_stream().synchronize()
            self._run_cpu_experts(layer, n_rows)
        if run_cpu:
            values = n_rows * self.H
            self.y_dev[:values].copy_(self.h_y[:values], non_blocking=True)

    def _replay_host_work(self, layer: int, n_rows: int, record_event: bool, run_cpu: bool) -> None:
        if record_event:
            self.inputs_sent.record()
        if run_cpu:
            t0 = time.perf_counter()
            self.inputs_sent.synchronize()  # inputs in host memory; the GPU experts may still run
            t1 = time.perf_counter()
            self._run_cpu_experts(layer, n_rows)
            self.stats["wait_s"] += t1 - t0
            self.stats["cpu_s"] += time.perf_counter() - t1

    def _run_cpu_experts(self, layer: int, n_rows: int) -> None:
        if n_rows == 1:
            n_experts = self.lib.cm_visit(layer, self.top_k, address_of(self.h_idx), address_of(self.h_weights),
                                          address_of(self.on_gpu[layer]), address_of(self.h_x), address_of(self.h_y))
        else:
            n_experts = self._run_cpu_rows(layer, n_rows)
        self.stats["cpu_visits"] += 1
        self.stats["cpu_experts"] += n_experts

    def _run_cpu_rows(self, layer: int, n_rows: int) -> int:
        k, H = self.top_k, self.H
        idx = self.h_idx[: n_rows * k].numpy()
        weights = self.h_weights[: n_rows * k].numpy()
        y = self.h_y[: n_rows * H].numpy().reshape(n_rows, H)
        y[:] = 0.0
        on_cpu = np.flatnonzero(self.on_gpu[layer][idx] == 0)  # pairs (row * k + slot)
        if len(on_cpu) == 0:
            return 0
        order = on_cpu[np.argsort(idx[on_cpu], kind="stable")]
        experts, counts = np.unique(idx[order], return_counts=True)
        group_ids, group_len = experts.astype(np.int32), counts.astype(np.int32)
        group_start = (np.cumsum(group_len) - group_len).astype(np.int32)
        x_rows = self.h_x[: n_rows * H].view(torch.int16).numpy().reshape(n_rows, H)
        x_in = np.ascontiguousarray(x_rows[order // k])
        out = np.empty((len(order), H), dtype=np.float32)
        self.lib.cm_pairs(layer, len(group_ids), address_of(group_ids), address_of(group_start),
                          address_of(group_len), len(order), address_of(x_in), address_of(out))
        position = np.empty(n_rows * k, dtype=np.int64)
        position[order] = np.arange(len(order))
        for pair in on_cpu:
            y[pair // k] += np.float32(weights[pair]) * out[position[pair]]
        return len(group_ids)

    def step(self, n_rows: int) -> Tensor:
        assert n_rows == 1, "cpu_experts decodes at batch 1"
        self._configure_once()
        self.stats["visits"] += len(self.plan)
        if not self.eng.ops.graphs:
            return self.eng.step_fn(n_rows)
        if self.decode_graphs is None:
            stats = dict(self.stats)  # the warm-up steps do not count
            self.decode_graphs, self.logits = self.capture_decode_step()
            self.stats = stats
            gc.collect()
            torch.cuda.empty_cache()
        if self.embed_host is not None:
            self._stage_embedding()
        self.decode_graphs.replay()
        return self.logits

    def capture_segments(self, fn, pool=None):
        self._configure_once()
        if pool is None and self.decode_graphs is not None:
            pool = self.decode_graphs.pool
        out, graphs = self.capture_graphs(fn, pool)

        def run():
            self.stats["visits"] += len(self.plan)
            graphs.replay()
            return out

        return out, run

    @property
    def prefill_by_decode(self) -> bool:
        return self.cfg.prefill == "decode"

    @property
    def prefill_chunk(self) -> int:
        return self.cfg.prefill_chunk

    @property
    def stage(self) -> str | None:
        return None if self.staging is None else self.staging.source

    @contextlib.contextmanager
    def prefill_session(self):
        self._configure_once()
        self.reset()
        if self.staging is None:
            self.staging = PrefillStaging(self)
        self.staging.begin(self.cfg.stage_mb)
        try:
            yield
        finally:
            self.staging.end()

    def prefill_moe(self, layer: int, x: Tensor) -> Tensor:
        return self.staging.run_moe(layer, x)

    def close(self) -> None:
        torch.cuda.synchronize()
        self.decode_graphs = self.logits = None
        self.pool, self.pool_packed = [], []

    def report(self) -> dict:
        return {"pool_GB": round(self.pool_gb, 3), "host_GB": round(self.host_gb, 3), "isa": self.isa,
                "threads": self.threads, "host_weights": self.host_weights, "stage": self.stage, **self.stats}
