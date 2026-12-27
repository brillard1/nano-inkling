"""NVRTC compile and launch of the NVFP4 MoE kernels in moe_w4.cu.

Each kernel compiles on its first call per process and GPU: make that call before CUDA-graph capture.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("moe_w4.cu").read_text()
_KERNELS: dict = {}
MAX_TOKENS = 64

TILES = {
    9: {0: dict(NW=4, G=3, ST=2), 1: dict(NW=4, G=3, ST=2)},
    8: {0: dict(NW=4, G=1, ST=2), 1: dict(NW=4, G=1, ST=2)},
}


def _ensure_cuda_home():
    from torch.utils import cpp_extension

    if cpp_extension.CUDA_HOME is None:
        import nvidia.cuda_runtime

        cpp_extension.CUDA_HOME = str(Path(nvidia.cuda_runtime.__path__[0]))


OVERRIDE: dict = {}


def tiles(mode: int) -> dict:
    return {**TILES[9 if torch.cuda.get_device_capability()[0] >= 9 else 8][mode], **OVERRIDE.get(mode, {})}


def kernel(mode: int, K: int, nout: int, NW: int, G: int, ST: int, TPI: int = 2):
    """Returns (kernel, dynamic smem bytes, persistent grid size)."""
    key = (torch.cuda.current_device(), mode, K, nout, NW, G, ST, TPI)
    if key not in _KERNELS:
        _ensure_cuda_home()
        name = f"moe_w4_kernel<{mode}, {K}, {nout}, {NW}, {G}, {ST}" + (f", {TPI}>" if TPI != 2 else ">")
        k = torch.cuda._compile_kernel(_SRC, name, nvcc_options=["--std=c++17"])
        smem = NW * ST * G * TPI * (1024 + 128)  # per tile and k step: 1024 code bytes + 128 scale bytes
        k.set_shared_memory_config(smem)
        occ = ctypes.c_int()
        assert ctypes.CDLL("libcuda.so.1").cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(occ), k.func, ctypes.c_int(NW * 32), ctypes.c_size_t(smem)) == 0
        assert occ.value >= 1, f"{name}: does not fit on an SM ({smem} bytes of shared memory)"
        grid = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * occ.value
        _KERNELS[key] = (k, smem, grid)
    return _KERNELS[key]


def kernel_info(k) -> dict:
    lib = ctypes.CDLL("libcuda.so.1")
    out = {}
    for name, attr in (("regs", 4), ("local_bytes", 3), ("static_smem", 1)):
        v = ctypes.c_int()
        lib.cuFuncGetAttribute(ctypes.byref(v), ctypes.c_int(attr), k.func)
        out[name] = v.value
    return out


def launch(mode: int, x: torch.Tensor, topk_idx: torch.Tensor, packed: torch.Tensor, block_scale: torch.Tensor,
           global_scale: torch.Tensor, out: torch.Tensor, topk_w: torch.Tensor | None, t: dict | None = None
           ) -> torch.Tensor:
    """Decode. mode 0: x (M, K) bf16 -> out (M, 8, nout) fp16 SwiGLU; mode 1: that -> fp32, times topk_w."""
    M = topk_idx.shape[0]
    E, rows, half_k = packed.shape
    K = 2 * half_k
    nout = rows // 2 if mode == 0 else rows
    t = t or tiles(mode)
    assert E == 128 and M <= MAX_TOKENS and topk_idx.shape[1] == 8 and topk_idx.dtype == torch.int32
    assert x.dtype == (torch.bfloat16 if mode == 0 else torch.float16) and x.is_contiguous()
    assert x.numel() == (M if mode == 0 else M * 8) * K and out.is_contiguous()
    assert packed.is_contiguous() and block_scale.is_contiguous() and block_scale.dtype == torch.uint8
    k, smem, grid = kernel(mode, K, nout, **t)
    args = [x, topk_idx, packed, block_scale, global_scale, global_scale if topk_w is None else topk_w, out, M]
    k(grid=(grid, 1, 1), block=(t["NW"] * 32, 1, 1), args=args, shared_mem=smem)
    return out


SORTED_TILES = {9: dict(BM=64, ST=3, NW=8, TPW=2), 8: dict(BM=64, ST=2, NW=8, TPW=2)}
# memory position i of every 8 inputs holds input FRAG_ORDER[i] (the mma B-fragment order)
FRAG_ORDER = [3, 7, 2, 6, 1, 5, 0, 4]
_PERM: dict = {}


def sorted_tiles() -> dict:
    return SORTED_TILES[9 if torch.cuda.get_device_capability()[0] >= 9 else 8]


def sorted_kernel(mode: int, K: int, nout: int, BM: int, ST: int, NW: int, TPW: int):
    key = (torch.cuda.current_device(), "sorted", mode, K, nout, BM, ST, NW, TPW)
    if key not in _KERNELS:
        _ensure_cuda_home()
        k = torch.cuda._compile_kernel(_SRC, f"moe_w4_sorted_kernel<{mode}, {K}, {nout}, {BM}, {ST}, {NW}, {TPW}>",
                                       nvcc_options=["--std=c++17"])
        smem = ST * (BM * 256 + NW * TPW * 1152)
        k.set_shared_memory_config(smem)
        _KERNELS[key] = (k, smem)
    return _KERNELS[key]


def to_frag_order(x: torch.Tensor) -> torch.Tensor:
    """bf16 (M, K) -> fp16 (M, K), every 8 inputs in FRAG_ORDER."""
    M, K = x.shape
    if x.device not in _PERM:  # cached: a host -> GPU copy per call would sync
        _PERM[x.device] = torch.tensor(FRAG_ORDER, device=x.device)
    perm = _PERM[x.device]
    return x.to(torch.float16).view(M, K // 8, 8).index_select(2, perm).view(M, K)


def launch_sorted(mode: int, x: torch.Tensor, order: torch.Tensor, blocks: torch.Tensor, n_blocks: int,
                  packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor, out: torch.Tensor,
                  t: dict | None = None) -> torch.Tensor:
    """Prefill. mode 0: to_frag_order(x) -> (M, 8, nout) fp16 SwiGLU; mode 1: that -> bf16, unweighted."""
    E, rows, half_k = packed.shape
    K = 2 * half_k
    nout = rows // 2 if mode == 0 else rows
    t = t or sorted_tiles()
    assert x.dtype == torch.float16 and x.is_contiguous() and x.shape[-1] == K and out.is_contiguous()
    assert packed.is_contiguous() and block_scale.is_contiguous() and block_scale.dtype == torch.uint8
    assert order.dtype == torch.int32 and blocks.dtype == torch.int32 and blocks.shape == (3, n_blocks)
    k, smem = sorted_kernel(mode, K, nout, t["BM"], t["ST"], t["NW"], t["TPW"])
    outs_per_warp = 16 * t["TPW"] // (2 if mode == 0 else 1)  # gate_up: half the tiles are the up rows
    grid = (nout // (t["NW"] * outs_per_warp), n_blocks, 1)
    k(grid=grid, block=(32 * t["NW"], 1, 1), args=[x, order, blocks, n_blocks, packed, block_scale, global_scale, out],
      shared_mem=smem)
    return out


WGMMA_TILES = dict(BN=128, ST=3, NWG=3, EPI=1)
def wgmma_available() -> bool:
    return torch.cuda.get_device_capability() == (9, 0)


def _wgmma_specialization(n: int) -> str:
    """CUDA source of wgmma_m64k16<n>, with its n / 2 accumulators listed one by one."""
    nd = n // 2
    d = ", ".join(f"%{i}" for i in range(nd))
    a = ", ".join(f"%{nd + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (
        f"template <> __device__ __forceinline__ void wgmma_m64k16<{n}>(float* d, u32 a0, u32 a1, u32 a2, u32 a3, "
        f"u64 desc) {{\n"
        f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
        f'        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"\n'
        f'        : {outs}\n'
        f'        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n'
        f"}}\n")


def wgmma_kernel(mode: int, K: int, nout: int, BN: int, ST: int, NWG: int, EPI: int = 1):
    key = (torch.cuda.current_device(), "wgmma", mode, K, nout, BN, ST, NWG, EPI)
    if key not in _KERNELS:
        _ensure_cuda_home()
        src = "#define NANO_WGMMA\n" + _SRC.replace("// @WGMMA_SPECIALIZATIONS@", _wgmma_specialization(BN))
        # wgmma needs the sm_90a target
        k = torch.cuda._compile_kernel(src, f"moe_w4_wgmma_kernel<{mode}, {K}, {nout}, {BN}, {ST}, {NWG}, {EPI}>",
                                       compute_capability="90a", nvcc_options=["--std=c++17"])
        cols = NWG * (64 if mode == 0 else 128)
        smem = max(ST * (BN * 256 + 4 * NWG * 2304), BN * (2 * cols + 16) if EPI else 0)
        k.set_shared_memory_config(smem)
        _KERNELS[key] = (k, smem)
    return _KERNELS[key]


def _wg_pos(n: int) -> int:
    """Storage position of input n (0..127) of a k step for the wgmma kernel (moe_w4.cu wg_pos)."""
    t, w, r = (n >> 5) & 3, (n >> 3) & 3, n & 7
    return 32 * w + 16 * (((r >> 1) & 1) ^ 1) + 8 * ((r & 1) ^ 1) + 2 * t + (r >> 2)


WG_ORDER = [0] * 128
for _n in range(128):
    WG_ORDER[_wg_pos(_n)] = _n


def to_wg_order(x: torch.Tensor) -> torch.Tensor:
    """bf16 (M, K) -> fp16 (M, K), every 128 inputs in WG_ORDER."""
    M, K = x.shape
    key = (x.device, "wg")
    if key not in _PERM:
        _PERM[key] = torch.tensor(WG_ORDER, device=x.device)
    return x.to(torch.float16).view(M, K // 128, 128).index_select(2, _PERM[key]).view(M, K)


def launch_wgmma(mode: int, x: torch.Tensor, order: torch.Tensor, blocks: torch.Tensor, n_blocks: int,
                 packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor, out: torch.Tensor,
                 t: dict | None = None) -> torch.Tensor:
    """As launch_sorted, for the H100 wgmma kernel; mode 0 takes x = to_wg_order(x)."""
    E, rows, half_k = packed.shape
    K = 2 * half_k
    nout = rows // 2 if mode == 0 else rows
    t = t or WGMMA_TILES
    assert x.dtype == torch.float16 and x.is_contiguous() and x.shape[-1] == K and out.is_contiguous()
    assert packed.is_contiguous() and block_scale.is_contiguous() and block_scale.dtype == torch.uint8
    assert order.dtype == torch.int32 and blocks.dtype == torch.int32 and blocks.shape == (3, n_blocks)
    k, smem = wgmma_kernel(mode, K, nout, t["BN"], t["ST"], t["NWG"], t.get("EPI", 1))
    outs_per_wg = 64 if mode == 0 else 128
    assert nout % (t["NWG"] * outs_per_wg) == 0
    grid = (nout // (t["NWG"] * outs_per_wg), n_blocks, 1)
    k(grid=grid, block=(128 * t["NWG"], 1, 1), args=[x, order, blocks, n_blocks, packed, block_scale, global_scale, out],
      shared_mem=smem)
    return out
