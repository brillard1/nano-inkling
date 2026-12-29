"""Chat session over the engine (used by cli.py and server.py).

Picks full-GPU (speculative) or CPU-expert mode for the GPU memory budget, loads it and streams tokens.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

MODEL_REPO, MODEL_REV = ("thinkingmachines/Inkling-2-Mini", "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c")
DRAFTER_REPO, DRAFTER_REV = ("intuit/Inkling-2-Mini-dspark", "35d4bae4291d95dda9170c02b970c7d999baea06")
MODEL_FILES = ["*.json", "*.jinja", "*.safetensors", "tiktoken/*"]
DRAFTER_FILES = ["*.json", "mtp.safetensors"]

FULL_GPU_FIXED_GB = 27.0
SPEC_MIN_GB_CPU_MODE = 16.0  # below this even --spec on is refused
MIN_GB = 3.0
TAU = 0.3  # confidence verify tau: changes only the speed, never the output
SPEC_MAX_PROMPT = 65536
# Positions the drafter's context holds (12 KiB each); longer requests decode without it.
SPEC_MAX_CONTEXT = 131072
CTX_FULL_GPU, CTX_CPU = 16384, 4096
MARGIN_GB = 0.3


def download(model_dir: str | None = None) -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    def target(sub: str) -> dict:
        return {"local_dir": str(Path(model_dir) / sub)} if model_dir else {}

    m = snapshot_download(MODEL_REPO, revision=MODEL_REV, allow_patterns=MODEL_FILES, **target("Inkling-2-Mini"))
    d = snapshot_download(DRAFTER_REPO, revision=DRAFTER_REV, allow_patterns=DRAFTER_FILES,
                          **target("Inkling-2-Mini-dspark"))
    return Path(m), Path(d)


def local_path(repo: str, rev: str, files: list[str]) -> Path | None:
    from huggingface_hub import snapshot_download
    for r in (rev, "main"):
        try:
            return Path(snapshot_download(repo, revision=r, allow_patterns=files, local_files_only=True))
        except Exception:
            pass
    return None


def resolve_weights(model: str | None, drafter: str | None) -> tuple[Path, Path | None]:
    m = Path(model) if model else local_path(MODEL_REPO, MODEL_REV, MODEL_FILES)
    if m is None or not (m / "config.json").exists():
        raise SystemExit(f"model not found ({model or MODEL_REPO}); run `nano-inkling download` first")
    if drafter:
        d = Path(drafter)
    else:
        d = local_path(DRAFTER_REPO, DRAFTER_REV, DRAFTER_FILES) or (m if (m / "mtp.safetensors").exists() else None)
    if d is not None and not (d / "mtp.safetensors").exists():
        d = None
    return m, d


@dataclass
class Plan:
    mode: str
    spec: bool
    fp8_dense: bool
    limit_gb: float  # the whole process stays under this (total - free GPU memory)
    max_seq_len: int
    reason: str


def choose_plan(limit_gb: float, gpu_name: str, spec: str, cpu_ok: bool, kv_gb_per_token,
                max_seq_len: int | None = None, has_drafter: bool = True) -> Plan:
    ctx = max_seq_len or CTX_FULL_GPU
    kv = kv_gb_per_token(ctx) if callable(kv_gb_per_token) else kv_gb_per_token * ctx
    need = FULL_GPU_FIXED_GB + kv
    if limit_gb >= need:
        on = spec in ("auto", "on") and has_drafter
        spec_note = "on" if on else "off (--spec off)" if spec == "off" else "off (no drafter found)"
        reason = (f"full GPU: {limit_gb:.1f} GB on {gpu_name} >= ~{need:.0f} GB needed for all "
                  f"weights and a {ctx}-token context; speculative decoding {spec_note}")
        return Plan("gpu", on, False, limit_gb, ctx, reason)
    ctx = max_seq_len or CTX_CPU
    if not cpu_ok:
        raise SystemExit(f"{limit_gb:.1f} GB of GPU memory is less than the ~{need:.0f} GB the full model needs, and "
                         "the small-GPU mode (experts on the CPU) needs an x86 CPU with AVX2, FMA and F16C (Intel "
                         "since 2013, AMD since 2015)")
    if limit_gb < MIN_GB:
        raise SystemExit(f"{limit_gb:.1f} GB of GPU memory: the smallest setting needs ~{MIN_GB:.0f} GB")
    on = spec == "on" and has_drafter and limit_gb >= SPEC_MIN_GB_CPU_MODE
    if spec == "off":
        why = "--spec off"
    elif not has_drafter:
        why = "no drafter found"
    elif spec == "on":
        why = f"it is slower below ~{SPEC_MIN_GB_CPU_MODE:.0f} GB in this mode"
    else:
        why = "in this mode it is faster only at >= 16 GB with short contexts; --spec on to use it"
    tail = ("speculative decoding on (--spec on), bf16 dense weights" if on
            else f"speculative decoding off ({why}), FP8 dense weights")
    reason = (f"CPU experts: {limit_gb:.1f} GB on {gpu_name} < ~{need:.0f} GB for the full model, "
              f"so the experts that do not fit run on the CPU; {tail}")
    return Plan("cpu", on, not on, limit_gb, ctx, reason)  # FP8 dense weights unless speculative decoding is on


def cpu_supported() -> bool:
    try:
        flags = next(l for l in open("/proc/cpuinfo") if l.startswith("flags")).split()
    except (OSError, StopIteration):
        return False
    return ("avx512f" in flags and "avx512bw" in flags) or {"avx2", "fma", "f16c"} <= set(flags)


def sample(logits, temperature: float = 0.0, top_p: float = 1.0, generator=None):
    import torch
    if temperature <= 0:
        return logits.argmax(-1)
    x = logits.float().reshape(-1, logits.shape[-1]) / temperature
    probs = torch.softmax(x, -1)
    if top_p < 1.0:
        p, idx = probs.sort(-1, descending=True)
        keep = (p.cumsum(-1) - p) < top_p
        t = torch.multinomial(p * keep, 1, generator=generator)
        out = idx.gather(-1, t)[:, 0]
    else:
        out = torch.multinomial(probs, 1, generator=generator)[:, 0]
    return out.reshape(logits.shape[:-1])


class Detok:
    def __init__(self, tok, chat: bool = True):
        self.tok = tok
        added = getattr(tok, "added_tokens_decoder", {}).items()
        self.special = set(tok.all_special_ids) | {i for i, a in added if getattr(a, "special", False)}
        ids = tok.convert_tokens_to_ids
        self.opens = {}  # special tokens that open a channel
        if chat:
            self.opens = {ids("<|content_thinking|>"): "reasoning", ids("<|content_text|>"): "content"}
        self.channel = None if chat else "content"
        self.buf, self.sent = [], 0

    def push(self, t: int) -> list[tuple[str, str]]:
        if t in self.special:
            out = self.flush()
            if self.opens:
                self.channel = self.opens.get(t)
            return out
        if self.channel is None:
            return []
        self.buf.append(t)
        text = self.tok.decode(self.buf)
        if text.endswith("�"):
            return []
        new, self.sent = text[self.sent :], len(text)
        if text.endswith("\n"):
            self.buf, self.sent = [], 0
        return [(self.channel, new)] if new else []

    def flush(self) -> list[tuple[str, str]]:
        new = self.tok.decode(self.buf)[self.sent :] if self.buf else ""
        self.buf, self.sent = [], 0
        return [(self.channel, new)] if new and self.channel else []


class Session:
    def __init__(self, tok, max_seq_len: int, model_id: str = "inkling-2-mini", eng=None, sd=None,
                 plan: Plan | None = None):
        self.tok, self.max_seq_len, self.model_id = tok, max_seq_len, model_id
        self.eng, self.sd, self.plan = eng, sd, plan
        ids = tok.convert_tokens_to_ids
        self.eos = {i for i in (ids("<|content_model_end_sampling|>"), ids("<|endoftext|>"),
                                getattr(tok, "eos_token_id", None)) if isinstance(i, int) and i >= 0}
        self.status = ""

    def encode_chat(self, messages: list[dict], effort=None) -> list[int]:
        kw = {} if effort is None else {"reasoning_effort": effort}
        x = self.tok.apply_chat_template(messages, tokenize=True, **kw)
        return [int(v) for v in (x["input_ids"] if hasattr(x, "keys") else x)]

    def encode_text(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def room(self, n_prompt: int) -> int:
        return self.max_seq_len - n_prompt - (8 if self.sd is not None else 1)

    def generate(self, ids: list[int], max_new: int | None = None, temperature: float = 0.0,
                 top_p: float = 1.0, seed: int | None = None) -> Iterator[int]:
        import torch
        room = self.room(len(ids))
        if room < 1:
            raise ValueError(f"the prompt ({len(ids)} tokens) does not fit the {self.max_seq_len}-token context")
        n = room if max_new is None else min(max_new, room)
        with torch.no_grad():
            if temperature <= 0 and self.sd is not None and len(ids) <= SPEC_MAX_PROMPT \
                    and len(ids) + n + 8 <= self.sd.max_seq_len:
                yield from self._spec(ids, n)
            else:
                yield from self._plain(ids, n, temperature, top_p, seed)

    def _spec(self, ids, n):
        sd, count = self.sd, 0
        new = [sd.prefill(ids)]
        while True:
            for t in new:
                yield t
                count += 1
                if t in self.eos or count >= n:
                    return
            new = sd.step()

    def _plain(self, ids, n, temperature, top_p, seed):
        import torch
        eng = self.eng
        gen = None
        if temperature > 0 and seed is not None:
            gen = torch.Generator(device=eng.device).manual_seed(int(seed))
        logits = eng.prefill([ids])
        for i in range(n):
            t = sample(logits[0], temperature, top_p, gen) if temperature > 0 else eng.tok[0]
            t = int(t)
            yield t
            if t in self.eos or i == n - 1:
                return
            logits = eng.decode_step(torch.tensor([t], device=eng.device) if temperature > 0 else None)


def gpu_used_gb() -> float:
    import torch
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9


# GPUs we ran (results/compat.md): A100, RTX A4000 (= RTX 30 class), L40S (= RTX 40 class), H100.
TESTED_GPUS = {(8, 0): "A100", (8, 6): "RTX 30 / A4000", (8, 9): "RTX 40 / L40S", (9, 0): "H100"}
TESTED_TEXT = ", ".join(f"sm_{a}{b} ({n})" for (a, b), n in TESTED_GPUS.items())


def has_kernels_for(cap: tuple[int, int], arch_list: list[str]) -> bool:
    """True if PyTorch's CUDA code runs on this GPU: an sm_XY build runs on the same major version with an equal or
    higher minor (sm_86 code runs on sm_89), and compute_XY (PTX) is compiled at load for any newer GPU."""
    for a in arch_list:
        kind, _, v = a.partition("_")
        major, minor = int(v[:-1]), int(v[-1])
        if (kind == "sm" and major == cap[0] and minor <= cap[1]) or (kind == "compute" and (major, minor) <= cap):
            return True
    return False


def load_session(model: str | None = None, drafter: str | None = None, gpu_mem: float | None = None,
                 spec: str = "auto", max_seq_len: int | None = None, log=print, kv_dtype: str = "bf16") -> Session:
    # set before torch is imported
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("NANO_INKLING_CPU_PREFETCH", "1024")
    import torch
    from nano_inkling.config import load_config, load_tokenizer
    from nano_inkling.drafter import DrafterConfig
    from nano_inkling.engine import Engine
    from nano_inkling.model import Ops
    from nano_inkling.reference import kv_bytes
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU found (nano-inkling needs an NVIDIA GPU; " + TESTED_TEXT + " are tested)")
    t0 = time.time()
    mpath, dpath = resolve_weights(model, drafter)
    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    arch = f"sm_{cap[0]}{cap[1]}"
    if not has_kernels_for(cap, torch.cuda.get_arch_list()):
        raise SystemExit(f"{name} is {arch}, but this PyTorch build ({torch.__version__}) has no code for it. "
                         "Newer GPUs (e.g. RTX 50, sm_120) need a CUDA 12.8 or later build of PyTorch.")
    if cap not in TESTED_GPUS:
        log(f"warning: {name} is {arch}; only {TESTED_TEXT} are tested")
    free, total = (x / 1e9 for x in torch.cuda.mem_get_info())
    limit = min(gpu_mem or total, total - MARGIN_GB)
    cfg = load_config(mpath)
    dcfg = DrafterConfig.from_target_config(mpath) if dpath is not None and spec != "off" else None

    def kv_gb(n: int) -> float:  # the target's K/V and the drafter's context
        drafter_bytes = dcfg.context_bytes(min(n, SPEC_MAX_CONTEXT)) if dcfg else 0
        return (kv_bytes(cfg, 1, n, kv_dtype=kv_dtype) + drafter_bytes) / 1e9

    plan = choose_plan(limit, name, spec, cpu_supported(), kv_gb, max_seq_len, dpath is not None)
    if total - free > 1.0:
        log(f"note: {total - free:.1f} GB of this GPU is already in use; it counts against the budget")
    log(f"loading {mpath} ({plan.mode} mode) ...")
    if plan.mode == "gpu":
        eng = Engine(str(mpath), Ops(fast_prefill=True), max_batch=1, max_seq_len=plan.max_seq_len, kv_dtype=kv_dtype)
    else:
        from nano_inkling.cpu_experts import CpuExpertsConfig

        # the pool of GPU experts is sized to the budget after the warm-up below
        cpu_cfg = CpuExpertsConfig(budget_gb=0.0, embed_on_host=not plan.spec)
        eng = Engine(str(mpath), Ops(fp8_dense=plan.fp8_dense), max_batch=1,
                     max_seq_len=plan.max_seq_len, offload=cpu_cfg, kv_dtype=kv_dtype)
    tok = load_tokenizer(mpath)
    new_sd = None
    if plan.spec:
        from nano_inkling.drafter import load_drafter
        from nano_inkling.speculative import FastSpecDecoder
        drafter_obj = load_drafter(eng, None if dpath == mpath else str(dpath), SPEC_MAX_CONTEXT)

        def new_sd():
            return FastSpecDecoder(eng, drafter_obj, verify_tau=TAU)

    s = Session(tok, plan.max_seq_len, eng=eng, sd=new_sd() if new_sd else None, plan=plan)

    def warm(n_long: int):
        torch.cuda.synchronize()
        r0 = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        short = s.encode_chat([{"role": "user", "content": "Hi"}], effort="none")
        long = (short * (n_long // len(short) + 1))[:n_long] if n_long else short
        for ids in (long, short):
            for _ in s.generate(ids, 12, temperature=1.0, seed=0):
                pass
            if s.sd is not None:
                for _ in s.generate(ids, 24):
                    pass
        torch.cuda.synchronize()
        return max(0, torch.cuda.max_memory_reserved() - max(r0, torch.cuda.memory_reserved())) / 1e9

    chunk = eng.prefill_chunk if plan.mode == "gpu" else eng.offload.prefill_chunk
    n_long = min(chunk, plan.max_seq_len - 64)
    extra_gb, pool_note = warm(n_long), ""
    if plan.mode == "cpu":  # size the GPU expert pool to the budget
        base = gpu_used_gb() - eng.offload.pool_gb
        pool = limit - base - extra_gb - MARGIN_GB
        if pool < 0:
            raise SystemExit(f"{limit:.1f} GB is not enough: {base + extra_gb:.1f} GB are needed with no expert on the "
                             f"GPU at a {plan.max_seq_len}-token context (try a smaller --max-seq-len)")
        for _ in range(3):
            s.sd = None  # its graphs belong to the old pool
            gc.collect()
            eng.offload.configure(dataclasses.replace(eng.offload.cfg, budget_gb=pool))
            if new_sd:
                s.sd = new_sd()
            extra_gb = warm(n_long)
            used = gpu_used_gb()
            if used + extra_gb <= limit - 0.05:
                break
            pool = max(0.0, pool - (used + extra_gb - (limit - 0.1)))
        off = eng.offload
        pool_note = (f"; {off.pool_gb:.1f} GB of experts on the GPU, the rest on {off.threads} CPU "
                     f"threads (host experts: {off.host_weights}, prefill copies: {off.stage})")
    used = gpu_used_gb()
    kv_note = ""
    if kv_dtype == "fp8":
        kv_note = f" (fp8 K/V cache, {kv_bytes(cfg, 1, plan.max_seq_len, kv_dtype=kv_dtype) / 1e9:.1f} GB)"
    s.status = (f"mode: {plan.reason}{pool_note}. GPU memory used {used:.1f} GB (+{extra_gb:.1f} GB peak in prefill), "
                f"context {plan.max_seq_len} tokens{kv_note}, ready in {time.time() - t0:.0f} s")
    if used + extra_gb > limit + 0.05:
        s.status += f" (warning: over the {limit:.1f} GB budget)"
    return s
