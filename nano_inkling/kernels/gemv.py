"""Low-M dense projections (GEMV) for decode: y = x @ w.T, x [M, K] bf16, w [N, K] bf16 or FP8-e4m3.

Split-K partials are summed in a fixed order with no atomics, so results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources
from torch import Tensor


@triton.jit
def _gemv_kernel(
    x_ptr, w_ptr, out_ptr,  # x [M, K], w [N, K], out [SPLIT_K, M, N] (or [M, N])
    M, N, K,
    stride_xm, stride_wn, stride_om, stride_os,
    K_PER_SPLIT,  # multiple of BLOCK_K
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    x2_ptr=None, N_SWITCH=0, TWO_INPUTS: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    if TWO_INPUTS:  # gemv_pair: weight rows >= N_SWITCH read x2
        if pid_n * BLOCK_N >= N_SWITCH:
            x_ptr = x2_ptr

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_begin = pid_s * K_PER_SPLIT
    k_end = tl.minimum(k_begin + K_PER_SPLIT, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_begin, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        # weights are read once
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_first")
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_last")
        acc = tl.dot(x, tl.trans(w), acc)

    out = out_ptr + pid_s * stride_os + offs_m[:, None] * stride_om + offs_n[None, :]
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class SplitK(NamedTuple):
    """Unsummed gemv output: value = dtype(parts[0] + parts[1] + ...), summed in that order from 0."""
    parts: Tensor
    dtype: torch.dtype

    @property
    def shape(self) -> torch.Size:
        return self.parts.shape[1:]

    def reduce(self) -> Tensor:
        if not self.parts.is_contiguous():
            return SplitK(self.parts.contiguous(), self.dtype).reduce()
        S, M, N = self.parts.shape
        out = torch.empty(M, N, device=self.parts.device, dtype=self.dtype)
        _splitk_reduce_kernel[(triton.cdiv(M * N, 1024),)](self.parts, out, M * N, SPLIT_K=S, BLOCK=1024)
        return out


@triton.jit
def _splitk_reduce_kernel(part_ptr, out_ptr, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    """out[i] = sum_s part[s, i] in the fixed order s = 0, 1, ... (deterministic)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@dataclass(frozen=True)
class GemvConfig:
    block_n: int
    block_k: int
    split_k: int  # 1 = no split-K
    num_warps: int = 4
    num_stages: int = 4
    block_m: int = 16  # 16 = smallest tensor-core tile height


@lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# Per-shape overrides {(N, K): {field: value}}; split_k is excluded, it would change the sum order.
TUNE: dict = {}


# Configs that fit this GPU's shared memory. Fewer stages or narrower tiles keep sums bit-identical;
# remembered, so CUDA-graph captures never retry.
_FITTED: dict = {}


def _launch_fitted(name: str, cfg: GemvConfig, device_index: int, launch) -> GemvConfig:
    key = (name, cfg, device_index)
    fit = _FITTED.get(key, cfg)
    while True:
        try:
            launch(fit)
            break
        except OutOfResources:
            if fit.num_stages > 1:
                fit = replace(fit, num_stages=fit.num_stages - 1)
            elif fit.block_n > 16:
                fit = replace(fit, block_n=fit.block_n // 2)
            else:
                raise
    _FITTED[key] = fit
    return fit


def _tuned(cfg: GemvConfig, N: int, K: int) -> GemvConfig:
    t = {**TUNE.get("all", {}), **TUNE.get((N, K), {})}
    assert "split_k" not in t, "split_k changes the summation order"
    return replace(cfg, **t) if t else cfg


@lru_cache(maxsize=None)
def pick_config(M: int, N: int, K: int, num_sms: int) -> GemvConfig:
    if K <= 256 and triton.cdiv(N, 128) >= 4 * num_sms and torch.cuda.get_device_capability()[0] >= 9:
        # short K, very many rows: narrow K steps keep loads in flight
        return GemvConfig(block_n=128, block_k=64, split_k=1, num_stages=2)
    block_k = 256 if K >= 256 else max(16, triton.next_power_of_2(K))
    block_n = 64 if triton.cdiv(N, 64) >= 4 * num_sms else 32
    tiles = triton.cdiv(N, block_n)
    k_steps = triton.cdiv(K, block_k)
    split_k = 1
    while tiles * split_k < 0.75 * num_sms and k_steps // (2 * split_k) >= 2:
        split_k *= 2
    return GemvConfig(block_n=block_n, block_k=block_k, split_k=split_k)


def gemv(x: Tensor, w: Tensor, out: Tensor | None = None, out_dtype: torch.dtype | None = None,
         config: GemvConfig | None = None, defer_reduce: bool = False) -> "Tensor | SplitK":
    """y = x @ w.T, fp32 accumulation. defer_reduce: with split-K, return the partials as a SplitK."""
    assert x.shape[-1] == w.shape[1], f"K mismatch: x {tuple(x.shape)} vs w {tuple(w.shape)}"
    assert w.stride(1) == 1, "w must be row-major (contiguous along K)"
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = w.shape[0]
    out_arg_none = out is None
    if out is None:
        out = torch.empty(*lead, N, device=x.device, dtype=out_dtype or x.dtype)
    out2 = out.view(M, N)
    if M == 0:
        return out

    defer = defer_reduce and out_arg_none
    cfg = config or _tuned(pick_config(M, N, K, _num_sms(x.device.index or 0)), N, K)
    k_per_split = triton.cdiv(triton.cdiv(K, cfg.split_k), cfg.block_k) * cfg.block_k
    for m0 in range(0, M, cfg.block_m):
        xm, om = x2[m0:m0 + cfg.block_m], out2[m0:m0 + cfg.block_m]
        mb = xm.shape[0]
        if cfg.split_k == 1:
            target, stride_s = om, 0
        else:
            target = torch.empty(cfg.split_k, mb, N, device=x.device, dtype=torch.float32)
            stride_s = target.stride(0)
        cfg = _launch_fitted("gemv", cfg, x.device.index or 0, lambda c: _gemv_kernel[(triton.cdiv(N, c.block_n), c.split_k)](
            xm, w, target, mb, N, K,
            xm.stride(0), w.stride(0), target.stride(-2), stride_s, k_per_split,
            BLOCK_M=c.block_m, BLOCK_N=c.block_n, BLOCK_K=c.block_k,
            num_warps=c.num_warps, num_stages=c.num_stages,
        ))
        if cfg.split_k > 1:
            if defer and M == mb:  # the consumer sums the partials
                return SplitK(target, out.dtype)
            mn, block = mb * N, 1024
            if om.is_contiguous():
                _splitk_reduce_kernel[(triton.cdiv(mn, block),)](target, om, mn, SPLIT_K=cfg.split_k, BLOCK=block)
            else:
                om.copy_(target.sum(0))
    return out


def gemv_pair(x1: Tensor, x2: Tensor, w: Tensor, defer_reduce: bool = False) -> tuple:
    """w = [w1; w2] [2N, K] -> (x1 @ w1.T, x2 @ w2.T) in one launch, bit-identical to two gemv calls."""
    M, K = x1.shape
    N = w.shape[0] // 2
    assert x2.shape == x1.shape and x1.stride() == x2.stride() and x1.stride(-1) == 1 and w.stride(1) == 1
    cfg = _tuned(pick_config(M, N, K, _num_sms(x1.device.index or 0)), N, K)
    assert M <= cfg.block_m and N % cfg.block_n == 0, "pair tiles must not straddle the two weights"
    k_per_split = triton.cdiv(triton.cdiv(K, cfg.split_k), cfg.block_k) * cfg.block_k
    if cfg.split_k == 1:
        target, stride_s = torch.empty(M, 2 * N, device=x1.device, dtype=x1.dtype), 0
    else:
        target = torch.empty(cfg.split_k, M, 2 * N, device=x1.device, dtype=torch.float32)
        stride_s = target.stride(0)
    _launch_fitted("gemv_pair", cfg, x1.device.index or 0, lambda c: _gemv_kernel[(2 * N // c.block_n, c.split_k)](
        x1, w, target, M, 2 * N, K, x1.stride(0), w.stride(0), target.stride(-2), stride_s, k_per_split,
        BLOCK_M=c.block_m, BLOCK_N=c.block_n, BLOCK_K=c.block_k, x2_ptr=x2, N_SWITCH=N, TWO_INPUTS=True,
        num_warps=c.num_warps, num_stages=c.num_stages,
    ))
    if cfg.split_k == 1:
        return target[:, :N], target[:, N:]
    if defer_reduce:
        return SplitK(target[..., :N], x1.dtype), SplitK(target[..., N:], x1.dtype)
    out = SplitK(target, x1.dtype).reduce()
    return out[:, :N], out[:, N:]


def gemv_reference(x: Tensor, w: Tensor, out_dtype: torch.dtype | None = None) -> Tensor:
    return (x.float() @ w.float().T).to(out_dtype or x.dtype)


class FusedProjection:
    """Several projections of the same input as one gemv over row-concatenated weights."""

    def __init__(self, weights: dict[str, Tensor], fp8: bool = False):
        ks = {w.shape[1] for w in weights.values()}
        assert len(ks) == 1, f"fused projections must share K, got {ks}"
        self.names = list(weights)
        self.sizes = [w.shape[0] for w in weights.values()]
        self.weight = torch.cat(list(weights.values()), dim=0).contiguous()
        if fp8:  # per-row scales: quantizing after concatenation gives the same rows
            self.weight = Fp8Weight.quantize(self.weight)

    @classmethod
    def from_weights(cls, weights: dict[str, Tensor], fp8: bool = False) -> "FusedProjection":
        return cls(weights, fp8=fp8)

    def __call__(self, x: Tensor, out_dtype: torch.dtype | None = None) -> tuple[Tensor, ...]:
        return split_outputs(linear(x, self.weight, out_dtype=out_dtype), self.sizes)

    def as_dict(self, x: Tensor) -> dict[str, Tensor]:
        return dict(zip(self.names, self(x)))


def fuse_weights(weights: list[Tensor]) -> tuple[Tensor, list[int]]:
    return torch.cat(weights, dim=0).contiguous(), [w.shape[0] for w in weights]


def split_outputs(y: Tensor, sizes: list[int]) -> tuple[Tensor, ...]:
    return torch.split(y, sizes, dim=-1)


FUSABLE_GROUPS = {
    "sliding_first_visit": ["q_proj", "rel", "sink", "o_gate", "k_proj", "v_proj"],
    "q_group": ["q_proj", "rel", "sink", "o_gate"],
    "k_group_full": ["k_proj", "k_weight_proj"],
    "v_group_full": ["v_proj", "v_weight_proj"],
}


# FP8 weight-only GEMV (W8A16): e4m3 weights with one fp32 scale per row, bf16 activations, fp32 accumulation.
# The row scale factors out of the K sum, so it multiplies the finished (or split-K partial) sum.
FP8_MAX = 448.0                      # largest finite float8_e4m3fn
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)  # vLLM's floor on dynamic FP8 scales


# 4 e4m3 bytes -> bf16 as in FP8-Marlin: the bits give q * 2^-120, and an fma by 2^120 restores q exactly.
@triton.jit
def _e4m3x4_to_bf16(wq):
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 h0, h1, t0, t1, m0, m1, bias, nz;
        mov.b32 bias, 0x7B807B80;
        mov.b32 nz, 0x80008000;
        prmt.b32 h0, $2, 0, 0x1404;
        prmt.b32 h1, $2, 0, 0x3424;
        shr.b32 t0, h0, 4;
        shr.b32 t1, h1, 4;
        and.b32 t0, t0, 0x07F007F0;
        and.b32 t1, t1, 0x07F007F0;
        and.b32 m0, h0, 0x80008000;
        and.b32 m1, h1, 0x80008000;
        or.b32 t0, t0, m0;
        or.b32 t1, t1, m1;
        fma.rn.bf16x2 $0, t0, bias, nz;
        fma.rn.bf16x2 $1, t1, bias, nz;
        }""",
        constraints="=r,=r,r", args=[wq], dtype=tl.bfloat16, is_pure=True, pack=4)


@triton.jit
def _gemv_fp8_kernel(
    x_ptr, w_ptr, s_ptr, out_ptr,  # w: fp8-e4m3 viewed as int8, s [N] fp32
    M, N, K,
    stride_xm, stride_wn, stride_om, stride_os,
    K_PER_SPLIT,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    DECODE_ASM: tl.constexpr,  # True: inline-PTX decode; False: plain Triton
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_begin = pid_s * K_PER_SPLIT
    k_end = tl.minimum(k_begin + K_PER_SPLIT, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_begin, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        wq = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                     mask=mask_n[:, None] & mask_k[None, :], other=0, eviction_policy="evict_first")
        if DECODE_ASM:
            w = _e4m3x4_to_bf16(wq)
        else:  # e4m3 byte -> fp16 bits of q * 2^-8 (exact)
            bits = ((wq.to(tl.int32) << 7) & 0xBF80).to(tl.int16)
            w = bits.to(tl.float16, bitcast=True).to(tl.bfloat16)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_last")
        acc = tl.dot(x, tl.trans(w), acc)

    scale = tl.load(s_ptr + offs_n, mask=mask_n, other=0.0)
    if not DECODE_ASM:
        scale = scale * 256.0  # undo the 2^-8 of the fp16 decode
    acc = acc * scale[None, :]
    out = out_ptr + pid_s * stride_os + offs_m[:, None] * stride_om + offs_n[None, :]
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@lru_cache(maxsize=None)
def pick_config_fp8(M: int, N: int, K: int, num_sms: int) -> GemvConfig:
    block_k = 256 if K >= 256 else max(16, triton.next_power_of_2(K))
    block_n = 128 if triton.cdiv(N, 128) >= 4 * num_sms else 32
    tiles = triton.cdiv(N, block_n)
    k_steps = triton.cdiv(K, block_k)
    split_k = 1
    while tiles * split_k < 0.75 * num_sms and k_steps // (2 * split_k) >= 2:
        split_k *= 2
    return GemvConfig(block_n=block_n, block_k=block_k, split_k=split_k, num_stages=3)


def quantize_fp8_per_channel(w: Tensor, device=None) -> tuple[Tensor, Tensor]:
    """w [N, K] -> (q [N, K] e4m3, scale [N] fp32), scale = max(amax(|row|) / 448, FP8_MIN_SCALE)."""
    assert w.dim() == 2
    device = w.device if device is None else torch.device(device)
    q = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=device)
    scale = torch.empty(w.shape[0], dtype=torch.float32, device=device)
    for a in range(0, w.shape[0], _ROW_BLOCK):
        wf = w[a : a + _ROW_BLOCK].to(device).float()
        s = (wf.abs().amax(dim=1) / FP8_MAX).clamp(min=FP8_MIN_SCALE)
        q[a : a + _ROW_BLOCK] = (wf / s[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        scale[a : a + _ROW_BLOCK] = s
    return q, scale


_ROW_BLOCK = 16384


def dequantize_fp8(q: Tensor, scale: Tensor, dtype: torch.dtype = torch.bfloat16) -> Tensor:
    if q.dim() != 2 or q.shape[0] <= _ROW_BLOCK:
        return (q.float() * scale.float()[:, None]).to(dtype)
    out = torch.empty(q.shape, dtype=dtype, device=q.device)
    for a in range(0, q.shape[0], _ROW_BLOCK):
        out[a : a + _ROW_BLOCK] = (q[a : a + _ROW_BLOCK].float() * scale[a : a + _ROW_BLOCK].float()[:, None]).to(dtype)
    return out


@dataclass
class Fp8Weight:
    """q [N, K] float8_e4m3fn + per-row fp32 scale [N]; row slices are zero-copy views."""
    q: Tensor
    scale: Tensor

    @classmethod
    def quantize(cls, w: Tensor, device=None) -> "Fp8Weight":
        return cls(*quantize_fp8_per_channel(w, device))

    @property
    def shape(self) -> torch.Size:
        return self.q.shape

    def __getitem__(self, rows: slice) -> "Fp8Weight":
        assert isinstance(rows, slice), "Fp8Weight supports row slices only"
        return Fp8Weight(self.q[rows], self.scale[rows])

    def dequantize(self, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        return dequantize_fp8(self.q, self.scale, dtype)

    def nbytes(self) -> int:
        return self.q.numel() + 4 * self.scale.numel()


FP8_DECODE_ASM = True  # False: plain-Triton decode


def gemv_fp8(x: Tensor, w_q: Tensor, scale: Tensor, out: Tensor | None = None,
             out_dtype: torch.dtype | None = None, config: GemvConfig | None = None,
             decode_asm: bool | None = None, defer_reduce: bool = False) -> "Tensor | SplitK":
    """y = x @ (w_q * scale[:, None]).T; same arguments and split-K behaviour as gemv."""
    decode_asm = FP8_DECODE_ASM if decode_asm is None else decode_asm
    assert w_q.dtype == torch.float8_e4m3fn, w_q.dtype
    assert x.shape[-1] == w_q.shape[1], f"K mismatch: x {tuple(x.shape)} vs w {tuple(w_q.shape)}"
    assert w_q.stride(1) == 1, "w must be row-major (contiguous along K)"
    assert scale.dtype == torch.float32 and scale.shape == (w_q.shape[0],) and scale.stride(0) == 1
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = w_q.shape[0]
    out_arg_none = out is None
    if out is None:
        out = torch.empty(*lead, N, device=x.device, dtype=out_dtype or x.dtype)
    out2 = out.view(M, N)
    if M == 0:
        return out

    w8 = w_q.view(torch.int8)
    defer = defer_reduce and out_arg_none
    cfg = config or pick_config_fp8(M, N, K, _num_sms(x.device.index or 0))
    k_per_split = triton.cdiv(triton.cdiv(K, cfg.split_k), cfg.block_k) * cfg.block_k
    for m0 in range(0, M, cfg.block_m):
        xm, om = x2[m0:m0 + cfg.block_m], out2[m0:m0 + cfg.block_m]
        mb = xm.shape[0]
        if cfg.split_k == 1:
            target, stride_s = om, 0
        else:
            target = torch.empty(cfg.split_k, mb, N, device=x.device, dtype=torch.float32)
            stride_s = target.stride(0)
        cfg = _launch_fitted("gemv_fp8", cfg, x.device.index or 0, lambda c: _gemv_fp8_kernel[(triton.cdiv(N, c.block_n), c.split_k)](
            xm, w8, scale, target, mb, N, K,
            xm.stride(0), w8.stride(0), target.stride(-2), stride_s, k_per_split,
            BLOCK_M=c.block_m, BLOCK_N=c.block_n, BLOCK_K=c.block_k, DECODE_ASM=decode_asm,
            num_warps=c.num_warps, num_stages=c.num_stages,
        ))
        if cfg.split_k > 1:
            if defer and M == mb:  # the consumer sums the partials
                return SplitK(target, out.dtype)
            mn, block = mb * N, 1024
            if om.is_contiguous():
                _splitk_reduce_kernel[(triton.cdiv(mn, block),)](target, om, mn, SPLIT_K=cfg.split_k, BLOCK=block)
            else:
                om.copy_(target.sum(0))
    return out


def gemv_fp8_reference(x: Tensor, w_q: Tensor, scale: Tensor, out_dtype: torch.dtype | None = None) -> Tensor:
    return (x.float() @ dequantize_fp8(w_q, scale, torch.float32).T).to(out_dtype or x.dtype)


def linear(x: Tensor, w: "Tensor | Fp8Weight", out: Tensor | None = None,
           out_dtype: torch.dtype | None = None, defer_reduce: bool = False) -> "Tensor | SplitK":
    """x @ w.T for a bf16 weight or an Fp8Weight; may return a SplitK with defer_reduce."""
    if isinstance(w, Fp8Weight):
        return gemv_fp8(x, w.q, w.scale, out=out, out_dtype=out_dtype, defer_reduce=defer_reduce)
    return gemv(x, w, out=out, out_dtype=out_dtype, defer_reduce=defer_reduce)
