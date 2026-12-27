"""FP8 K/V cache in the kernels: e4m3 with one fp32 scale per (token, head), as reference.quantize_kv.

Integer, fp16 and bf16x2 conversions (no fp8 instructions), so the same kernels run on sm_80 and sm_90.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from nano_inkling.kernels.gemv import _e4m3x4_to_bf16

INV_FP8_MAX = tl.constexpr(1 / 448.0)
FP8_MAX_C = tl.constexpr(448.0)
FP8_MIN_SCALE_C = tl.constexpr(1.0 / (448.0 * 512.0))


@triton.jit
def kv_scale(amax):
    return tl.maximum(amax * INV_FP8_MAX, FP8_MIN_SCALE_C)


@triton.jit
def e4m3_bits(y, scale):
    """fp32 y / scale -> e4m3fn bits (int8), rounded to nearest even as torch's .to(float8_e4m3fn)."""
    x = tl.minimum(tl.maximum(libdevice.div_rn(y, scale), -FP8_MAX_C), FP8_MAX_C)
    e = tl.maximum(((x.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127, -6)  # exponent; -6 for subnormals
    inv_quantum = ((130 - e) << 23).to(tl.float32, bitcast=True)  # 2^(3 - e): 3 mantissa bits
    quantum = ((e + 124) << 23).to(tl.float32, bitcast=True)
    r = libdevice.rint(x * inv_quantum) * quantum
    # r * 2^-8 in fp16 holds the e4m3 exponent and mantissa bits
    h = (r * 0.00390625).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    return (((h >> 8) & 0x80) | ((h >> 7) & 0x7F)).to(tl.int8)


@triton.jit
def fp8_tile(x, scale_base, slots, n_ok):
    """e4m3 K or V tile [N, HD] -> (bf16 tile, fp32 scale [N] of its keys); value = tile * scale. In attention K's
    scale multiplies the scores, V's the probabilities. The FP8 GEMV's PTX decode (4 bytes per few instructions)."""
    return _e4m3x4_to_bf16(x), tl.load(scale_base + slots, mask=n_ok, other=0.0)


def fp8_args(k_cache, v_cache, k_scale, v_scale):
    """(k, v, k_scale, v_scale, fp8) for an attention kernel: fp8 caches as int8 views; bf16 passes k_cache for the
    scales (never read)."""
    if k_scale is None:
        return k_cache, v_cache, k_cache, k_cache, False
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn and k_scale.stride() == v_scale.stride()
    assert k_scale.stride(-1) == 1
    return k_cache.view(torch.int8), v_cache.view(torch.int8), k_scale, v_scale, True
