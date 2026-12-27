"""Prefill attention (FlashAttention-2 tiling) with Inkling's relative bias and sink inside the kernel.

The online softmax starts with the sink as its first logit, so m stays finite and masked tiles never give NaN.
"""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from nano_inkling.kernels.fp8_kv import fp8_args, fp8_tile

LOG2E = 1.4426950408889634
LOG2E_C = tl.constexpr(LOG2E)

CONFIG_SM90 = dict(BLOCK_M=128, BLOCK_N=128, num_warps=8, num_stages=2, BIAS=4)
CONFIG_SM80 = dict(BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2, BIAS=4)
# Picked by shared memory: consumer GPUs cannot fit the H100 tiles.
CONFIG = CONFIG_SM90 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9 and \
    torch.cuda.get_device_properties(0).shared_memory_per_block_optin >= 200 * 1024 else CONFIG_SM80


@triton.jit
def _tile(q, rel, m, l, acc, n0, k_base, v_base, ks_base, vs_base, RelProj, sp, tab_rows, qpos, q_lo, q_hi, kv_hi,
          row_ok, dims, js, band_cols, band_idx, band_row, stride_kn, stride_vn, stride_pj, qk_scale,
          WINDOW: tl.constexpr, EXTENT: tl.constexpr, BLOCK_N: tl.constexpr, BIAS: tl.constexpr,
          MAY_MASK: tl.constexpr, FP8: tl.constexpr):
    """One key tile: scores (+ bias), mask, online-softmax update -> new (m, l, acc)."""
    ns = n0 + tl.arange(0, BLOCK_N)
    n_ok = ns < kv_hi
    k = tl.load(k_base + ns[:, None] * stride_kn + dims[None, :], mask=n_ok[:, None], other=0.0)
    if FP8:
        k, ks = fp8_tile(k, ks_base, ns, n_ok)
        s = tl.dot(q, tl.trans(k)) * (ks * qk_scale)[None, :]
    else:
        s = tl.dot(q, tl.trans(k)) * qk_scale

    if BIAS > 0:
        if BIAS >= 3:
            dist_t = qpos[:, None] - ns[None, :]
            in_t = (dist_t >= 0) & (dist_t < EXTENT) & row_ok[:, None]
            if BIAS == 3:
                col = dist_t
            else:  # indexed by key position (distance axis flipped)
                col = EXTENT - 1 - dist_t
            s += tl.load(tab_rows + col, mask=in_t, other=0.0).to(tl.float32) * LOG2E_C
        else:  # the band of distances this tile can see
            d = q_lo - n0 - (BLOCK_N - 1) + band_cols
            in_table = (d >= 0) & (d < EXTENT)
            prof = tl.load(RelProj + js[:, None] * stride_pj + d[None, :], mask=in_table[None, :], other=0.0)
            band = tl.dot(rel, prof)
            if BIAS == 1:
                s += tl.gather(band, band_idx, axis=1) * LOG2E_C
            else:
                tl.debug_barrier()  # previous band fully read
                tl.store(sp + band_row + band_cols[None, :], band.to(tl.bfloat16))
                tl.debug_barrier()  # band fully written
                s += tl.load(sp + band_row + band_idx).to(tl.float32) * LOG2E_C

    if MAY_MASK:  # only tiles crossing the diagonal, window edge or key end
        need_mask = (n0 + BLOCK_N - 1 > q_lo) | (n0 + BLOCK_N > kv_hi)
        if WINDOW > 0:
            need_mask = need_mask | (n0 <= q_hi - WINDOW)
        if need_mask:
            dist = qpos[:, None] - ns[None, :]
            allowed = (dist >= 0) & n_ok[None, :]
            if WINDOW > 0:
                allowed = allowed & (dist < WINDOW)
            s = tl.where(allowed, s, float("-inf"))

    # base-2 online softmax
    m_new = tl.maximum(m, tl.max(s, axis=1))
    alpha = tl.math.exp2(m - m_new)
    p = tl.math.exp2(s - m_new[:, None])
    l = l * alpha + tl.sum(p, axis=1)
    v = tl.load(v_base + ns[:, None] * stride_vn + dims[None, :], mask=n_ok[:, None], other=0.0)
    if FP8:
        v, vs = fp8_tile(v, vs_base, ns, n_ok)
        p = p * vs[None, :]
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l, acc


@triton.jit
def _prefill_attn_kernel(
    Q, K, V, KScale, VScale, Rel, RelProj, Sinks, Out, Scratch, Tab,
    stride_tb, stride_tt, stride_th,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_cb, stride_ch,  # scales
    stride_rb, stride_rt, stride_rh,
    stride_pj,
    stride_sb, stride_st, stride_sh,
    stride_ob, stride_ot, stride_oh,
    T, start, qk_scale,  # log2(e) / sqrt(head_dim): base 2
    H: tl.constexpr,
    GROUP: tl.constexpr,          # query heads per KV head
    WINDOW: tl.constexpr,  # 0 = full attention
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BAND: tl.constexpr,           # next power of 2 >= BLOCK_M + BLOCK_N - 1
    BIAS: tl.constexpr,  # 0: none, 1: tl.gather, 2: scratch tile, 3/4: table Tab [B, T, H, EXTENT] (4: flipped)
    FP8: tl.constexpr = False,  # e4m3 K/V (int8 view) with fp32 scales [B, KV, S]
):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kvh = h // GROUP

    m0 = tile * BLOCK_M
    rows = m0 + tl.arange(0, BLOCK_M)
    row_ok = rows < T
    qpos = start + rows
    q_lo = start + m0
    q_hi = start + tl.minimum(m0 + BLOCK_M, T) - 1
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + b * stride_qb + rows[:, None] * stride_qt + h * stride_qh + dims[None, :],
                mask=row_ok[:, None], other=0.0)
    js = tl.arange(0, D_REL)
    rel = tl.load(Rel + b * stride_rb + rows[:, None] * stride_rt + h * stride_rh + js[None, :],
                  mask=row_ok[:, None], other=0.0)
    sink = tl.load(Sinks + b * stride_sb + rows * stride_st + h * stride_sh, mask=row_ok, other=0.0)

    # online softmax state, with the sink as the first logit
    m = sink.to(tl.float32) * LOG2E_C
    l = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    kv_lo = 0
    if WINDOW > 0:
        kv_lo = tl.maximum(q_lo - WINDOW + 1, 0)
    kv_lo = (kv_lo // BLOCK_N) * BLOCK_N
    kv_hi = q_hi + 1

    # band index of (i, j): i - j + BLOCK_N - 1, the same for every key tile
    band_idx = tl.arange(0, BLOCK_M)[:, None] - tl.arange(0, BLOCK_N)[None, :] + (BLOCK_N - 1)
    band_cols = tl.arange(0, BAND)
    # BIAS == 2: this program's [BLOCK_M, BAND] bf16 scratch tile
    sp = Scratch + (bh * tl.num_programs(0) + tile).to(tl.int64) * (BLOCK_M * BAND)
    band_row = tl.arange(0, BLOCK_M)[:, None] * BAND

    k_base = K + b * stride_kb + kvh * stride_kh
    v_base = V + b * stride_vb + kvh * stride_vh
    ks_base = KScale + b * stride_cb + kvh * stride_ch
    vs_base = VScale + b * stride_cb + kvh * stride_ch
    tab_rows = Tab + b * stride_tb + rows[:, None] * stride_tt + h * stride_th

    # Far tiles (every distance >= EXTENT, full layers only): no bias, no mask. Two loops keep loads out of
    # branches, so Triton pipelines them.
    x = q_lo - EXTENT - BLOCK_N + 1  # a tile starting at n0 <= x is entirely far
    n_far_end = tl.minimum(tl.where(x >= kv_lo, (x // BLOCK_N) * BLOCK_N + BLOCK_N, kv_lo), kv_hi)
    for n0 in range(kv_lo, n_far_end, BLOCK_N):
        m, l, acc = _tile(q, rel, m, l, acc, n0, k_base, v_base, ks_base, vs_base, RelProj, sp, tab_rows, qpos,
                          q_lo, q_hi, kv_hi, row_ok, dims, js, band_cols, band_idx, band_row, stride_kn, stride_vn,
                          stride_pj, qk_scale, WINDOW, EXTENT, BLOCK_N, 0, False, FP8)
    for n0 in range(n_far_end, kv_hi, BLOCK_N):
        m, l, acc = _tile(q, rel, m, l, acc, n0, k_base, v_base, ks_base, vs_base, RelProj, sp, tab_rows, qpos,
                          q_lo, q_hi, kv_hi, row_ok, dims, js, band_cols, band_idx, band_row, stride_kn, stride_vn,
                          stride_pj, qk_scale, WINDOW, EXTENT, BLOCK_N, BIAS, True, FP8)

    out = acc / l[:, None]
    tl.store(Out + b * stride_ob + rows[:, None] * stride_ot + h * stride_oh + dims[None, :],
             out.to(Out.dtype.element_ty), mask=row_ok[:, None])


def prefill_attention(q: Tensor, k_cache: Tensor, v_cache: Tensor, rel: Tensor, rel_proj: Tensor, sinks: Tensor,
                      start: int, window: int | None = None, out: Tensor | None = None, config: dict | None = None,
                      k_scale: Tensor | None = None, v_scale: Tensor | None = None) -> Tensor:
    """q [B, T, H, hd], k/v_cache [B, KV, S, hd] (fp8 with k/v_scale [B, KV, S]), rel [B, T, H, d_rel],
    sinks [B, T, H]; chunk k/v already cached."""
    k_cache, v_cache, k_scale, v_scale, fp8 = fp8_args(k_cache, v_cache, k_scale, v_scale)
    B, T, H, hd = q.shape
    KV = k_cache.shape[1]
    d_rel, extent = rel_proj.shape
    assert H % KV == 0 and k_cache.shape[2] >= start + T
    for t in (q, k_cache, v_cache, rel, rel_proj):
        assert t.stride(-1) == 1
    c = {**CONFIG, **(config or {})}
    bm, bn = c["BLOCK_M"], c["BLOCK_N"]
    if out is None:
        out = torch.empty(B, T, H, hd, device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(T, bm), B * H)
    band = triton.next_power_of_2(bm + bn - 1)
    scratch = torch.empty(grid[0] * grid[1] * bm * band if c["BIAS"] == 2 else 1, device=q.device,
                          dtype=torch.bfloat16)
    if c["BIAS"] == 3:
        tab = rel @ rel_proj  # [B, T, H, extent] bf16
    elif c["BIAS"] == 4:
        tab = rel @ rel_proj.flip(-1)  # columns in key order
    else:
        tab = scratch.view(1, 1, 1, -1)
    _prefill_attn_kernel[grid](
        q, k_cache, v_cache, k_scale, v_scale, rel, rel_proj, sinks, out, scratch, tab,
        tab.stride(0), tab.stride(1), tab.stride(2),
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        k_scale.stride(0), k_scale.stride(1),
        rel.stride(0), rel.stride(1), rel.stride(2),
        rel_proj.stride(0),
        sinks.stride(0), sinks.stride(1), sinks.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        T, start, LOG2E / math.sqrt(hd),
        H=H, GROUP=H // KV, WINDOW=window or 0, EXTENT=extent, HEAD_DIM=hd, D_REL=d_rel,
        BLOCK_M=bm, BLOCK_N=bn, BAND=band, BIAS=c["BIAS"], FP8=fp8,
        num_warps=c["num_warps"], num_stages=c["num_stages"],
    )
    return out


def reference_prefill_attention(q: Tensor, k_cache: Tensor, v_cache: Tensor, rel: Tensor, rel_proj: Tensor,
                                sinks: Tensor, start: int, window: int | None = None,
                                upcast: bool = False) -> Tensor:
    """Plain PyTorch reference with model.py's bf16 roundings; upcast=True runs in fp32."""
    B, T, H, hd = q.shape
    KV = k_cache.shape[1]
    extent = rel_proj.shape[1]
    dt = torch.float32 if upcast else q.dtype
    end = start + T
    positions = torch.arange(start, end, device=q.device)
    kv_start = max(0, start - window + 1) if window else 0
    keys = k_cache[:, :, kv_start:end].to(dt).repeat_interleave(H // KV, dim=1)
    values = v_cache[:, :, kv_start:end].to(dt).repeat_interleave(H // KV, dim=1)
    dist = positions[:, None] - torch.arange(kv_start, end, device=q.device)[None, :]
    allowed = (dist >= 0) & (dist < window) if window else dist >= 0

    rel_logits = (rel.to(dt) @ rel_proj.to(dt)).transpose(1, 2)
    index = dist.clamp(0, extent - 1).expand(B, H, -1, -1)
    bias = rel_logits.gather(-1, index).masked_fill((dist < 0) | (dist >= extent), 0.0)

    scores = torch.matmul(q.to(dt).transpose(1, 2), keys.transpose(2, 3)) * hd**-0.5 + bias
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    sink = sinks.to(dt).transpose(1, 2).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, sink], dim=-1).float(), dim=-1)[..., :-1].to(dt)
    return torch.matmul(probs, values).transpose(1, 2).to(q.dtype)
