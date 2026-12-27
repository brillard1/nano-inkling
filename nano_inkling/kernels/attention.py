"""Decode and verify-block attention for Inkling 2 Mini (Triton).

Split-KV: per-chunk partials, then a combine kernel that adds the sink. All kernel math is fp32.
"""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from nano_inkling.kernels.fp8_kv import fp8_args, fp8_tile

BLOCK_N = 64
BLOCK_H = 16  # query heads per program, padded for tl.dot
NUM_WARPS, NUM_STAGES = 4, 2
MIN_KEYS_PER_SPLIT = 64
PROGRAMS_PER_SM = 8
VERIFY_CONFIG = {"full": dict(BLOCK_N=64, num_warps=4, num_stages=2, CHUNK=512, RING=0),
                 "sliding": dict(BLOCK_N=64, num_warps=8, num_stages=2, CHUNK=64, RING=32)}


def verify_num_chunks(max_seq_len: int, window: int | None) -> int:
    """Partial-result slots per (row, head): cache / CHUNK for full layers, the ring size for sliding."""
    cfg = VERIFY_CONFIG["sliding" if window else "full"]
    return cfg["RING"] if window else math.ceil(max_seq_len / cfg["CHUNK"])


@triton.jit
def _decode_attn_split_kernel(
    Q, K, V, KScale, VScale, SeqLens, KvEnds, Rel, RelProj, OutPart, LsePart,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_sb, stride_sh,
    stride_rb, stride_rh,
    stride_pj,
    stride_ob, stride_oh, stride_os,
    stride_lb, stride_lh,
    sm_scale,
    WINDOW: tl.constexpr,  # sliding window, 0 = full attention
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,  # query heads per KV head
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BIDIR: tl.constexpr,  # read keys up to KvEnds[b] (bidirectional block)
    KV_RING: tl.constexpr = 0,  # > 0: key n in slot n % KV_RING (ring cache)
    FP8: tl.constexpr = False,  # e4m3 K/V (int8 view) with fp32 scales [B, Hkv, S]
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)

    seq_len = tl.load(SeqLens + b)
    pos = seq_len - 1
    kv_lo = 0
    if WINDOW > 0:
        kv_lo = tl.maximum(seq_len - WINDOW, 0)
    kv_end = seq_len
    if BIDIR:
        kv_end = tl.load(KvEnds + b)
    n_blocks = tl.cdiv(kv_end - kv_lo, BLOCK_N)
    blocks_per_split = tl.cdiv(n_blocks, NUM_SPLITS)
    start = kv_lo + split * blocks_per_split * BLOCK_N
    end = tl.minimum(start + blocks_per_split * BLOCK_N, kv_end)

    heads = kvh * GROUP + tl.arange(0, BLOCK_H)
    head_ok = tl.arange(0, BLOCK_H) < GROUP
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + b * stride_qb + heads[:, None] * stride_qh + dims[None, :], mask=head_ok[:, None], other=0.0)
    js = tl.arange(0, D_REL)
    rel = tl.load(Rel + b * stride_rb + heads[:, None] * stride_rh + js[None, :], mask=head_ok[:, None], other=0.0)

    m = tl.full([BLOCK_H], -1e30, dtype=tl.float32)
    l = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + kvh * stride_kh
    v_base = V + b * stride_vb + kvh * stride_vh
    ks_base = KScale + b * stride_sb + kvh * stride_sh
    vs_base = VScale + b * stride_sb + kvh * stride_sh
    for n0 in range(start, end, BLOCK_N):
        ns = n0 + tl.arange(0, BLOCK_N)
        n_ok = ns < end
        slots = ns
        if KV_RING > 0:
            slots = ns % KV_RING
        k = tl.load(k_base + slots[:, None] * stride_kn + dims[None, :], mask=n_ok[:, None], other=0.0)
        v = tl.load(v_base + slots[:, None] * stride_vn + dims[None, :], mask=n_ok[:, None], other=0.0)

        if FP8:
            k, ks = fp8_tile(k, ks_base, slots, n_ok)
            v, vs = fp8_tile(v, vs_base, slots, n_ok)
        s = tl.dot(q, tl.trans(k))
        if FP8:
            s = s * ks[None, :]
        s = s * sm_scale

        dist = pos - ns
        in_table = n_ok & (dist >= 0) & (dist < EXTENT)  # dist < 0 only in a bidirectional block: bias 0
        prof = tl.load(RelProj + js[:, None] * stride_pj + dist[None, :], mask=in_table[None, :], other=0.0)
        s += tl.dot(rel, prof)

        s = tl.where(n_ok[None, :], s, float("-inf"))

        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        if FP8:
            p = p * vs[None, :]
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    has_keys = l > 0
    out = acc / tl.where(has_keys, l, 1.0)[:, None]
    lse = tl.where(has_keys, m + tl.log(l), float("-inf"))
    o_ptr = OutPart + b * stride_ob + heads[:, None] * stride_oh + split * stride_os + dims[None, :]
    tl.store(o_ptr, out, mask=head_ok[:, None])
    tl.store(LsePart + b * stride_lb + heads * stride_lh + split, lse, mask=head_ok)


@triton.jit
def _decode_attn_combine_kernel(
    OutPart, LsePart, Sinks, Out, Gate,
    stride_pb, stride_ph, stride_ps,
    stride_lb, stride_lh,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_gb,
    NUM_SPLITS: tl.constexpr,
    SPLITS_P2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_GATE: tl.constexpr = False):
    """Merge splits + sink. HAS_GATE: out = bf16(bf16(out) * sigmoid(gate)), bit-identical to glue.sigmoid_gate."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    splits = tl.arange(0, SPLITS_P2)
    dims = tl.arange(0, HEAD_DIM)
    s_ok = splits < NUM_SPLITS

    lse = tl.load(LsePart + b * stride_lb + h * stride_lh + splits, mask=s_ok, other=float("-inf"))
    sink = tl.load(Sinks + b * stride_sb + h * stride_sh).to(tl.float32)
    o = tl.load(OutPart + b * stride_pb + h * stride_ph + splits[:, None] * stride_ps + dims[None, :],
                mask=s_ok[:, None], other=0.0)
    if HAS_GATE:
        g = tl.load(Gate + b * stride_gb + h * HEAD_DIM + dims).to(tl.float32)
    m = tl.maximum(tl.max(lse, axis=0), sink)  # finite, because the sink is
    w = tl.exp(lse - m)
    denom = tl.sum(w, axis=0) + tl.exp(sink - m)
    out = tl.sum(o * w[:, None], axis=0) / denom
    if HAS_GATE:
        out = out.to(Out.dtype.element_ty).to(tl.float32) * tl.sigmoid(g)
    tl.store(Out + b * stride_ob + h * stride_oh + dims, out.to(Out.dtype.element_ty))


def choose_num_splits(batch: int, n_kv_heads: int, kv_len: int, device=None) -> int:
    n_sm = torch.cuda.get_device_properties(device).multi_processor_count
    want = math.ceil(PROGRAMS_PER_SM * n_sm / (batch * n_kv_heads))
    return max(1, min(want, math.ceil(kv_len / MIN_KEYS_PER_SPLIT)))


def decode_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    seq_lens: Tensor,
    rel: Tensor,
    rel_proj: Tensor,
    sinks: Tensor,
    window: int | None = None,
    num_splits: int | None = None,
    kv_ends: Tensor | None = None,
    gate: Tensor | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> Tensor:
    """q [B,H,D], k/v_cache [B,Hkv,S,D] (sliding: ring; fp8 with k/v_scale [B,Hkv,S]), seq_lens [B] int32.
    num_splits=None syncs the host."""
    k_cache, v_cache, k_scale, v_scale, fp8 = fp8_args(k_cache, v_cache, k_scale, v_scale)
    batch, n_heads, head_dim = q.shape
    n_kv = k_cache.shape[1]
    d_rel, extent = rel_proj.shape
    assert n_heads % n_kv == 0 and n_heads // n_kv <= BLOCK_H
    assert q.stride(-1) == k_cache.stride(-1) == v_cache.stride(-1) == rel.stride(-1) == rel_proj.stride(-1) == 1
    window = window or 0
    if num_splits is None:
        kv_len = int((seq_lens if kv_ends is None else kv_ends).max())
        if window:
            kv_len = min(kv_len, window)
        num_splits = choose_num_splits(batch, n_kv, kv_len, q.device)

    out_part = torch.empty(batch, n_heads, num_splits, head_dim, device=q.device, dtype=torch.float32)
    lse_part = torch.empty(batch, n_heads, num_splits, device=q.device, dtype=torch.float32)
    _decode_attn_split_kernel[(batch, n_kv, num_splits)](
        q, k_cache, v_cache, k_scale, v_scale, seq_lens, seq_lens if kv_ends is None else kv_ends, rel, rel_proj,
        out_part, lse_part,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        k_scale.stride(0), k_scale.stride(1),
        rel.stride(0), rel.stride(1),
        rel_proj.stride(0),
        out_part.stride(0), out_part.stride(1), out_part.stride(2),
        lse_part.stride(0), lse_part.stride(1),
        head_dim**-0.5,
        WINDOW=window, EXTENT=extent, GROUP=n_heads // n_kv, NUM_SPLITS=num_splits,
        HEAD_DIM=head_dim, D_REL=d_rel, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BIDIR=kv_ends is not None,
        KV_RING=k_cache.shape[2] if window else 0, FP8=fp8,
        num_warps=NUM_WARPS, num_stages=NUM_STAGES,
    )
    out = torch.empty_like(q)
    if gate is not None:
        assert gate.shape == (batch, n_heads * head_dim) and gate.stride(-1) == 1 and q.dtype == torch.bfloat16
    _decode_attn_combine_kernel[(batch, n_heads)](
        out_part, lse_part, sinks, out, gate if gate is not None else out,
        out_part.stride(0), out_part.stride(1), out_part.stride(2),
        lse_part.stride(0), lse_part.stride(1),
        sinks.stride(0), sinks.stride(1),
        out.stride(0), out.stride(1), gate.stride(0) if gate is not None else 0,
        NUM_SPLITS=num_splits, SPLITS_P2=triton.next_power_of_2(num_splits), HEAD_DIM=head_dim,
        HAS_GATE=gate is not None,
        num_warps=4,
    )
    return out


# Verify-block attention: the T rows of one sequence share each K/V tile.
# Key chunks are fixed in absolute positions, so a row's output is bit-identical whatever block it is in.


@triton.jit
def _verify_attn_split_kernel(
    Q, K, V, KScale, VScale, SeqLens, Rel, RelProj, OutPart, LsePart,
    n_rows,  # rows in this call (<= SPAN)
    stride_qr, stride_qh,
    stride_kh, stride_kn,
    stride_vh, stride_vn,
    stride_sh,
    stride_rr, stride_rh,
    stride_pj,
    stride_or, stride_oh, stride_os,
    stride_lr, stride_lh,
    sm_scale,
    WINDOW: tl.constexpr,  # sliding window, 0 = full attention
    EXTENT: tl.constexpr,
    GROUP: tl.constexpr,  # query heads per KV head
    SPAN: tl.constexpr,  # rows sit at positions p .. p + SPAN - 1
    CHUNK: tl.constexpr,  # a multiple of BLOCK_N
    RING: tl.constexpr,  # sliding: slot = chunk mod RING; 0: slot = chunk
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,  # SPAN * GROUP padded to a power of 2, >= 16
    BAND: tl.constexpr,         # next power of 2 >= BLOCK_N + SPAN - 1
    KV_RING: tl.constexpr = 0,  # > 0: key n in slot n % KV_RING
    FP8: tl.constexpr = False,  # e4m3 K/V (int8 view) with fp32 scales [Hkv, S]
):
    kvh = tl.program_id(0)
    slot = tl.program_id(1)

    # tile row m = row * GROUP + head-in-group
    ms = tl.arange(0, BLOCK_M)
    row = ms // GROUP
    head = kvh * GROUP + ms % GROUP
    m_ok = (row < n_rows) & (ms < SPAN * GROUP)
    seq_len = tl.load(SeqLens + row, mask=m_ok, other=0)
    pos = seq_len - 1
    p0 = tl.load(SeqLens) - 1

    chunk = slot
    if RING > 0:
        lo = tl.maximum(p0 + 1 - WINDOW, 0) // CHUNK
        chunk = lo + (slot - lo % RING + RING) % RING
    start = chunk * CHUNK
    kv_end = tl.max(seq_len, axis=0)
    if start >= kv_end:
        # the combine kernel never reads this slot
        return
    end = tl.maximum(tl.minimum(start + CHUNK, kv_end), start)

    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + row[:, None] * stride_qr + head[:, None] * stride_qh + dims[None, :], mask=m_ok[:, None], other=0.0)
    js = tl.arange(0, D_REL)
    rel = tl.load(Rel + row[:, None] * stride_rr + head[:, None] * stride_rh + js[None, :], mask=m_ok[:, None], other=0.0)

    m = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
    l = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + kvh * stride_kh
    v_base = V + kvh * stride_vh
    ks_base = KScale + kvh * stride_sh
    vs_base = VScale + kvh * stride_sh

    # far tiles (full layers): every distance >= EXTENT, so no bias and no mask
    far_stop = start
    if WINDOW == 0:
        far_stop = tl.minimum(tl.maximum(p0 - EXTENT - BLOCK_N + 2, start), end)
    for n0 in range(start, far_stop, BLOCK_N):
        ns = n0 + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + ns[:, None] * stride_kn + dims[None, :])
        v = tl.load(v_base + ns[:, None] * stride_vn + dims[None, :])
        if FP8:
            k, ks = fp8_tile(k, ks_base, ns, ns >= 0)
            v, vs = fp8_tile(v, vs_base, ns, ns >= 0)
        s = tl.dot(q, tl.trans(k))
        if FP8:
            s = s * ks[None, :]
        s = s * sm_scale
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        if FP8:
            p = p * vs[None, :]
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    near_start = start + tl.cdiv(far_stop - start, BLOCK_N) * BLOCK_N
    band_cols = tl.arange(0, BAND)
    # band column of (row m, key j): (p_m - p0) + BLOCK_N - 1 - j
    band_idx = (pos - p0)[:, None] + (BLOCK_N - 1) - tl.arange(0, BLOCK_N)[None, :]
    band_idx = tl.minimum(tl.maximum(band_idx, 0), BAND - 1)
    for n0 in range(near_start, end, BLOCK_N):
        ns = n0 + tl.arange(0, BLOCK_N)
        n_ok = ns < end
        slots = ns
        if KV_RING > 0:
            slots = ns % KV_RING
        k = tl.load(k_base + slots[:, None] * stride_kn + dims[None, :], mask=n_ok[:, None], other=0.0)
        v = tl.load(v_base + slots[:, None] * stride_vn + dims[None, :], mask=n_ok[:, None], other=0.0)
        if FP8:
            k, ks = fp8_tile(k, ks_base, slots, n_ok)
            v, vs = fp8_tile(v, vs_base, slots, n_ok)
        s = tl.dot(q, tl.trans(k))
        if FP8:
            s = s * ks[None, :]
        s = s * sm_scale

        d = p0 - (n0 + BLOCK_N - 1) + band_cols
        in_table = (d >= 0) & (d < EXTENT)
        prof = tl.load(RelProj + js[:, None] * stride_pj + d[None, :], mask=in_table[None, :], other=0.0)
        band = tl.dot(rel, prof)
        s += tl.gather(band, band_idx, axis=1)

        allowed = n_ok[None, :] & (ns[None, :] < seq_len[:, None])
        if WINDOW > 0:
            allowed = allowed & (ns[None, :] >= seq_len[:, None] - WINDOW)
        s = tl.where(allowed, s, float("-inf"))

        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        if FP8:
            p = p * vs[None, :]
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    has_keys = l > 0
    out = acc / tl.where(has_keys, l, 1.0)[:, None]
    lse = tl.where(has_keys, m + tl.log(l), float("-inf"))
    o_ptr = OutPart + row[:, None] * stride_or + head[:, None] * stride_oh + slot * stride_os + dims[None, :]
    tl.store(o_ptr, out, mask=m_ok[:, None])
    tl.store(LsePart + row * stride_lr + head * stride_lh + slot, lse, mask=m_ok)


@triton.jit
def _verify_attn_combine_kernel(
    OutPart, LsePart, SeqLens, Sinks, Out, Gate,
    stride_pr, stride_ph, stride_ps,
    stride_lr, stride_lh,
    stride_sr, stride_sh,
    stride_or, stride_oh, stride_gr,
    WINDOW: tl.constexpr, CHUNK: tl.constexpr, RING: tl.constexpr,
    NUM_SLOTS: tl.constexpr, SLOT_BLOCK: tl.constexpr, HEAD_DIM: tl.constexpr, HAS_GATE: tl.constexpr):
    """Slots are summed in a fixed order, so a row's result does not depend on the rest of the block."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    seq_len = tl.load(SeqLens + r)
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(seq_len - WINDOW, 0) // CHUNK
    sink = tl.load(Sinks + r * stride_sr + h * stride_sh).to(tl.float32)
    dims = tl.arange(0, HEAD_DIM)

    m = sink
    for s0 in range(0, NUM_SLOTS, SLOT_BLOCK):
        slots = s0 + tl.arange(0, SLOT_BLOCK)
        chunk = slots
        if RING > 0:
            chunk = lo + (slots - lo % RING + RING) % RING
        ok = (slots < NUM_SLOTS) & (chunk * CHUNK < seq_len)
        lse = tl.load(LsePart + r * stride_lr + h * stride_lh + slots, mask=ok, other=float("-inf"))
        m = tl.maximum(m, tl.max(lse, axis=0))
    denom = tl.exp(sink - m)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    for s0 in range(0, NUM_SLOTS, SLOT_BLOCK):
        slots = s0 + tl.arange(0, SLOT_BLOCK)
        chunk = slots
        if RING > 0:
            chunk = lo + (slots - lo % RING + RING) % RING
        ok = (slots < NUM_SLOTS) & (chunk * CHUNK < seq_len)
        lse = tl.load(LsePart + r * stride_lr + h * stride_lh + slots, mask=ok, other=float("-inf"))
        w = tl.exp(lse - m)
        o = tl.load(OutPart + r * stride_pr + h * stride_ph + slots[:, None] * stride_ps + dims[None, :],
                    mask=ok[:, None], other=0.0)
        denom += tl.sum(w, axis=0)
        acc += tl.sum(o * w[:, None], axis=0)
    out = acc / denom
    if HAS_GATE:
        g = tl.load(Gate + r * stride_gr + h * HEAD_DIM + dims).to(tl.float32)
        out = out.to(Out.dtype.element_ty).to(tl.float32) * tl.sigmoid(g)
    tl.store(Out + r * stride_or + h * stride_oh + dims, out.to(Out.dtype.element_ty))


def verify_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    seq_lens: Tensor,
    rel: Tensor,
    rel_proj: Tensor,
    sinks: Tensor,
    window: int | None = None,
    num_splits: int | None = None,
    span: int | None = None,
    gate: Tensor | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> Tensor:
    """R rows of one sequence at positions seq_lens[r] - 1 in [p, p + span); k/v_cache [Hkv, S, D] (fp8 with
    k/v_scale [Hkv, S])."""
    k_cache, v_cache, k_scale, v_scale, fp8 = fp8_args(k_cache, v_cache, k_scale, v_scale)
    R, n_heads, head_dim = q.shape
    n_kv = k_cache.shape[0]
    d_rel, extent = rel_proj.shape
    span = span or R
    group = n_heads // n_kv
    assert n_heads % n_kv == 0 and R <= span
    assert q.stride(-1) == k_cache.stride(-1) == v_cache.stride(-1) == rel.stride(-1) == rel_proj.stride(-1) == 1
    window = window or 0
    cfg = VERIFY_CONFIG["sliding" if window else "full"]
    if num_splits is None:
        num_splits = verify_num_chunks(k_cache.shape[1], window)
    assert window <= 0 or cfg["RING"] * cfg["CHUNK"] >= window + span + cfg["CHUNK"], "ring too small"

    out_part = torch.empty(R, n_heads, num_splits, head_dim, device=q.device, dtype=torch.float32)
    lse_part = torch.empty(R, n_heads, num_splits, device=q.device, dtype=torch.float32)
    _verify_attn_split_kernel[(n_kv, num_splits)](
        q, k_cache, v_cache, k_scale, v_scale, seq_lens, rel, rel_proj, out_part, lse_part,
        R,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1),
        v_cache.stride(0), v_cache.stride(1),
        k_scale.stride(0),
        rel.stride(0), rel.stride(1),
        rel_proj.stride(0),
        out_part.stride(0), out_part.stride(1), out_part.stride(2),
        lse_part.stride(0), lse_part.stride(1),
        head_dim**-0.5,
        WINDOW=window, EXTENT=extent, GROUP=group, SPAN=span, CHUNK=cfg["CHUNK"], RING=cfg["RING"],
        HEAD_DIM=head_dim, D_REL=d_rel, BLOCK_N=cfg["BLOCK_N"],
        BLOCK_M=max(16, triton.next_power_of_2(span * group)), BAND=triton.next_power_of_2(cfg["BLOCK_N"] + span - 1),
        KV_RING=k_cache.shape[1] if window else 0, FP8=fp8,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    out = torch.empty_like(q)
    if gate is not None:
        assert gate.shape == (R, n_heads * head_dim) and gate.stride(-1) == 1 and q.dtype == torch.bfloat16
    _verify_attn_combine_kernel[(R, n_heads)](
        out_part, lse_part, seq_lens, sinks, out, gate if gate is not None else out,
        out_part.stride(0), out_part.stride(1), out_part.stride(2),
        lse_part.stride(0), lse_part.stride(1),
        sinks.stride(0), sinks.stride(1),
        out.stride(0), out.stride(1), gate.stride(0) if gate is not None else 0,
        WINDOW=window, CHUNK=cfg["CHUNK"], RING=cfg["RING"], NUM_SLOTS=num_splits,
        SLOT_BLOCK=min(64, triton.next_power_of_2(num_splits)), HEAD_DIM=head_dim, HAS_GATE=gate is not None,
        num_warps=4,
    )
    return out


def reference_decode_attention(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    seq_lens: Tensor,
    rel: Tensor,
    rel_proj: Tensor,
    sinks: Tensor,
    window: int | None = None,
    kv_ends: Tensor | None = None,
) -> Tensor:
    """Plain PyTorch reference with model.py's bf16 roundings; same arguments as decode_attention."""
    batch, n_heads, head_dim = q.shape
    n_kv = k_cache.shape[1]
    extent = rel_proj.shape[1]
    outs = []
    for b in range(batch):
        pos = int(seq_lens[b]) - 1
        end = pos + 1 if kv_ends is None else int(kv_ends[b])
        kv_start = max(0, pos - window + 1) if window else 0
        slots = torch.arange(kv_start, end, device=q.device) % (k_cache.shape[2] if window else end)
        keys = k_cache[b : b + 1, :, slots].repeat_interleave(n_heads // n_kv, dim=1)
        values = v_cache[b : b + 1, :, slots].repeat_interleave(n_heads // n_kv, dim=1)
        dist = pos - torch.arange(kv_start, end, device=q.device)[None, :]
        allowed = (dist < window) if window else torch.ones_like(dist, dtype=torch.bool)
        if kv_ends is None:
            allowed &= dist >= 0

        rel_logits = (rel[b : b + 1, None] @ rel_proj).transpose(1, 2)
        index = dist.clamp(0, extent - 1).expand(1, n_heads, -1, -1)
        bias = rel_logits.gather(-1, index).masked_fill((dist < 0) | (dist >= extent), 0.0)

        qb = q[b : b + 1, :, None]
        scores = torch.matmul(qb, keys.transpose(2, 3)) * head_dim**-0.5 + bias
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        sink = sinks[b : b + 1, :, None, None]
        probs = torch.softmax(torch.cat([scores, sink], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
        outs.append(torch.matmul(probs, values)[:, :, 0])
    return torch.cat(outs, dim=0)
