"""Fused small ops for Inkling 2 Mini decode: norms, clips, short convs, residual mixing, message gates.

Each kernel keeps model.py's math, including where values are rounded to bf16; `*_ref` are PyTorch references.
"""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice

from nano_inkling.kernels.fp8_kv import e4m3_bits, kv_scale
from nano_inkling.reference import (attention_residual, dynamic_short_conv, l2_clip, log_scale, message_gate,
                                    rms_norm, short_conv)

MAX_ROWS = 8  # blocks + partial per call
GATE_BLOCK_D = 64
ROW_WARPS = 16
GEMM_ROWS = 16  # tl.dot needs >= 16 rows
GEMM_RANKS = 16
GEMM_BK = 128
# Few rows (M <= GEMV_MAX_ROWS): G1 is one per-row kernel; each row is computed as in a 1-row step.
GEMV_MAX_ROWS = 8
GEMV_RANKS = 4
# Bit-identical for any value: the rank sums keep one rank per tile row.
GEMV_RANKS_MULTI = 16
BLEND_ROWS = 1


def _row_block(D: int) -> int:
    return triton.next_power_of_2(D)


def _nbp(nb: int) -> int:
    return max(2, triton.next_power_of_2(nb + 1))


# Attention residual helpers
@triton.jit
def _load_stack(Blocks, Partial, cols, D, stride_bj, NB: tl.constexpr, NBP: tl.constexpr):
    """[NBP, BLOCK] fp32 tile: rows 0..NB-1 = blocks, row NB = partial, rest zeros."""
    rows = tl.arange(0, NBP)
    cmask = cols < D
    blk = tl.load(Blocks + rows[:, None] * stride_bj + cols[None, :],
                  mask=(rows[:, None] < NB) & cmask[None, :], other=0.0).to(tl.float32)
    part = tl.load(Partial + cols, mask=cmask, other=0.0).to(tl.float32)
    return tl.where(rows[:, None] == NB, part[None, :], blk)


@triton.jit
def _mix_coefs(Query, Blocks, Partial, D, stride_bj, eps,
               NB: tl.constexpr, NBP: tl.constexpr, BLOCK: tl.constexpr, RAW_EMPTY: tl.constexpr):
    """Softmax weights times each row's 1/rms, so h = sum_j coef[j] * x_j. RAW_EMPTY, NB == 0: h = partial."""
    rows = tl.arange(0, NBP)
    if NB == 0 and RAW_EMPTY:
        coef = tl.where(rows == 0, 1.0, 0.0)
    else:
        sumsq = tl.zeros([NBP], dtype=tl.float32)
        dot = tl.zeros([NBP], dtype=tl.float32)
        for d0 in range(0, D, BLOCK):
            cols = d0 + tl.arange(0, BLOCK)
            x = _load_stack(Blocks, Partial, cols, D, stride_bj, NB, NBP)
            q = tl.load(Query + cols, mask=cols < D, other=0.0).to(tl.float32)
            sumsq += tl.sum(x * x, axis=1)
            dot += tl.sum(x * q[None, :], axis=1)
        rstd = tl.rsqrt(sumsq / D + eps)
        score = dot * rstd / tl.sqrt(D.to(tl.float32))
        score = tl.where(rows <= NB, score, float("-inf"))
        p = tl.exp(score - tl.max(score, axis=0))
        p = p / tl.sum(p, axis=0)
        coef = p * rstd
    return coef


@triton.jit
def _mix_chunk(Blocks, Partial, cols, D, stride_bj, coef, NB: tl.constexpr, NBP: tl.constexpr):
    x = _load_stack(Blocks, Partial, cols, D, stride_bj, NB, NBP)
    return tl.sum(x * coef[:, None], axis=0)


@triton.jit
def _mix_row(Query, Blocks, Partial, cols, D, stride_bj, eps, NB: tl.constexpr, NBP: tl.constexpr):
    """One-shot attention residual of one row; cols must cover all of D."""
    rows = tl.arange(0, NBP)
    x = _load_stack(Blocks, Partial, cols, D, stride_bj, NB, NBP)
    q = tl.load(Query + cols, mask=cols < D, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    score = tl.sum(x * q[None, :], axis=1) * rstd / tl.sqrt(D.to(tl.float32))
    score = tl.where(rows <= NB, score, float("-inf"))
    p = tl.exp(score - tl.max(score, axis=0))
    coef = p / tl.sum(p, axis=0) * rstd
    return tl.sum(x * coef[:, None], axis=0)


# 1. Attention residual (+ input RMSNorm)
@triton.jit
def _attn_residual_kernel(
    Query, Blocks, Partial, NormW, Out,
    D, eps, stride_qq,
    stride_bm, stride_bj, stride_pm, stride_wq, stride_om, stride_oq,
    NB: tl.constexpr, NBP: tl.constexpr, HAS_NORM: tl.constexpr, BLOCK: tl.constexpr,
):
    m = tl.program_id(0)
    qi = tl.program_id(1)
    Query += qi * stride_qq
    Blocks += m * stride_bm
    Partial += m * stride_pm
    Out += m * stride_om + qi * stride_oq

    coef = _mix_coefs(Query, Blocks, Partial, D, stride_bj, eps, NB, NBP, BLOCK, RAW_EMPTY=True)

    # Separate passes: a one-shot version reduces sum(h^2) in another order and is not bit-identical.
    if HAS_NORM:
        hsq = tl.zeros([BLOCK], dtype=tl.float32)
        for d0 in range(0, D, BLOCK):
            cols = d0 + tl.arange(0, BLOCK)
            h = _mix_chunk(Blocks, Partial, cols, D, stride_bj, coef, NB, NBP)
            hsq += h * h
        rstd = tl.rsqrt(tl.sum(hsq, axis=0) / D + eps)
        for d0 in range(0, D, BLOCK):
            cols = d0 + tl.arange(0, BLOCK)
            h = _mix_chunk(Blocks, Partial, cols, D, stride_bj, coef, NB, NBP)
            w = tl.load(NormW + qi * stride_wq + cols, mask=cols < D, other=0.0).to(tl.float32)
            tl.store(Out + cols, (h * rstd * w).to(Out.dtype.element_ty), mask=cols < D)
    else:
        for d0 in range(0, D, BLOCK):
            cols = d0 + tl.arange(0, BLOCK)
            h = _mix_chunk(Blocks, Partial, cols, D, stride_bj, coef, NB, NBP)
            tl.store(Out + cols, h.to(Out.dtype.element_ty), mask=cols < D)


def attn_residual_fused(query: Tensor, blocks: Tensor | None, partial: Tensor, norm_weight: Tensor | None = None,
                        eps: float = 1e-6, out: Tensor | None = None, out_dtype=torch.bfloat16) -> Tensor:
    """query [Q, D], blocks [M, NB, D] or None, partial [M, D] -> [M, Q, D] (bf16 normed, or fp32 h)."""
    M, D = partial.shape
    Q = query.shape[0]
    nb = 0 if blocks is None else blocks.shape[1]
    if blocks is None or nb == 0:
        blocks = partial.unsqueeze(1)  # never read (NB = 0)
    assert nb + 1 <= MAX_ROWS and partial.stride(-1) == 1 and blocks.stride(-1) == 1 and query.stride(-1) == 1
    has_norm = norm_weight is not None
    if out is None:
        out = torch.empty(M, Q, D, device=partial.device, dtype=out_dtype if has_norm else torch.float32)
    nw = norm_weight if has_norm else query
    _attn_residual_kernel[(M, Q)](
        query, blocks, partial, nw, out,
        D, eps, query.stride(0),
        blocks.stride(0), blocks.stride(1), partial.stride(0), nw.stride(0), out.stride(0), out.stride(1),
        NB=nb, NBP=_nbp(nb), HAS_NORM=has_norm, BLOCK=_row_block(D), num_warps=ROW_WARPS,
    )
    return out


def attn_residual_ref(query: Tensor, blocks: Tensor | None, partial: Tensor, norm_weight: Tensor | None = None,
                      eps: float = 1e-6) -> Tensor:
    Q = query.shape[0]
    if blocks is None or blocks.shape[1] == 0:
        h = partial.unsqueeze(1).expand(-1, Q, -1)
    else:
        h = attention_residual(query, blocks.unsqueeze(1), partial.unsqueeze(1))[:, 0]
    if norm_weight is None:
        return h.float()
    return torch.stack([rms_norm(h[:, i], norm_weight[i], eps) for i in range(Q)], 1).to(torch.bfloat16)


# 2a. Messages for a whole pass
@triton.jit
def _attn_rows_kernel(
    Query, Blocks, Partial, H, HN,
    D, eps, stride_qq, stride_bm, stride_bj, stride_pm, stride_hm, stride_hq, stride_nm, stride_nq,
    NB: tl.constexpr, NBP: tl.constexpr, BLOCK: tl.constexpr,
):
    """Per (row, query): h = attention residual (fp32) and hn = bf16(rmsnorm(h))."""
    m = tl.program_id(0)
    qi = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    cmask = cols < D
    h = _mix_row(Query + qi * stride_qq, Blocks + m * stride_bm, Partial + m * stride_pm, cols, D, stride_bj, eps,
                 NB, NBP)
    tl.store(H + m * stride_hm + qi * stride_hq + cols, h, mask=cmask)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / D + eps)
    # bf16 before the matmul, as model.py
    tl.store(HN + m * stride_nm + qi * stride_nq + cols, (h * rstd).to(HN.dtype.element_ty), mask=cmask)


@triton.jit
def _rank_gemm_kernel(
    X, W, Add, Out,
    M, D, w_col0, stride_xm, stride_xq, stride_wq, stride_wr, stride_am, stride_aq, stride_om, stride_oq,
    HAS_ADD: tl.constexpr, ROUND: tl.constexpr, ROWS: tl.constexpr, RB: tl.constexpr, BK: tl.constexpr,
):
    """out[m, q, r] = sum_k X[m, q, k] * W[q, r, w_col0 + k] (+ Add); bf16 in, fp32 accumulate."""
    q = tl.program_id(0)
    r = tl.program_id(1) * RB + tl.arange(0, RB)
    rows = tl.program_id(2) * ROWS + tl.arange(0, ROWS)
    rmask = rows < M
    acc = tl.zeros([ROWS, RB], dtype=tl.float32)
    for k0 in range(0, D, BK):
        k = k0 + tl.arange(0, BK)
        km = k < D
        x = tl.load(X + rows[:, None] * stride_xm + q * stride_xq + k[None, :], mask=rmask[:, None] & km[None, :], other=0.0)
        w = tl.load(W + q * stride_wq + r[None, :] * stride_wr + w_col0 + k[:, None], mask=km[:, None], other=0.0)
        acc += tl.dot(x, w)
    if HAS_ADD:
        acc += tl.load(Add + rows[:, None] * stride_am + q * stride_aq + r[None, :], mask=rmask[:, None], other=0.0)
    if ROUND:
        acc = acc.to(W.dtype.element_ty).to(tl.float32)
    tl.store(Out + rows[:, None] * stride_om + q * stride_oq + r[None, :], acc, mask=rmask[:, None])


@triton.jit
def _gate_down_rows_kernel(
    Query, Blocks, Partial, Wdown, DownMsg, H, G,
    D, eps, stride_qq,
    stride_bm, stride_bj, stride_pm, stride_wq, stride_wr, stride_dm, stride_dq, stride_hm, stride_hq,
    stride_gm, stride_gq,
    NB: tl.constexpr, NBP: tl.constexpr, RB: tl.constexpr, BLOCK: tl.constexpr,
):
    """Few-row G1: g = bf16(W_down[:, :D] . bf16(rmsnorm(h)) + down_msg)."""
    m = tl.program_id(0)
    si = tl.program_id(1)
    r = tl.program_id(2) * RB + tl.arange(0, RB)
    cols = tl.arange(0, BLOCK)
    cmask = cols < D
    # loads issued before the reductions so they overlap them; same bits
    w = tl.load(Wdown + si * stride_wq + r[:, None] * stride_wr + cols[None, :], mask=cmask[None, :], other=0.0)
    dmsg = tl.load(DownMsg + m * stride_dm + si * stride_dq + r)
    h = _mix_row(Query + si * stride_qq, Blocks + m * stride_bm, Partial + m * stride_pm, cols, D, stride_bj, eps,
                 NB, NBP)
    if tl.program_id(2) == 0:  # keep h for the blend kernel
        tl.store(H + m * stride_hm + si * stride_hq + cols, h, mask=cmask)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / D + eps)
    hn = (h * rstd).to(Wdown.dtype.element_ty).to(tl.float32)
    acc = dmsg + tl.sum(w.to(tl.float32) * hn[None, :], axis=1)
    tl.store(G + m * stride_gm + si * stride_gq + r, acc.to(Wdown.dtype.element_ty).to(tl.float32))


def _rank_gemm(x: Tensor, w: Tensor, w_col0: int, out: Tensor, add: Tensor | None, round_out: bool):
    """x [M, Q, D] bf16, w [Q, R, *] bf16 (columns w_col0 .. w_col0+D-1 used), out/add [M, Q, R] fp32."""
    M, Q, D = x.shape
    R = w.shape[1]
    assert R % GEMM_RANKS == 0 and x.stride(-1) == 1 and w.stride(-1) == 1
    a = add if add is not None else out
    _rank_gemm_kernel[(Q, R // GEMM_RANKS, triton.cdiv(M, GEMM_ROWS))](
        x, w, a, out,
        M, D, w_col0, x.stride(0), x.stride(1), w.stride(0), w.stride(1), a.stride(0), a.stride(1),
        out.stride(0), out.stride(1),
        HAS_ADD=add is not None, ROUND=round_out, ROWS=GEMM_ROWS, RB=GEMM_RANKS, BK=GEMM_BK, num_warps=4, num_stages=3,
    )


def stack_message_weights(layer_w: list[dict], loop_start: int, loop_end: int) -> dict[str, Tensor]:
    """Stack per-layer message-gate weights into [n_core, 4, ...], stream order q, k, v, mlp."""
    names = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]
    core = range(loop_start, loop_end)
    get = lambda part: torch.stack([torch.stack([layer_w[l][f"{n}.{part}.weight"] for n in names]) for l in core])
    return {"down": get("down_proj").contiguous(),       # [12, 4, 64, 2D] bf16
            "forget": get("forget_gate_proj").contiguous(),  # [12, 4, D, 64] fp32
            "message": get("message_gate_proj").contiguous(),  # [12, 4, D, 64] fp32
            # [forget; message] in bf16 (exact), [12, 4, 2D, 64]
            "gates": torch.cat([get("forget_gate_proj"), get("message_gate_proj")], dim=2).to(torch.bfloat16)}


def message_prepare_fused(msg_query: Tensor, prev_blocks: Tensor, prev_partial: Tensor, w_down: Tensor,
                          eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """All messages of one pass -> msg [M, L, S, D] and down_msg [M, L, S, R] = W_down[..., D:] @ bf16(rmsnorm(msg))."""
    L, S, D = msg_query.shape
    M = prev_partial.shape[0]
    R = w_down.shape[2]
    nb = prev_blocks.shape[1]
    assert nb + 1 <= MAX_ROWS and w_down.stride(-1) == 1 and msg_query.is_contiguous() and prev_blocks.stride(-1) == 1
    if nb == 0:
        prev_blocks = prev_partial.unsqueeze(1)
    dev = prev_partial.device
    msg = torch.empty(M, L, S, D, device=dev, dtype=torch.float32)
    msg_n = torch.empty(M, L * S, D, device=dev, dtype=w_down.dtype)  # bf16(rmsnorm(msg))
    down_msg = torch.empty(M, L, S, R, device=dev, dtype=torch.float32)
    msg_flat = msg.view(M, L * S, D)
    _attn_rows_kernel[(M, L * S)](
        msg_query, prev_blocks, prev_partial, msg_flat, msg_n,
        D, eps, D, prev_blocks.stride(0), prev_blocks.stride(1), prev_partial.stride(0),
        msg_flat.stride(0), msg_flat.stride(1), msg_n.stride(0), msg_n.stride(1),
        NB=nb, NBP=_nbp(nb), BLOCK=_row_block(D), num_warps=ROW_WARPS,
    )
    # message half of every down projection: W_down[:, D:] @ bf16(rmsnorm(msg))
    if M > 64:  # prompt chunks: cuBLAS, bf16 in, fp32 out
        wd = w_down.view(L * S, R, 2 * D)[:, :, D:]
        res = torch.bmm(msg_n.transpose(0, 1), wd.transpose(1, 2), out_dtype=torch.float32)
        down_msg.view(M, L * S, R).copy_(res.transpose(0, 1))
    else:  # decode: rows independent, bit for bit
        _rank_gemm(msg_n, w_down.view(L * S, R, 2 * D), D, down_msg.view(M, L * S, R), None, round_out=False)
    return msg, down_msg

def message_prepare_ref(msg_query: Tensor, prev_blocks: Tensor, prev_partial: Tensor) -> Tensor:
    return torch.stack([attention_residual(msg_query[j], prev_blocks.unsqueeze(1), prev_partial.unsqueeze(1))[:, 0]
                        for j in range(msg_query.shape[0])], 1)


# 2b. Message gate for one sublayer
@triton.jit
def _gate_blend_kernel(
    G, Wf, Wm, H, Msg, SqPart,
    M, D, stride_gm, stride_gq, stride_wq, stride_wd, stride_hm, stride_hq, stride_mm, stride_mq,
    stride_sm, stride_sq,
    R: tl.constexpr, BD: tl.constexpr, ROWS: tl.constexpr, USE_DOT: tl.constexpr,
):
    """G2: out = (1 - tanh(W_f g)) * h + tanh(W_m g) * msg, over h. ieee: full fp32 products, no TF32."""
    si = tl.program_id(0)
    c = tl.program_id(1)
    rows = tl.program_id(2) * ROWS + tl.arange(0, ROWS)
    rmask = rows < M
    d = c * BD + tl.arange(0, BD)
    dmask = d < D
    k = tl.arange(0, R)
    woff = si * stride_wq + d[None, :] * stride_wd + k[:, None]  # [R, BD]: transposed weight tile
    wf = tl.load(Wf + woff, mask=dmask[None, :], other=0.0).to(tl.float32)
    wm = tl.load(Wm + woff, mask=dmask[None, :], other=0.0).to(tl.float32)
    if USE_DOT:
        g = tl.load(G + rows[:, None] * stride_gm + si * stride_gq + k[None, :], mask=rmask[:, None], other=0.0)
        forget = libdevice.tanh(tl.dot(g, wf, input_precision="ieee"))
        mgate = libdevice.tanh(tl.dot(g, wm, input_precision="ieee"))
        m2 = rmask[:, None] & dmask[None, :]
        hp = H + rows[:, None] * stride_hm + si * stride_hq + d[None, :]
        h = tl.load(hp, mask=m2, other=0.0)
        msg = tl.load(Msg + rows[:, None] * stride_mm + si * stride_mq + d[None, :], mask=m2, other=0.0)
        out = (1 - forget) * h + mgate * msg
        tl.store(hp, out, mask=m2)
        tl.store(SqPart + rows * stride_sm + si * stride_sq + c, tl.sum(out * out, axis=1), mask=rmask)
    else:
        for i in tl.static_range(ROWS):
            m = tl.program_id(2) * ROWS + i
            if m < M:
                # row loads first; hoisting all rows as [ROWS, .] tiles is not bit-identical
                g = tl.load(G + m * stride_gm + si * stride_gq + k)
                hp = H + m * stride_hm + si * stride_hq + d
                h = tl.load(hp, mask=dmask, other=0.0)
                msg = tl.load(Msg + m * stride_mm + si * stride_mq + d, mask=dmask, other=0.0)
                forget = libdevice.tanh(tl.sum(wf * g[:, None], axis=0))
                mgate = libdevice.tanh(tl.sum(wm * g[:, None], axis=0))
                out = (1 - forget) * h + mgate * msg
                tl.store(hp, out, mask=dmask)
                tl.store(SqPart + m * stride_sm + si * stride_sq + c, tl.sum(out * out, axis=0))


@triton.jit
def _gate_norm_kernel(
    H, SqPart, NormW, Out,
    D, eps, stride_hm, stride_hq, stride_sm, stride_sq, stride_wq, stride_om, stride_oq,
    NCHUNK: tl.constexpr, NCP: tl.constexpr, BLOCK: tl.constexpr,
):
    """G3: bf16 rmsnorm(out, gain) from G2's per-chunk sums of squares."""
    m = tl.program_id(0)
    si = tl.program_id(1)
    j = tl.arange(0, NCP)
    cols = tl.arange(0, BLOCK)
    sq = tl.load(SqPart + m * stride_sm + si * stride_sq + j, mask=j < NCHUNK, other=0.0)
    h = tl.load(H + m * stride_hm + si * stride_hq + cols, mask=cols < D, other=0.0)
    w = tl.load(NormW + si * stride_wq + cols, mask=cols < D, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(sq, axis=0) / D + eps)
    tl.store(Out + m * stride_om + si * stride_oq + cols, (h * rstd * w).to(Out.dtype.element_ty), mask=cols < D)


def message_gate_fused(query: Tensor, blocks: Tensor, partial: Tensor, msg: Tensor, down_msg: Tensor,
                       w_down: Tensor, w_forget: Tensor, w_message: Tensor, norm_weight: Tensor,
                       eps: float = 1e-6) -> Tensor:
    """Attention residual + message gate + input RMSNorm for S streams -> [M, S, D] bf16."""
    M, D = partial.shape
    S, R = w_down.shape[0], w_down.shape[1]
    Q = query.shape[0]
    nb = blocks.shape[1]
    assert Q in (1, S) and nb + 1 <= MAX_ROWS
    for t in (w_down, w_forget, w_message, msg, down_msg, norm_weight, blocks, partial):
        assert t.stride(-1) == 1
    assert w_forget.stride() == w_message.stride()
    dev = partial.device
    h = torch.empty(M, S, D, device=dev, dtype=torch.float32)
    g = torch.empty(M, S, R, device=dev, dtype=torch.float32)
    nchunk = triton.cdiv(D, GATE_BLOCK_D)
    sq = torch.empty(M, S, nchunk, device=dev, dtype=torch.float32)
    out = torch.empty(M, S, D, device=dev, dtype=torch.bfloat16)
    if nb == 0:  # never read
        blocks = partial.unsqueeze(1)
    qs = query.stride(0) if Q > 1 else 0
    if M <= GEMV_MAX_ROWS:
        # G1, few rows: one per-row kernel
        rb = GEMV_RANKS_MULTI if S > 1 else GEMV_RANKS
        _gate_down_rows_kernel[(M, S, R // rb)](
            query, blocks, partial, w_down, down_msg, h, g,
            D, eps, qs,
            blocks.stride(0), blocks.stride(1), partial.stride(0), w_down.stride(0), w_down.stride(1),
            down_msg.stride(0), down_msg.stride(1), h.stride(0), h.stride(1), g.stride(0), g.stride(1),
            NB=nb, NBP=_nbp(nb), RB=rb, BLOCK=_row_block(D), num_warps=ROW_WARPS,
        )
    else:
        # G1a: h and bf16(rmsnorm(h))
        hn = torch.empty(M, S, D, device=dev, dtype=w_down.dtype)
        _attn_rows_kernel[(M, S)](
            query, blocks, partial, h, hn,
            D, eps, qs, blocks.stride(0), blocks.stride(1), partial.stride(0),
            h.stride(0), h.stride(1), hn.stride(0), hn.stride(1),
            NB=nb, NBP=_nbp(nb), BLOCK=_row_block(D), num_warps=ROW_WARPS,
        )
        # G1b: g = bf16(W_down[:, :D] @ hn + down_msg)
        _rank_gemm(hn, w_down, 0, g, down_msg, round_out=True)
    few = M <= GEMV_MAX_ROWS
    blend_rows = min(triton.next_power_of_2(M), BLEND_ROWS) if few else GEMM_ROWS
    ncp = triton.next_power_of_2(nchunk)
    _gate_blend_kernel[(S, nchunk, triton.cdiv(M, blend_rows))](
        g, w_forget, w_message, h, msg, sq,
        M, D, g.stride(0), g.stride(1), w_forget.stride(0), w_forget.stride(1), h.stride(0), h.stride(1),
        msg.stride(0), msg.stride(1), sq.stride(0), sq.stride(1),
        R=R, BD=GATE_BLOCK_D, ROWS=blend_rows, USE_DOT=not few, num_warps=4,
    )
    _gate_norm_kernel[(M, S)](
        h, sq, norm_weight, out,
        D, eps, h.stride(0), h.stride(1), sq.stride(0), sq.stride(1), norm_weight.stride(0), out.stride(0),
        out.stride(1), NCHUNK=nchunk, NCP=ncp, BLOCK=_row_block(D), num_warps=ROW_WARPS,
    )
    return out


def message_gate_ref(query: Tensor, blocks: Tensor, partial: Tensor, msg: Tensor, gate_w: list[dict],
                     norm_weight: Tensor, eps: float = 1e-6) -> Tensor:
    """gate_w[s]: stream s's down_proj, forget_gate_proj and message_gate_proj weights."""
    S = len(gate_w)
    h = attention_residual(query, blocks.unsqueeze(1), partial.unsqueeze(1))[:, 0]
    outs = []
    for s in range(S):
        hs = h[:, s if h.shape[1] > 1 else 0]
        w = {"g." + k: v for k, v in gate_w[s].items()}
        outs.append(rms_norm(message_gate(w, "g", hs, msg[:, s], eps), norm_weight[s], eps))
    return torch.stack(outs, 1).to(torch.bfloat16)


# Conv inputs may still be unsummed (gemv split-K partials, MoE slot rows): the conv sums them while
# loading, in the order of the summing kernel it replaces, so results are bit-identical.
def _act(x) -> tuple:
    """(tensor, M, C, row stride, part stride, PARTS, NSUM) for _load_act."""
    if isinstance(x, Tensor):
        assert x.dim() == 2 and x.stride(-1) == 1
        return x, x.shape[0], x.shape[1], x.stride(0), 0, 0, 1
    if hasattr(x, "parts"):  # gemv.SplitK
        assert x.dtype == torch.bfloat16 and x.parts.stride(-1) == 1
        S, M, C = x.parts.shape
        return x.parts, M, C, x.parts.stride(1), x.parts.stride(0), 1, S
    rows = x.rows  # moe.SlotRows
    assert rows.is_contiguous() and rows.dtype == torch.float32
    M, S, C = rows.shape
    return rows, M, C, rows.stride(0), rows.stride(1), 2, S


# 3. Between the q/k/v/rel projections and attention
@triton.jit
def _clip_head(x, threshold):
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    return x * tl.minimum(threshold / (norm + 1e-6), 1.0)


@triton.jit
def _load_act(X, row, c, mask, stride_xm, stride_xs, PARTS: tl.constexpr, NSUM: tl.constexpr):
    """Row `row` of a conv input in fp32. PARTS 0: plain, 1: split-K partials, 2: MoE slot rows."""
    if PARTS == 0:
        v = tl.load(X + row * stride_xm + c, mask=mask, other=0.0).to(tl.float32)
    elif PARTS == 1:
        v = tl.zeros(c.shape, dtype=tl.float32)
        for s in tl.static_range(NSUM):
            v += tl.load(X + s * stride_xs + row * stride_xm + c, mask=mask, other=0.0)
        v = v.to(tl.bfloat16).to(tl.float32)
    else:
        k = tl.arange(0, NSUM)
        y = tl.load(X + row * stride_xm + k[:, None] * stride_xs + c[None, :], mask=mask[None, :], other=0.0)
        v = tl.sum(y.to(tl.float32), axis=0).to(tl.bfloat16).to(tl.float32)
    return v


@triton.jit
def _conv_context(X, State, m, c, cmask, stride_xm, stride_xs, stride_sm_in, stride_sc,
                  KERNEL: tl.constexpr, SEQ_BLOCK: tl.constexpr, PARTS: tl.constexpr, NSUM: tl.constexpr):
    """(x_m, context [C, K]) oldest first. SEQ_BLOCK: rows are consecutive tokens of one sequence."""
    j = tl.arange(0, KERNEL)
    x = _load_act(X, m, c, cmask, stride_xm, stride_xs, PARTS, NSUM)
    if SEQ_BLOCK:
        src = m + j  # index into [state_0 .. state_{K-2}, x_0, x_1, ...]
        in_state = src < KERNEL - 1
        old = tl.load(State + c[:, None] * stride_sc + src[None, :], mask=cmask[:, None] & in_state[None, :],
                      other=0.0)
        for jj in tl.static_range(KERNEL - 1):
            r = m + jj - (KERNEL - 1)
            xr = _load_act(X, r, c, cmask & (r >= 0), stride_xm, stride_xs, PARTS, NSUM)
            old = tl.where((j[None, :] == jj) & (r >= 0), xr[:, None], old)
    else:
        old = tl.load(State + m * stride_sm_in + c[:, None] * stride_sc + j[None, :],
                      mask=cmask[:, None] & (j[None, :] < KERNEL - 1), other=0.0)
    return x, tl.where(j[None, :] == KERNEL - 1, x[:, None], old)


@triton.jit
def _store_conv_state(StateOut, ctx, m, c, cmask, stride_sm, stride_sc, KERNEL: tl.constexpr):
    """New state = context columns 1..K-1; the barrier orders every read of the old state before the write."""
    j = tl.arange(0, KERNEL)
    tl.debug_barrier()
    tl.store(StateOut + m * stride_sm + c[:, None] * stride_sc + j[None, :] - 1, ctx,
             mask=cmask[:, None] & (j[None, :] >= 1))


@triton.jit
def _short_conv_head(X, State, StateOut, Wconv, DynIn, DynProj, m, h, d, dmask, D, conv_div,
                     stride_xm, stride_xs, stride_sm_in, stride_sm, stride_sc, stride_wc, stride_wl, stride_dm,
                     stride_pr, DYNAMIC: tl.constexpr, KERNEL: tl.constexpr, HD: tl.constexpr, BLOCK: tl.constexpr,
                     SEQ_BLOCK: tl.constexpr, PARTS: tl.constexpr, NSUM: tl.constexpr):
    """Short conv of one k/v head (static, or static + dynamic taps); updates the state; bf16-rounded."""
    c = h * HD + d
    j = tl.arange(0, KERNEL)
    x, ctx = _conv_context(X, State, m, c, dmask, stride_xm, stride_xs, stride_sm_in, stride_sc, KERNEL, SEQ_BLOCK,
                           PARTS, NSUM)
    if DYNAMIC:
        lag = KERNEL - 1 - j
        dyn = tl.zeros([KERNEL], dtype=tl.float32)
        P = DynProj + (h * KERNEL + lag)[:, None] * stride_pr
        for d0 in range(0, D, BLOCK):
            cols = d0 + tl.arange(0, BLOCK)
            inp = tl.load(DynIn + m * stride_dm + cols, mask=cols < D, other=0.0).to(tl.float32)
            w = tl.load(P + cols[None, :], mask=cols[None, :] < D, other=0.0).to(tl.float32)
            dyn += tl.sum(w * inp[None, :], axis=1)
        dyn = dyn.to(DynProj.dtype.element_ty).to(tl.float32)  # bf16, as F.linear in the reference
        static = tl.load(Wconv + lag[None, :] * stride_wl + c[:, None] * stride_wc, mask=dmask[:, None], other=0.0)
        taps = static.to(tl.float32) + dyn[None, :]
        y = (tl.sum(ctx * taps, axis=1) + x) / conv_div  # conv_div = sqrt(2K + 1)
    else:
        taps = tl.load(Wconv + c[:, None] * stride_wc + j[None, :] * stride_wl, mask=dmask[:, None], other=0.0)
        y = (tl.sum(ctx * taps.to(tl.float32), axis=1) + x) / conv_div  # conv_div = sqrt(K + 1)
    _store_conv_state(StateOut, ctx, m, c, dmask, stride_sm, stride_sc, KERNEL)
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _store_kv(Cache, Scale, y, m, h, slot, d, stride_cb, stride_ch, stride_cs, stride_sb, stride_sh,
              FP8: tl.constexpr):
    ptr = Cache + m * stride_cb + h * stride_ch + slot * stride_cs + d
    if FP8:  # quantize the bf16 value, as reference.quantize_kv
        y = y.to(tl.bfloat16).to(tl.float32)
        scale = kv_scale(tl.max(tl.abs(y), axis=0))
        tl.store(ptr, e4m3_bits(y, scale))
        tl.store(Scale + m * stride_sb + h * stride_sh + slot, scale)
    else:
        tl.store(ptr, y.to(Cache.dtype.element_ty))


@triton.jit
def _qk_post_kernel(
    Q, K, V, Rel, QScale, RelScale, Pos,
    Wk, Wv, KState, VState, KStateOut, VStateOut, KDynIn, VDynIn, KProj, VProj,
    QOut, RelOut, KCache, VCache, KScale, VScale,
    D, qk_clip, rel_clip, eps, log_alpha, log_floor, conv_div,
    stride_qm, stride_km, stride_vm, stride_kvs, stride_rm, stride_qsh, stride_rsh,
    stride_wc, stride_wl, stride_sm_in, stride_sm, stride_sc, stride_dkm, stride_dvm, stride_pr,
    stride_qom, stride_qoh, stride_rom, stride_roh,
    stride_cb, stride_ch, stride_cs, cache_len, stride_sb, stride_sh,
    HQ: tl.constexpr, HKV: tl.constexpr, HD: tl.constexpr, DREL: tl.constexpr,
    DYNAMIC: tl.constexpr, LOG_SCALE: tl.constexpr, HAS_REL: tl.constexpr,
    KERNEL: tl.constexpr, BLOCK: tl.constexpr, SEQ_BLOCK: tl.constexpr, PARTS: tl.constexpr, NSUM: tl.constexpr,
    FP8: tl.constexpr = False,  # fp8 cache (int8 view) + fp32 scales [B, HKV, S]
):
    m = tl.program_id(0)
    i = tl.program_id(1)  # q heads, then k, v, then rel heads
    d = tl.arange(0, HD)
    pos = tl.load(Pos + m)
    # full-layer log-scale tau
    tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1).to(tl.float32) / log_floor, 1.0))

    if i < HQ:  # query head
        x = tl.load(Q + m * stride_qm + i * HD + d).to(tl.float32)
        x = x * tl.load(QScale + i * stride_qsh + d).to(tl.float32)
        x = _clip_head(x, qk_clip).to(tl.bfloat16).to(tl.float32)
        if LOG_SCALE:
            x = (x * tau).to(tl.bfloat16).to(tl.float32)
        tl.store(QOut + m * stride_qom + i * stride_qoh + d, x.to(QOut.dtype.element_ty))
    elif i < HQ + 2 * HKV:  # key/value head: conv, clip/norm, cache write
        slot = pos % cache_len  # ring in sliding visits
        is_k = i < HQ + HKV
        h = tl.where(is_k, i - HQ, i - HQ - HKV)
        dmask = d < HD
        if is_k:
            y = _short_conv_head(K, KState, KStateOut, Wk, KDynIn, KProj, m, h, d, dmask, D, conv_div,
                                 stride_km, stride_kvs, stride_sm_in, stride_sm, stride_sc, stride_wc, stride_wl,
                                 stride_dkm, stride_pr, DYNAMIC, KERNEL, HD, BLOCK, SEQ_BLOCK, PARTS, NSUM)
            y = _clip_head(y, qk_clip)
            _store_kv(KCache, KScale, y, m, h, slot, d, stride_cb, stride_ch, stride_cs, stride_sb, stride_sh, FP8)
        else:
            y = _short_conv_head(V, VState, VStateOut, Wv, VDynIn, VProj, m, h, d, dmask, D, conv_div,
                                 stride_vm, stride_kvs, stride_sm_in, stride_sm, stride_sc, stride_wc, stride_wl,
                                 stride_dvm, stride_pr, DYNAMIC, KERNEL, HD, BLOCK, SEQ_BLOCK, PARTS, NSUM)
            y = y * tl.rsqrt(tl.sum(y * y, axis=0) / HD + eps)  # RMSNorm without gain
            _store_kv(VCache, VScale, y, m, h, slot, d, stride_cb, stride_ch, stride_cs, stride_sb, stride_sh, FP8)
    else:
        if HAS_REL:  # relative-bias head
            h = i - HQ - 2 * HKV
            rm = d < DREL
            x = tl.load(Rel + m * stride_rm + h * DREL + d, mask=rm, other=0.0).to(tl.float32)
            x = x * tl.load(RelScale + h * stride_rsh + d, mask=rm, other=0.0).to(tl.float32)
            x = _clip_head(x, rel_clip).to(tl.bfloat16).to(tl.float32)
            if LOG_SCALE:
                x = (x * tau).to(tl.bfloat16).to(tl.float32)
            tl.store(RelOut + m * stride_rom + h * stride_roh + d, x.to(RelOut.dtype.element_ty), mask=rm)


def qk_post_fused(q: Tensor, k: Tensor, v: Tensor, positions: Tensor, q_scale: Tensor,
                  k_conv_w: Tensor, v_conv_w: Tensor, k_state: Tensor, v_state: Tensor,
                  k_cache: Tensor, v_cache: Tensor, *, full: bool,
                  k_dyn_in: Tensor | None = None, v_dyn_in: Tensor | None = None,
                  k_dyn_proj: Tensor | None = None, v_dyn_proj: Tensor | None = None,
                  rel: Tensor | None = None, rel_scale: Tensor | None = None,
                  qk_clip: float = 22.627416997969522, rel_clip: float = 8.0, eps: float = 1e-6,
                  log_alpha: float = 0.1, log_floor: float = 8192.0, n_heads: int = 24, n_kv_heads: int = 8,
                  head_dim: int = 128, k_state_out: Tensor | None = None,
                  v_state_out: Tensor | None = None, k_scale: Tensor | None = None,
                  v_scale: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    """Raw projections -> (q [M, HQ, HD], rel [M, HQ, 16] or None) bf16; writes the KV cache and conv state.
    With k/v_state_out, rows are one sequence's verify block and k/v_state is read only.
    With k/v_scale, the cache is fp8 (one scale per position and head)."""
    M = q.shape[0]
    HQ, HKV, HD = n_heads, n_kv_heads, head_dim
    kernel = k_state.shape[-1] + 1
    (k, _, _, stride_km, stride_ks, parts, nsum), (v, _, _, stride_vm, stride_vs, parts_v, nsum_v) = _act(k), _act(v)
    assert (parts, nsum, stride_ks) == (parts_v, nsum_v, stride_vs) and parts != 2
    for t in (q, k, v, k_state, v_state, k_cache, v_cache, q_scale):
        assert t.stride(-1) == 1
    assert k_state.stride() == v_state.stride() and k_cache.stride() == v_cache.stride()
    seq_block = k_state_out is not None
    if seq_block:
        assert k_state.dim() == 2 and k_state_out.stride() == v_state_out.stride() and stride_km == stride_vm
        assert k_state_out.stride(1) == k_state.stride(0)  # the kernel uses one channel stride for both
        stride_sm_in, stride_sm, stride_sc = 0, k_state_out.stride(0), k_state.stride(0)
    else:
        k_state_out, v_state_out = k_state, v_state
        stride_sm_in, stride_sm, stride_sc = k_state.stride(0), k_state.stride(0), k_state.stride(1)
    assert k_conv_w.stride() == v_conv_w.stride() and positions.dtype in (torch.int32, torch.int64)
    if full:  # static_weight is [K, C]
        stride_wc, stride_wl = k_conv_w.stride(1), k_conv_w.stride(0)
        assert k_dyn_proj.stride() == v_dyn_proj.stride() and k_dyn_in.stride(-1) == 1 and v_dyn_in.stride(-1) == 1
    else:  # conv1d weight is [C, K]
        stride_wc, stride_wl = k_conv_w.stride(0), k_conv_w.stride(1)
        k_dyn_in = v_dyn_in = q  # unused
        k_dyn_proj = v_dyn_proj = q_scale
    q_out = torch.empty(M, HQ, HD, device=q.device, dtype=torch.bfloat16)
    has_rel = rel is not None
    drel = rel_scale.shape[-1] if has_rel else 16
    rel_out = torch.empty(M, HQ, drel, device=q.device, dtype=torch.bfloat16) if has_rel else q_out
    rel_in, rel_sc = (rel, rel_scale) if has_rel else (q, q_scale)
    D = k_dyn_in.shape[-1]
    n_prog = HQ + 2 * HKV + (HQ if has_rel else 0)
    fp8 = k_scale is not None
    if fp8:
        assert k_cache.dtype == torch.float8_e4m3fn and k_scale.stride() == v_scale.stride() and k_scale.stride(-1) == 1
        k_cache, v_cache = k_cache.view(torch.int8), v_cache.view(torch.int8)
    else:
        k_scale = v_scale = q_scale  # unused
    _qk_post_kernel[(M, n_prog)](
        q, k, v, rel_in, q_scale, rel_sc, positions,
        k_conv_w, v_conv_w, k_state, v_state, k_state_out, v_state_out, k_dyn_in, v_dyn_in, k_dyn_proj, v_dyn_proj,
        q_out, rel_out, k_cache, v_cache, k_scale, v_scale,
        D, qk_clip, rel_clip, eps, log_alpha, log_floor, math.sqrt((2 * kernel if full else kernel) + 1),
        q.stride(0), stride_km, stride_vm, stride_ks, rel_in.stride(0), q_scale.stride(0), rel_sc.stride(0),
        stride_wc, stride_wl, stride_sm_in, stride_sm, stride_sc, k_dyn_in.stride(0), v_dyn_in.stride(0),
        k_dyn_proj.stride(0),
        q_out.stride(0), q_out.stride(1), rel_out.stride(0), rel_out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.shape[2],
        k_scale.stride(0) if fp8 else 0, k_scale.stride(1) if fp8 else 0,
        HQ=HQ, HKV=HKV, HD=HD, DREL=drel, DYNAMIC=full, LOG_SCALE=full, HAS_REL=has_rel,
        KERNEL=kernel, BLOCK=_row_block(D), SEQ_BLOCK=seq_block, PARTS=parts, NSUM=nsum, FP8=fp8, num_warps=8,
    )
    return q_out, (rel_out if has_rel else None)


def qk_post_ref(q, k, v, positions, q_scale, k_conv_w, v_conv_w, k_state, v_state, k_cache, v_cache, *, full,
                k_dyn_in=None, v_dyn_in=None, k_dyn_proj=None, v_dyn_proj=None, rel=None, rel_scale=None,
                qk_clip=22.627416997969522, rel_clip=8.0, eps=1e-6, log_alpha=0.1, log_floor=8192,
                n_heads=24, n_kv_heads=8, head_dim=128):
    M = q.shape[0]

    class _Cfg:
        log_scaling_alpha, log_scaling_n_floor = log_alpha, log_floor

    pos = positions.long()
    slot = pos % k_cache.shape[2]
    qh = l2_clip(q.view(1, M, n_heads, head_dim), qk_clip, q_scale)
    if full:
        qh = log_scale(qh, pos, _Cfg)
    k3, v3 = k.view(M, 1, -1), v.view(M, 1, -1)
    if full:
        kc = dynamic_short_conv(k3, k_dyn_in.view(M, 1, -1), k_conv_w, k_dyn_proj, n_kv_heads, k_state)
        vc = dynamic_short_conv(v3, v_dyn_in.view(M, 1, -1), v_conv_w, v_dyn_proj, n_kv_heads, v_state)
    else:
        kc = short_conv(k3, k_conv_w, k_state)
        vc = short_conv(v3, v_conv_w, v_state)
    kc = l2_clip(kc.view(M, 1, n_kv_heads, head_dim), qk_clip)
    vc = rms_norm(vc.view(M, 1, n_kv_heads, head_dim), None, eps)
    for m in range(M):  # 1-element tensor index: no host sync, graph-capturable
        k_cache[m, :, slot[m : m + 1]] = kc[m, 0].unsqueeze(1)
        v_cache[m, :, slot[m : m + 1]] = vc[m, 0].unsqueeze(1)
    rel_out = None
    if rel is not None:
        rel_out = l2_clip(rel.view(1, M, n_heads, -1), rel_clip, rel_scale)
        if full:
            rel_out = log_scale(rel_out, pos, _Cfg)
        rel_out = rel_out[0]
    return qh[0], rel_out


# 4. Post-attention / post-MoE short conv + residual add
@triton.jit
def _conv_residual_kernel(
    X, State, StateOut, W, Res, Out,
    C, conv_div, stride_xm, stride_xs, stride_sm_in, stride_sm, stride_sc, stride_wc, stride_rm, stride_om,
    HAS_RES: tl.constexpr, KERNEL: tl.constexpr, BLOCK: tl.constexpr, SEQ_BLOCK: tl.constexpr,
    PARTS: tl.constexpr, NSUM: tl.constexpr,
):
    """out = res + bf16(short_conv(x)) in Out's dtype; updates the conv state."""
    m = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cm = c < C
    j = tl.arange(0, KERNEL)
    if HAS_RES:
        res = tl.load(Res + m * stride_rm + c, mask=cm, other=0.0).to(tl.float32)
    w = tl.load(W + c[:, None] * stride_wc + j[None, :], mask=cm[:, None], other=0.0).to(tl.float32)
    x, ctx = _conv_context(X, State, m, c, cm, stride_xm, stride_xs, stride_sm_in, stride_sc, KERNEL, SEQ_BLOCK,
                           PARTS, NSUM)
    y = (tl.sum(ctx * w, axis=1) + x) / conv_div  # conv_div = sqrt(K + 1)
    y = y.to(tl.bfloat16).to(tl.float32)  # short_conv returns bf16
    _store_conv_state(StateOut, ctx, m, c, cm, stride_sm, stride_sc, KERNEL)
    if HAS_RES:
        y += res
    tl.store(Out + m * stride_om + c, y.to(Out.dtype.element_ty), mask=cm)


def conv_residual_fused(x: Tensor, conv_w: Tensor, state: Tensor, residual: Tensor | None,
                        out_dtype=torch.float32, out: Tensor | None = None, block: int = 128,
                        state_out: Tensor | None = None) -> Tensor:
    """x [M, C] (or gemv.SplitK / moe.SlotRows), state [M, C, K-1] fp32 updated in place; state_out: verify block."""
    x, M, C, stride_xm, stride_xs, parts, nsum = _act(x)
    assert state.stride(-1) == 1 and conv_w.stride(-1) == 1
    if parts == 2:  # must match moe._sum_slots_kernel's tile
        block = 256
        assert C % block == 0
    if out is None:
        out = torch.empty(M, C, device=x.device, dtype=out_dtype)
    res = residual if residual is not None else out  # (never read without HAS_RES)
    if state_out is not None:
        assert state.dim() == 2 and state_out.stride(1) == state.stride(0)
        stride_sm_in, stride_sm, stride_sc = 0, state_out.stride(0), state.stride(0)
    else:
        state_out, stride_sm_in, stride_sm, stride_sc = state, state.stride(0), state.stride(0), state.stride(1)
    _conv_residual_kernel[(M, triton.cdiv(C, block))](
        x, state, state_out, conv_w, res, out,
        C, math.sqrt(state.shape[-1] + 2), stride_xm, stride_xs, stride_sm_in, stride_sm, stride_sc,
        conv_w.stride(0), res.stride(0), out.stride(0),
        HAS_RES=residual is not None, KERNEL=state.shape[-1] + 1, BLOCK=block, SEQ_BLOCK=state_out is not state,
        PARTS=parts, NSUM=nsum, num_warps=4,
    )
    return out


def conv_residual_ref(x, conv_w, state, residual, out_dtype=torch.float32):
    y = short_conv(x.unsqueeze(1), conv_w, state)[:, 0].float()
    if residual is not None:
        y = residual.float() + y
    return y.to(out_dtype)
