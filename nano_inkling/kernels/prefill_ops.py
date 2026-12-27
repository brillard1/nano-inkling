"""Glue kernels for prefill (T consecutive tokens per sequence), keeping model.py's math and bf16 roundings.

A token's short conv reads earlier tokens of the chunk; only the first K-1 tokens read the conv state.
"""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice

from nano_inkling.kernels.fp8_kv import e4m3_bits, kv_scale
from nano_inkling.reference import dynamic_short_conv, l2_clip, log_scale, rms_norm, short_conv

BLOCK_T = 16


@triton.jit
def _head_post_kernel(X, Scale, Out, N, T, start, clip, log_alpha, log_floor,
                      stride_xn, stride_sh, stride_on, stride_oh,
                      D: tl.constexpr, DP: tl.constexpr, LOG_SCALE: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, DP)
    ok = (rows < N)[:, None] & (d < D)[None, :]
    x = tl.load(X + rows[:, None] * stride_xn + h * D + d[None, :], mask=ok, other=0.0).to(tl.float32)
    x = x * tl.load(Scale + h * stride_sh + d, mask=d < D, other=0.0).to(tl.float32)[None, :]
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    x = (x * tl.minimum(clip / (norm + 1e-6), 1.0)[:, None]).to(tl.bfloat16).to(tl.float32)
    if LOG_SCALE:
        pos = start + rows % T
        tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1).to(tl.float32) / log_floor, 1.0))
        x = x * tau[:, None]
    tl.store(Out + rows[:, None] * stride_on + h * stride_oh + d[None, :], x.to(Out.dtype.element_ty), mask=ok)


def head_post(x: Tensor, scale: Tensor, n_heads: int, clip: float, T: int, start: int, log_scaling: bool,
              log_alpha: float = 0.1, log_floor: float = 8192.0) -> Tensor:
    """x [N, H*D], rows = B sequences x T tokens (token t at start + t) -> [N, H, D] bf16."""
    N = x.shape[0]
    D = x.shape[1] // n_heads
    scale = scale.reshape(-1, D).expand(n_heads, D)  # [H, D], or one [D] row shared by all heads
    assert x.stride(-1) == 1 and scale.stride(-1) == 1
    out = torch.empty(N, n_heads, D, device=x.device, dtype=torch.bfloat16)
    _head_post_kernel[(triton.cdiv(N, BLOCK_T), n_heads)](
        x, scale, out, N, T, start, clip, log_alpha, log_floor,
        x.stride(0), scale.stride(0), out.stride(0), out.stride(1),
        D=D, DP=max(16, triton.next_power_of_2(D)), LOG_SCALE=log_scaling, BLOCK_T=BLOCK_T, num_warps=4)
    return out


def head_post_ref(x, scale, n_heads, clip, T, start, log_scaling, cfg=None):
    from nano_inkling.config import InklingConfig
    cfg = cfg or InklingConfig()
    N = x.shape[0]
    B = N // T
    y = l2_clip(x.reshape(B, T, n_heads, -1), clip, scale)
    if log_scaling:
        y = log_scale(y, torch.arange(start, start + T, device=x.device), cfg)
    return y.reshape(N, n_heads, -1)


@triton.jit
def _seq_kv_post_kernel(X, W, Dyn, State, Cache, Scale, T, start, clip, eps, conv_div,
                        stride_xb, stride_xt, stride_wc, stride_wl, stride_db, stride_dt, stride_dh,
                        stride_sb, stride_sc, stride_cb, stride_ch, stride_cs, stride_qb, stride_qh,
                        HD: tl.constexpr, KERNEL: tl.constexpr, DYNAMIC: tl.constexpr, IS_K: tl.constexpr,
                        BLOCK_T: tl.constexpr, FP8: tl.constexpr = False):
    """One program: BLOCK_T tokens x one k/v head of one sequence."""
    b = tl.program_id(0)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(2)
    t_ok = t < T
    c = h * HD + tl.arange(0, HD)
    xb = X + b * stride_xb
    x = tl.load(xb + t[:, None] * stride_xt + c[None, :], mask=t_ok[:, None], other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_T, HD], dtype=tl.float32)
    for lag in tl.static_range(KERNEL):
        src = t - lag  # < 0: the input is in the conv state
        if lag == 0:
            xs = x
        else:
            from_chunk = tl.load(xb + src[:, None] * stride_xt + c[None, :],
                                 mask=(t_ok & (src >= 0))[:, None], other=0.0).to(tl.float32)
            # state column K-2 holds the newest input
            from_state = tl.load(State + b * stride_sb + c[None, :] * stride_sc + (KERNEL - 1 + src)[:, None],
                                 mask=(t_ok & (src < 0))[:, None], other=0.0)
            xs = from_chunk + from_state
        if DYNAMIC:  # static_weight is [K, C]
            tap = tl.load(W + lag * stride_wl + c * stride_wc).to(tl.float32)[None, :]
            dyn = tl.load(Dyn + b * stride_db + t * stride_dt + h * stride_dh + lag, mask=t_ok, other=0.0)
            acc += xs * (tap + dyn.to(tl.float32)[:, None])
        else:  # conv1d weight [C, K]: column K-1 is the current token
            tap = tl.load(W + c * stride_wc + (KERNEL - 1 - lag) * stride_wl).to(tl.float32)
            acc += xs * tap[None, :]
    y = ((acc + x) / conv_div).to(tl.bfloat16).to(tl.float32)
    if IS_K:
        norm = tl.sqrt(tl.sum(y * y, axis=1))
        y = y * tl.minimum(clip / (norm + 1e-6), 1.0)[:, None]
    else:  # RMSNorm without gain
        y = y * tl.rsqrt(tl.sum(y * y, axis=1) / HD + eps)[:, None]
    dst = Cache + b * stride_cb + h * stride_ch + (start + t)[:, None] * stride_cs + tl.arange(0, HD)[None, :]
    if FP8:  # quantize the bf16 value, as reference.quantize_kv
        y = y.to(tl.bfloat16).to(tl.float32)
        scale = kv_scale(tl.max(tl.abs(y), axis=1))
        tl.store(dst, e4m3_bits(y, scale[:, None]), mask=t_ok[:, None])
        tl.store(Scale + b * stride_qb + h * stride_qh + start + t, scale, mask=t_ok)
    else:
        tl.store(dst, y.to(Cache.dtype.element_ty), mask=t_ok[:, None])


def seq_kv_post(x: Tensor, conv_w: Tensor, state: Tensor, cache: Tensor, start: int, *, is_k: bool, full: bool,
                dyn: Tensor | None = None, clip: float = 22.627416997969522, eps: float = 1e-6,
                scale: Tensor | None = None) -> None:
    """x [B, T, KV*HD] raw k or v; state [B, C, K-1] read only; writes cache [B, KV, S, HD] at start .. start+T-1
    (fp8 with scale [B, KV, S])."""
    B, T, C = x.shape
    KV, HD = cache.shape[1], cache.shape[3]
    K = state.shape[-1] + 1
    assert C == KV * HD and x.stride(-1) == 1 and cache.stride(-1) == 1
    if full:
        stride_wc, stride_wl = conv_w.stride(1), conv_w.stride(0)
        assert dyn is not None and dyn.stride(-1) == 1
        conv_div = math.sqrt(2 * K + 1)
    else:
        stride_wc, stride_wl = conv_w.stride(0), conv_w.stride(1)
        dyn = x  # unused
        conv_div = math.sqrt(K + 1)
    dyn_s = (dyn.stride(0), dyn.stride(1), dyn.stride(2)) if full else (0, 0, 0)
    fp8 = scale is not None
    if fp8:
        assert cache.dtype == torch.float8_e4m3fn and scale.stride(-1) == 1
        cache = cache.view(torch.int8)
    _seq_kv_post_kernel[(B, triton.cdiv(T, BLOCK_T), KV)](
        x, conv_w, dyn, state, cache, scale if fp8 else state, T, start, clip, eps, conv_div,
        x.stride(0), x.stride(1), stride_wc, stride_wl, *dyn_s,
        state.stride(0), state.stride(1), cache.stride(0), cache.stride(1), cache.stride(2),
        scale.stride(0) if fp8 else 0, scale.stride(1) if fp8 else 0,
        HD=HD, KERNEL=K, DYNAMIC=full, IS_K=is_k, BLOCK_T=BLOCK_T, FP8=fp8, num_warps=4)


def seq_kv_post_ref(x, conv_w, state, cache, start, *, is_k, full, dyn_input=None, dyn_proj=None,
                    clip=22.627416997969522, eps=1e-6):
    B, T, C = x.shape
    KV, HD = cache.shape[1], cache.shape[3]
    if full:
        y = dynamic_short_conv(x, dyn_input, conv_w, dyn_proj, KV, state)
    else:
        y = short_conv(x, conv_w, state)
    y = y.view(B, T, KV, HD)
    y = l2_clip(y, clip) if is_k else rms_norm(y, None, eps)
    cache[:, :, start:start + T] = y.transpose(1, 2)


@triton.jit
def _seq_conv_residual_kernel(X, W, State, Res, Out, T, C, conv_div,
                              stride_xb, stride_xt, stride_wc, stride_wl, stride_sb, stride_sc,
                              stride_rb, stride_rt, stride_ob, stride_ot,
                              KERNEL: tl.constexpr, HAS_RES: tl.constexpr, BLOCK_T: tl.constexpr,
                              BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok = t < T
    c_ok = c < C
    ok = t_ok[:, None] & c_ok[None, :]
    xb = X + b * stride_xb
    x = tl.load(xb + t[:, None] * stride_xt + c[None, :], mask=ok, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for lag in tl.static_range(KERNEL):
        src = t - lag
        if lag == 0:
            xs = x
        else:
            from_chunk = tl.load(xb + src[:, None] * stride_xt + c[None, :],
                                 mask=ok & (src >= 0)[:, None], other=0.0).to(tl.float32)
            from_state = tl.load(State + b * stride_sb + c[None, :] * stride_sc + (KERNEL - 1 + src)[:, None],
                                 mask=ok & (src < 0)[:, None], other=0.0)
            xs = from_chunk + from_state
        tap = tl.load(W + c * stride_wc + (KERNEL - 1 - lag) * stride_wl, mask=c_ok, other=0.0).to(tl.float32)
        acc += xs * tap[None, :]
    y = ((acc + x) / conv_div).to(tl.bfloat16).to(tl.float32)  # short_conv returns bf16
    if HAS_RES:
        y += tl.load(Res + b * stride_rb + t[:, None] * stride_rt + c[None, :], mask=ok, other=0.0).to(tl.float32)
    tl.store(Out + b * stride_ob + t[:, None] * stride_ot + c[None, :], y.to(Out.dtype.element_ty), mask=ok)


def seq_conv_residual(x: Tensor, conv_w: Tensor, state: Tensor, residual: Tensor | None,
                      out_dtype=torch.float32) -> Tensor:
    """out = residual + bf16(short_conv(x)) in out_dtype; x [B, T, C], state [B, C, K-1] fp32 read only."""
    B, T, C = x.shape
    K = state.shape[-1] + 1
    assert x.stride(-1) == 1 and (residual is None or residual.stride(-1) == 1)
    out = torch.empty(B, T, C, device=x.device, dtype=out_dtype)
    res = residual if residual is not None else out
    bc = 256
    _seq_conv_residual_kernel[(B, triton.cdiv(T, BLOCK_T), triton.cdiv(C, bc))](
        x, conv_w, state, res, out, T, C, math.sqrt(K + 1),
        x.stride(0), x.stride(1), conv_w.stride(0), conv_w.stride(1), state.stride(0), state.stride(1),
        res.stride(0), res.stride(1), out.stride(0), out.stride(1),
        KERNEL=K, HAS_RES=residual is not None, BLOCK_T=BLOCK_T, BLOCK_C=bc, num_warps=4)
    return out


def seq_conv_residual_ref(x, conv_w, state, residual, out_dtype=torch.float32):
    y = short_conv(x, conv_w, state)
    if residual is None:
        return y.float().to(out_dtype)
    return (residual.float() + y.float()).to(out_dtype)


def update_conv_state(state: Tensor, x: Tensor, n_valid: Tensor | None = None) -> None:
    """state <- last K-1 inputs of [state, x]. n_valid (0-dim GPU tensor): only x[:, :n] is real; no host sync."""
    k1 = state.shape[-1]
    T = x.shape[1]
    if n_valid is not None:
        assert T >= k1
        idx = n_valid - k1 + torch.arange(k1, device=x.device)
        state.copy_(x.index_select(1, idx).transpose(1, 2))
        return
    if T >= k1:
        state.copy_(x[:, T - k1:].transpose(1, 2))
    else:
        state.copy_(torch.cat([state, x.float().transpose(1, 2)], dim=-1)[..., -k1:])


# Above PREFILL_ROWS rows the gate GEMMs run on cuBLAS, bf16 in, fp32 out. The products are exact (gate
# weights and g are bf16 in the model); only the fp32 summation order changes.
PREFILL_ROWS = 64


@triton.jit
def _gate_blend_norm_kernel(F_, Mg, H, Msg, NormW, Out, D, eps,
                            stride_fs, stride_fn, stride_hn, stride_hs, stride_mn, stride_ms, stride_ws,
                            stride_on, stride_os, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    ok = d < D
    f = libdevice.tanh(tl.load(F_ + s * stride_fs + n * stride_fn + d, mask=ok, other=0.0))
    mg = libdevice.tanh(tl.load(Mg + s * stride_fs + n * stride_fn + d, mask=ok, other=0.0))
    h = tl.load(H + n * stride_hn + s * stride_hs + d, mask=ok, other=0.0)
    msg = tl.load(Msg + n * stride_mn + s * stride_ms + d, mask=ok, other=0.0)
    out = (1 - f) * h + mg * msg
    rstd = tl.rsqrt(tl.sum(out * out, axis=0) / D + eps)
    w = tl.load(NormW + s * stride_ws + d, mask=ok, other=0.0).to(tl.float32)
    tl.store(Out + n * stride_on + s * stride_os + d, (out * rstd * w).to(Out.dtype.element_ty), mask=ok)


def stack_gate_weights(w_forget: Tensor, w_message: Tensor) -> Tensor:
    """[..., D, R] fp32 forget and message weights -> [..., 2D, R] bf16 [forget; message] (exact)."""
    return torch.cat([w_forget, w_message], dim=-2).to(torch.bfloat16).contiguous()


def message_gate_prefill(query: Tensor, blocks: Tensor, partial: Tensor, msg: Tensor, down_msg: Tensor,
                         w_down: Tensor, w_forget: Tensor, w_message: Tensor, norm_weight: Tensor,
                         eps: float = 1e-6, w_gates: Tensor | None = None) -> Tensor:
    """Same arguments and result as fused_ops.message_gate_fused, for many rows; w_gates from stack_gate_weights."""
    from nano_inkling.kernels import fused_ops as fo
    M, D = partial.shape
    S, R = w_down.shape[0], w_down.shape[1]
    Q = query.shape[0]
    nb = blocks.shape[1]
    assert Q in (1, S) and nb + 1 <= fo.MAX_ROWS
    dev = partial.device
    if nb == 0:
        blocks = partial.unsqueeze(1)
    h = torch.empty(M, S, D, device=dev, dtype=torch.float32)
    hn = torch.empty(M, S, D, device=dev, dtype=w_down.dtype)
    qs = query.stride(0) if Q > 1 else 0
    fo._attn_rows_kernel[(M, S)](
        query, blocks, partial, h, hn, D, eps, qs, blocks.stride(0), blocks.stride(1), partial.stride(0),
        h.stride(0), h.stride(1), hn.stride(0), hn.stride(1),
        NB=nb, NBP=fo._nbp(nb), BLOCK=fo._row_block(D), num_warps=fo.ROW_WARPS)
    if M > PREFILL_ROWS:
        # G1: bf16 in, fp32 out, + message half, rounded to bf16
        g = torch.bmm(hn.transpose(0, 1), w_down[:, :, :D].transpose(1, 2), out_dtype=torch.float32)
        g = (g + down_msg.transpose(0, 1)).to(torch.bfloat16)
        if w_gates is None:
            w_gates = stack_gate_weights(w_forget, w_message)
        # G2: both gates in one GEMM -> [f | m]
        fm = torch.bmm(g, w_gates.transpose(1, 2), out_dtype=torch.float32)
        f, mg = fm[:, :, :D], fm[:, :, D:]
    else:
        g = torch.empty(M, S, R, device=dev, dtype=torch.float32)
        fo._rank_gemm(hn, w_down, 0, g, down_msg, round_out=True)
        gt = g.transpose(0, 1)
        f = torch.bmm(gt, w_forget.transpose(1, 2))
        mg = torch.bmm(gt, w_message.transpose(1, 2))
    assert f.stride() == mg.stride()
    out = torch.empty(M, S, D, device=dev, dtype=torch.bfloat16)
    _gate_blend_norm_kernel[(M, S)](
        f, mg, h, msg, norm_weight, out, D, eps, f.stride(0), f.stride(1), h.stride(0), h.stride(1),
        msg.stride(0), msg.stride(1), norm_weight.stride(0), out.stride(0), out.stride(1),
        BLOCK=triton.next_power_of_2(D), num_warps=8)
    return out
