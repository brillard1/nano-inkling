"""Fused MoE: GPU router, then NVFP4 / MXFP8 expert kernels for decode and prefill.

Weights are decoded exactly in registers; slot rows are summed in fixed order, so results are reproducible.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.runtime.errors import OutOfResources

from nano_inkling.kernels import moe_w4
from nano_inkling.weights import (BIT_POS, TILE_K, TILE_ROWS, MXFP8Weight, NVFP4Weight, _checkpoint_file, _read_expert,
                                  dequant_mxfp8, dequant_nvfp4)

TOP_K = 8
ROUTE_SCALE = 8.0
GATE_SOFTCAP = 4.0
UP_SOFTCAP = 25.0
MAX_TOKENS = 64


def load_packed_layer(path: str | Path, layer: int, device="cpu", deinterleave: bool = True,
                      tiled: bool = True) -> dict:
    """NVFP4 experts come tiled unless `tiled=False`; the router tensors are fp32."""
    from safetensors import safe_open

    with safe_open(_checkpoint_file(path), framework="pt") as f:
        p = f"model.llm.layers.{layer}.mlp.gate."
        return {
            "gate_up": _read_expert(f, layer, "w13", deinterleave, device, tiled),
            "down": _read_expert(f, layer, "w2", deinterleave, device, tiled),
            "router_w": f.get_tensor(p + "weight").to(device=device, dtype=torch.float32),
            "router_bias": f.get_tensor(p + "bias").to(device=device, dtype=torch.float32),
        }


def reference_route(x: torch.Tensor, router_w: torch.Tensor, router_bias: torch.Tensor, top_k: int = TOP_K,
                    route_scale: float = ROUTE_SCALE) -> tuple[torch.Tensor, torch.Tensor]:
    """(topk_idx int64 (M, k), topk_w fp32 (M, k)) exactly as model.moe computes them."""
    scores = torch.sigmoid(F.linear(x.float(), router_w))
    idx = torch.topk(scores + router_bias, top_k, dim=-1, sorted=False).indices
    w = scores.gather(1, idx)
    return idx, w / (w.sum(dim=-1, keepdim=True) + 1e-20) * route_scale


def _dequant_expert(w: NVFP4Weight | MXFP8Weight, e: int, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(w, NVFP4Weight):
        return dequant_nvfp4(*w.rowmajor(slice(e, e + 1)), w.global_scale[e : e + 1], dtype)[0]
    return dequant_mxfp8(w.data[e], w.block_scale[e], dtype)


def reference_moe(x: torch.Tensor, router_w: torch.Tensor, router_bias: torch.Tensor,
                  gate_up: NVFP4Weight | MXFP8Weight, down: NVFP4Weight | MXFP8Weight,
                  topk_idx: torch.Tensor | None = None, topk_w: torch.Tensor | None = None,
                  exact: bool = False) -> torch.Tensor:
    """Plain-PyTorch MoE, rounding as model.moe; `exact=True` uses float64 with no bf16 rounding."""
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    if topk_idx is None:
        topk_idx, topk_w = reference_route(x, router_w, router_bias)
    dt = torch.float64 if exact else x.dtype
    act = torch.float64 if exact else torch.float32
    x = x.to(dt)
    out = torch.zeros_like(x, dtype=act)
    for e in topk_idx.unique().tolist():
        tok, slot = torch.where(topk_idx == e)
        gate, up = F.linear(x[tok], _dequant_expert(gate_up, e, dt)).chunk(2, dim=-1)
        g, u = gate.to(act), up.to(act)
        h = (torch.tanh(g / GATE_SOFTCAP) * GATE_SOFTCAP * torch.sigmoid(g)
             * torch.tanh(u / UP_SOFTCAP) * UP_SOFTCAP).to(dt)
        y = F.linear(h, _dequant_expert(down, e, dt)) * topk_w[tok, slot, None].to(act)
        out.index_add_(0, tok, y.to(act))
    return out.to(dt).view(shape)


@triton.jit
def _e2m1_to_f16(code):
    """e2m1 code (uint8) -> fp16 = value * 2^-14, by bit shifts only (exact, subnormals too)."""
    c = code.to(tl.uint16)
    return (((c & 0x7) << 9) | ((c & 0x8) << 12)).to(tl.float16, bitcast=True)


@triton.jit
def _e4m3_to_f16(byte):
    """8-bit e4m3 (in a uint8) -> fp16 equal to value * 2^-8 (bias 15 vs 7); subnormals stay exact."""
    b = byte.to(tl.uint16)
    return (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True)


@triton.jit
def _word_codes_f16(raw):
    """int32 words in weights.BIT_POS order -> fp16 o0..o7 (code i = input 8w + i), value * 2^-14."""
    o0 = ((((raw >> 14) & 1) << 15) | (((raw >> 3) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o1 = ((((raw >> 13) & 1) << 15) | ((raw & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o2 = ((((raw >> 12) & 1) << 15) | (((raw >> 6) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o3 = (((raw >> 15) & 1) << 15 | (((raw >> 9) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o4 = ((((raw >> 30) & 1) << 15) | (((raw >> 19) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o5 = ((((raw >> 29) & 1) << 15) | (((raw >> 16) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o6 = ((((raw >> 28) & 1) << 15) | (((raw >> 22) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    o7 = ((((raw >> 31) & 1) << 15) | (((raw >> 25) & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    return o0, o1, o2, o3, o4, o5, o6, o7


@triton.jit
def _load_tile(W, S, rows, k0, K: tl.constexpr, BLOCK_K: tl.constexpr, NVFP4: tl.constexpr, WORDS: tl.constexpr):
    """Raw codes and scales of W[rows, k0 : k0 + BLOCK_K]; zeros once k0 >= K. WORDS=2: a scale per word."""
    inside = k0 < K
    if NVFP4:  # tiled: blocks of 16 rows x 128 k
        # piece = one row's 128 k of a block (16 words, 8 scales); piece (row, step) = pc + 16 * step
        NSTEP: tl.constexpr = K // 128
        pc = (rows // 16) * (NSTEP * 16) + rows % 16
        if WORDS == 2:
            g = (k0 // 8 + tl.arange(0, BLOCK_K // 8)) // 2
        else:
            g = k0 // 16 + tl.arange(0, BLOCK_K // 16)
        scales = tl.load(S + pc[:, None] * 8 + ((g // 8) * 128 + g % 8)[None, :], mask=inside, other=0)
        kw = k0 // 8 + tl.arange(0, BLOCK_K // 8)
        off = pc[:, None] * 16 + ((kw // 16) * 256 + kw % 16)[None, :]
        off = tl.max_contiguous(tl.multiple_of(off, [1, min(BLOCK_K // 8, 16)]), [1, min(BLOCK_K // 8, 16)])
        raw = tl.load(W.to(tl.pointer_type(tl.int32)) + off, mask=inside, other=0)
    else:  # MXFP8: one byte per weight, one e8m0 scale per 32
        k = k0 + tl.arange(0, BLOCK_K)
        g = k0 // 32 + tl.arange(0, BLOCK_K // 32)
        raw = tl.load(W + rows[:, None] * K + k[None, :], mask=inside, other=0)
        scales = tl.load(S + rows[:, None] * (K // 32) + g[None, :], mask=inside, other=0)
    return raw, scales


@triton.jit
def _decode_tile(raw, scales, BLOCK_K: tl.constexpr, NVFP4: tl.constexpr):
    """Decode to fp16 (rows, BLOCK_K), exactly: NVFP4 e2m1 * scale * 2^-14; MXFP8 e4m3 * 2^(scale - 127)."""
    BN: tl.constexpr = raw.shape[0]
    if NVFP4:
        o0, o1, o2, o3, o4, o5, o6, o7 = _word_codes_f16(raw)
        bscale = _e4m3_to_f16(scales) * 256.0  # exact, <= 448
        bs = tl.reshape(tl.join(bscale, bscale), (BN, BLOCK_K // 8))
        # back to k order: input 8w + j = o_j of word w
        w = tl.join(tl.join(tl.join(o0 * bs, o4 * bs), tl.join(o2 * bs, o6 * bs)),
                    tl.join(tl.join(o1 * bs, o5 * bs), tl.join(o3 * bs, o7 * bs)))
        w = tl.reshape(w, (BN, BLOCK_K))
    else:
        v = _e4m3_to_f16(raw)  # value * 2^-8
        # 2^(b - 127), times 2^8 to undo the offset above
        bscale = tl.exp2(scales.to(tl.float32) - 119.0).to(tl.float16)
        w = tl.reshape(tl.reshape(v, (BN, BLOCK_K // 32, 32)) * bscale[:, :, None], (BN, BLOCK_K))
    return w


# e2m1 -> fp16 in PTX, 2 weights per instruction. $8: word (BIT_POS order), $9: fp16 scale, $0..$7: k order.
_NVFP4_DECODE8 = tl.constexpr("""
{
.reg .b32 r, t, sc;
mov.b32 sc, {$9, $9};
and.b32 r, $8, 0x8E008E00; mul.rn.f16x2 r, r, sc; mov.b32 {$3, $7}, r;
shl.b32 r, $8, 3; and.b32 r, r, 0x8E008E00; mul.rn.f16x2 r, r, sc; mov.b32 {$2, $6}, r;
shl.b32 r, $8, 9; and.b32 r, r, 0x0E000E00; shl.b32 t, $8, 2; and.b32 t, t, 0x80008000; or.b32 r, r, t;
mul.rn.f16x2 r, r, sc; mov.b32 {$1, $5}, r;
shl.b32 r, $8, 6; and.b32 r, r, 0x0E000E00; shl.b32 t, $8, 1; and.b32 t, t, 0x80008000; or.b32 r, r, t;
mul.rn.f16x2 r, r, sc; mov.b32 {$0, $4}, r;
}
""")


@triton.jit
def _decode_tile_packed16(raw, scales, BLOCK_K: tl.constexpr, NVFP4: tl.constexpr):
    """Same values as `_decode_tile`; NVFP4 uses the PTX decoder."""
    BN: tl.constexpr = raw.shape[0]
    if NVFP4:
        bscale = _e4m3_to_f16(scales) * 256.0
        bscale = tl.reshape(tl.join(bscale, bscale), (BN, BLOCK_K // 8))
        o0, o1, o2, o3, o4, o5, o6, o7 = tl.inline_asm_elementwise(
            _NVFP4_DECODE8, "=h,=h,=h,=h,=h,=h,=h,=h,r,h", [raw, bscale], dtype=(tl.float16,) * 8, is_pure=True,
            pack=1)
        # back to k order: w[:, 8 * word + j] = o_j[:, word]
        w = tl.join(tl.join(tl.join(o0, o4), tl.join(o2, o6)), tl.join(tl.join(o1, o5), tl.join(o3, o7)))
        return tl.reshape(w, (BN, BLOCK_K))
    else:
        return _decode_tile(raw, scales, BLOCK_K, False)


@triton.jit
def _decode_tile_packed(raw, scales, BLOCK_K: tl.constexpr, NVFP4: tl.constexpr):
    return _decode_tile_packed16(raw, scales, BLOCK_K, NVFP4).to(tl.float32)


@triton.jit
def _dot_tile(A, rows, valid, k0, K: tl.constexpr, raw, scales, acc, BLOCK_K: tl.constexpr, NVFP4: tl.constexpr,
              PACKED: tl.constexpr):
    """acc (R, BN) += A[rows, k0 : k0 + BLOCK_K] @ W_tile^T in fp16. PACKED=2 needs `_load_tile` WORDS=2."""
    if PACKED == 2:
        W8: tl.constexpr = BLOCK_K // 8
        bscale = _e4m3_to_f16(scales) * 256.0
        o0, o1, o2, o3, o4, o5, o6, o7 = tl.inline_asm_elementwise(
            _NVFP4_DECODE8, "=h,=h,=h,=h,=h,=h,=h,=h,r,h", [raw, bscale], dtype=(tl.float16,) * 8, is_pure=True,
            pack=1)
        a = A + rows[:, None] * K + k0 + 8 * tl.arange(0, W8)[None, :]
        msk = valid[:, None]
        acc = tl.dot(tl.load(a + 0, mask=msk, other=0.0).to(tl.float16), tl.trans(o0), acc)
        acc = tl.dot(tl.load(a + 1, mask=msk, other=0.0).to(tl.float16), tl.trans(o1), acc)
        acc = tl.dot(tl.load(a + 2, mask=msk, other=0.0).to(tl.float16), tl.trans(o2), acc)
        acc = tl.dot(tl.load(a + 3, mask=msk, other=0.0).to(tl.float16), tl.trans(o3), acc)
        acc = tl.dot(tl.load(a + 4, mask=msk, other=0.0).to(tl.float16), tl.trans(o4), acc)
        acc = tl.dot(tl.load(a + 5, mask=msk, other=0.0).to(tl.float16), tl.trans(o5), acc)
        acc = tl.dot(tl.load(a + 6, mask=msk, other=0.0).to(tl.float16), tl.trans(o6), acc)
        acc = tl.dot(tl.load(a + 7, mask=msk, other=0.0).to(tl.float16), tl.trans(o7), acc)
    elif PACKED == 1:
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(A + rows[:, None] * K + k[None, :], mask=valid[:, None], other=0.0).to(tl.float16)
        acc = tl.dot(x, tl.trans(_decode_tile_packed16(raw, scales, BLOCK_K, NVFP4)), acc)
    else:
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(A + rows[:, None] * K + k[None, :], mask=valid[:, None], other=0.0).to(tl.float16)
        acc = tl.dot(x, tl.trans(_decode_tile(raw, scales, BLOCK_K, NVFP4)), acc)
    return acc


@triton.jit
def _output_scale(GSCALE, e, NVFP4: tl.constexpr):
    """Multiplier for the fp32 dot product: NVFP4 global scale * 2^14, or 1 for MXFP8."""
    if NVFP4:
        return tl.load(GSCALE + e) * 16384.0
    else:
        return 1.0


@triton.jit
def _tokens_of(IDX, e, M, TOP_K: tl.constexpr, BLOCK_M: tl.constexpr):
    """Tokens that chose expert e: (m, routed, slot, rank, count). Scans the routing table, no host sync."""
    m = tl.arange(0, BLOCK_M)
    j = tl.arange(0, TOP_K)
    idx = tl.load(IDX + m[:, None] * TOP_K + j[None, :], mask=m[:, None] < M, other=-1)
    hit = idx == e
    routed = tl.max(hit.to(tl.int32), axis=1)  # a token picks an expert at most once
    slot = tl.sum(hit.to(tl.int32) * j[None, :], axis=1)
    rank = tl.cumsum(routed, axis=0) - 1
    return m, routed > 0, slot, rank, tl.sum(routed, axis=0)


@triton.jit
def _row_block(m, routed, slot, rank, b, ROWS: tl.constexpr):
    """Block b (ranks b*ROWS ..) of an expert's token list: per row its token, slot, and whether it is real."""
    r = b * ROWS + tl.arange(0, ROWS)
    sel = routed[None, :] & (rank[None, :] == r[:, None])
    token = tl.sum(tl.where(sel, m[None, :], 0), axis=1)
    tslot = tl.sum(tl.where(sel, slot[None, :], 0), axis=1)
    return token, tslot, tl.max(sel.to(tl.int32), axis=1) > 0


@triton.jit
def _expert_weights(W, S, GSCALE, e, ROWS: tl.constexpr, K: tl.constexpr, NVFP4: tl.constexpr):
    if NVFP4:
        W = W + e.to(tl.int64) * (ROWS * (K // 2))
        S = S + e.to(tl.int64) * (ROWS * (K // 16))
    else:
        W = W + e.to(tl.int64) * (ROWS * K)
        S = S + e.to(tl.int64) * (ROWS * (K // 32))
    return W, S, _output_scale(GSCALE, e, NVFP4)


@triton.jit
def _softcapped_swiglu(g, u, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    """cap_4(g) * sigmoid(g) * cap_25(u), with cap_c(z) = c tanh(z / c); fp32 in and out."""
    return (libdevice.tanh(g / GATE_CAP) * GATE_CAP) * tl.sigmoid(g) * (libdevice.tanh(u / UP_CAP) * UP_CAP)


@triton.jit
def _round_bf16(v):
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _router_logits_kernel(X, W, LOGITS, M, K: tl.constexpr, E: tl.constexpr,
                          BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """fp32 on CUDA cores: tensor cores would round the inputs to tf32."""
    e = tl.program_id(0)
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(W + e * K + k, mask=k < K, other=0.0).to(tl.float32)
        x = tl.load(X + m[:, None] * K + k[None, :], mask=(m[:, None] < M) & (k[None, :] < K), other=0.0)
        acc += x.to(tl.float32) * w[None, :]
    tl.store(LOGITS + m * E + e, tl.sum(acc, axis=1), mask=m < M)


@triton.jit
def _topk_kernel(LOGITS, BIAS, IDX_OUT, W_OUT, route_scale, E: tl.constexpr, TOP_K: tl.constexpr):
    _topk(LOGITS, BIAS, IDX_OUT, W_OUT, route_scale, tl.program_id(0), E, TOP_K)


@triton.jit
def _topk(LOGITS, BIAS, IDX_OUT, W_OUT, route_scale, t, E: tl.constexpr, TOP_K: tl.constexpr):
    e = tl.arange(0, E)
    scores = tl.sigmoid(tl.load(LOGITS + t * E + e, cache_modifier=".cg"))  # .cg: written by other programs
    choice = scores + tl.load(BIAS + e)
    j = tl.arange(0, TOP_K)
    idx = tl.zeros((TOP_K,), tl.int32)
    w = tl.zeros((TOP_K,), tl.float32)
    for i in tl.static_range(TOP_K):
        best = tl.argmax(choice, axis=0)  # ties -> lowest index, like torch.topk
        idx = tl.where(j == i, best, idx)
        w = tl.where(j == i, tl.sum(tl.where(e == best, scores, 0.0), axis=0), w)
        choice = tl.where(e == best, float("-inf"), choice)
    w = w / (tl.sum(w, axis=0) + 1e-20) * route_scale
    tl.store(IDX_OUT + t * TOP_K + j, idx)
    tl.store(W_OUT + t * TOP_K + j, w)


@triton.jit
def _gate_up_gemv_kernel(X, IDX, W, S, GSCALE, H_OUT,
                         K: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr, NVFP4: tl.constexpr,
                         GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
                         BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """h[m, j] = SwiGLU(x[m] W13[e]^T); one program per (token, slot) pair and output tile."""
    p, pid_n = tl.program_id(0), tl.program_id(1)
    m = p // TOP_K
    e = tl.load(IDX + p)
    W, S, out_scale = _expert_weights(W, S, GSCALE, e, 2 * I, K, NVFP4)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # gate rows n, up rows I + n
    acc_g = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc_u = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    # manual prefetch: Triton pipelines only loads that feed tl.dot
    g_raw, g_scl = _load_tile(W, S, n, 0, K, BLOCK_K, NVFP4, True)
    u_raw, u_scl = _load_tile(W, S, n + I, 0, K, BLOCK_K, NVFP4, True)
    for k0 in range(0, K, BLOCK_K):
        g_cur, g_cur_scl, u_cur, u_cur_scl = g_raw, g_scl, u_raw, u_scl
        g_raw, g_scl = _load_tile(W, S, n, k0 + BLOCK_K, K, BLOCK_K, NVFP4, True)
        u_raw, u_scl = _load_tile(W, S, n + I, k0 + BLOCK_K, K, BLOCK_K, NVFP4, True)
        x = tl.load(X + m * K + k0 + tl.arange(0, BLOCK_K)).to(tl.float32)
        acc_g += _decode_tile_packed(g_cur, g_cur_scl, BLOCK_K, NVFP4) * x[None, :]
        acc_u += _decode_tile_packed(u_cur, u_cur_scl, BLOCK_K, NVFP4) * x[None, :]
    g = _round_bf16(tl.sum(acc_g, axis=1) * out_scale)
    u = _round_bf16(tl.sum(acc_u, axis=1) * out_scale)
    tl.store(H_OUT + p * I + n, _softcapped_swiglu(g, u, GATE_CAP, UP_CAP).to(tl.bfloat16))


@triton.jit
def _gate_up_grouped_kernel(X, IDX, W, S, GSCALE, H_OUT, M,
                            K: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr, NVFP4: tl.constexpr,
                            GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, BLOCK_M: tl.constexpr,
                            ROWS: tl.constexpr, PACKED: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """One program per (expert, output tile); experts nobody chose exit at once."""
    e, pid_n = tl.program_id(0), tl.program_id(1)
    m, routed, slot, rank, count = _tokens_of(IDX, e, M, TOP_K, BLOCK_M)
    if count == 0:
        return
    W, S, out_scale = _expert_weights(W, S, GSCALE, e, 2 * I, K, NVFP4)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    for b in range(0, tl.cdiv(count, ROWS)):
        token, tslot, valid = _row_block(m, routed, slot, rank, b, ROWS)
        acc_g = tl.zeros((ROWS, BLOCK_N), tl.float32)
        acc_u = tl.zeros((ROWS, BLOCK_N), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            g_raw, g_scl = _load_tile(W, S, n, k0, K, BLOCK_K, NVFP4, PACKED)
            u_raw, u_scl = _load_tile(W, S, n + I, k0, K, BLOCK_K, NVFP4, PACKED)
            acc_g = _dot_tile(X, token, valid, k0, K, g_raw, g_scl, acc_g, BLOCK_K, NVFP4, PACKED)
            acc_u = _dot_tile(X, token, valid, k0, K, u_raw, u_scl, acc_u, BLOCK_K, NVFP4, PACKED)
        h = _softcapped_swiglu(_round_bf16(acc_g * out_scale), _round_bf16(acc_u * out_scale), GATE_CAP, UP_CAP)
        out = H_OUT + (token[:, None] * TOP_K + tslot[:, None]) * I + n[None, :]
        tl.store(out, h.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _down_gemv_kernel(H, IDX, TOPK_W, W, S, GSCALE, Y, COUNTERS, OUT,
                      K: tl.constexpr, N: tl.constexpr, TOP_K: tl.constexpr, NVFP4: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Y[m, j] = w * bf16(h W2[e]^T); the last of the TOP_K programs (acq_rel ticket) sums the slots in order."""
    p, pid_n = tl.program_id(0), tl.program_id(1)
    m = p // TOP_K
    e = tl.load(IDX + p)
    W, S, out_scale = _expert_weights(W, S, GSCALE, e, N, K, NVFP4)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    raw, scl = _load_tile(W, S, n, 0, K, BLOCK_K, NVFP4, True)
    for k0 in range(0, K, BLOCK_K):
        cur, cur_scl = raw, scl
        raw, scl = _load_tile(W, S, n, k0 + BLOCK_K, K, BLOCK_K, NVFP4, True)
        h = tl.load(H + p * K + k0 + tl.arange(0, BLOCK_K)).to(tl.float32)
        acc += _decode_tile_packed(cur, cur_scl, BLOCK_K, NVFP4) * h[None, :]
    # bf16 like F.linear, then the routing weight in fp32
    tl.store(Y + p * N + n, _round_bf16(tl.sum(acc, axis=1) * out_scale) * tl.load(TOPK_W + p))

    counter = COUNTERS + m * (N // BLOCK_N) + pid_n
    if tl.atomic_add(counter, 1, sem="acq_rel") == TOP_K - 1:
        tl.store(counter, 0)
        j = tl.arange(0, TOP_K)
        y = tl.load(Y + (m * TOP_K + j[:, None]) * N + n[None, :], cache_modifier=".cg")  # .cg: bypass L1
        tl.store(OUT + m * N + n, tl.sum(y, axis=0).to(OUT.dtype.element_ty))


@triton.jit
def _down_grouped_kernel(H, IDX, TOPK_W, W, S, GSCALE, Y, M,
                         K: tl.constexpr, N: tl.constexpr, TOP_K: tl.constexpr, NVFP4: tl.constexpr,
                         BLOCK_M: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr,
                         BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    e, pid_n = tl.program_id(0), tl.program_id(1)
    m, routed, slot, rank, count = _tokens_of(IDX, e, M, TOP_K, BLOCK_M)
    if count == 0:
        return
    W, S, out_scale = _expert_weights(W, S, GSCALE, e, N, K, NVFP4)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    for b in range(0, tl.cdiv(count, ROWS)):
        token, tslot, valid = _row_block(m, routed, slot, rank, b, ROWS)
        row = token * TOP_K + tslot
        acc = tl.zeros((ROWS, BLOCK_N), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            raw, scl = _load_tile(W, S, n, k0, K, BLOCK_K, NVFP4, PACKED)
            acc = _dot_tile(H, row, valid, k0, K, raw, scl, acc, BLOCK_K, NVFP4, PACKED)
        y = _round_bf16(acc * out_scale) * tl.load(TOPK_W + row, mask=valid, other=0.0)[:, None]
        tl.store(Y + row[:, None] * N + n[None, :], y, mask=valid[:, None])


@triton.jit
def _sorted_rows(ORDER, BLOCKS, NB, b, TOP_K: tl.constexpr, BLOCK_M: tl.constexpr):
    """Block b of `align_by_expert`: expert (-1: unused), pair ids, tokens, valid rows."""
    e = tl.load(BLOCKS + b)
    row0 = tl.load(BLOCKS + NB + b)
    n_rows = tl.load(BLOCKS + 2 * NB + b)
    valid = tl.arange(0, BLOCK_M) < n_rows
    pair = tl.load(ORDER + row0 + tl.arange(0, BLOCK_M), mask=valid, other=0)
    return e, pair, pair // TOP_K, valid


@triton.jit
def _gate_up_sorted_kernel(X, ORDER, BLOCKS, NB, W, S, GSCALE, H_OUT,
                           K: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr, NVFP4: tl.constexpr,
                           GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, BLOCK_M: tl.constexpr,
                           PACKED: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n, b = tl.program_id(0), tl.program_id(1)
    e, pair, token, valid = _sorted_rows(ORDER, BLOCKS, NB, b, TOP_K, BLOCK_M)
    if e < 0:
        return
    W, S, out_scale = _expert_weights(W, S, GSCALE, e, 2 * I, K, NVFP4)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        g_raw, g_scl = _load_tile(W, S, n, k0, K, BLOCK_K, NVFP4, PACKED)
        u_raw, u_scl = _load_tile(W, S, n + I, k0, K, BLOCK_K, NVFP4, PACKED)
        acc_g = _dot_tile(X, token, valid, k0, K, g_raw, g_scl, acc_g, BLOCK_K, NVFP4, PACKED)
        acc_u = _dot_tile(X, token, valid, k0, K, u_raw, u_scl, acc_u, BLOCK_K, NVFP4, PACKED)
    h = _softcapped_swiglu(_round_bf16(acc_g * out_scale), _round_bf16(acc_u * out_scale), GATE_CAP, UP_CAP)
    tl.store(H_OUT + pair[:, None] * I + n[None, :], h.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _down_sorted_kernel(H, ORDER, BLOCKS, NB, W, S, GSCALE, Y,
                        K: tl.constexpr, N: tl.constexpr, TOP_K: tl.constexpr, NVFP4: tl.constexpr,
                        BLOCK_M: tl.constexpr, PACKED: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Y[pair] = bf16(h W2[e]^T), unweighted; `_sum_slots_kernel` applies the routing weight."""
    pid_n, b = tl.program_id(0), tl.program_id(1)
    e, pair, token, valid = _sorted_rows(ORDER, BLOCKS, NB, b, TOP_K, BLOCK_M)
    if e < 0:
        return
    W, S, out_scale = _expert_weights(W, S, GSCALE, e, N, K, NVFP4)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        raw, scl = _load_tile(W, S, n, k0, K, BLOCK_K, NVFP4, PACKED)
        acc = _dot_tile(H, pair, valid, k0, K, raw, scl, acc, BLOCK_K, NVFP4, PACKED)
    tl.store(Y + pair[:, None] * N + n[None, :], (acc * out_scale).to(tl.bfloat16), mask=valid[:, None])


# Stable counting sort of the (token, slot) pairs by expert, as vLLM's moe_align_block_size.


@triton.jit
def _align_hist_kernel(IDX, HIST, P, E: tl.constexpr, TILE: tl.constexpr):
    t = tl.program_id(0)
    p = t * TILE + tl.arange(0, TILE)
    e = tl.load(IDX + p, mask=p < P, other=0)
    tl.store(HIST + t * E + tl.arange(0, E), tl.histogram(e, E, mask=p < P))


@triton.jit
def _align_blocks(total, starts, BLOCKS, NB, E: tl.constexpr, BM: tl.constexpr, BB: tl.constexpr):
    ex = tl.arange(0, E)
    per = (total + BM - 1) // BM
    ends = tl.cumsum(per, 0)
    first = ends - per
    for b0 in range(0, NB, BB):
        b = b0 + tl.arange(0, BB)
        e = tl.sum((ends[None, :] <= b[:, None]).to(tl.int32), axis=1)
        used = e < E
        pick = e[:, None] == ex[None, :]
        i = b - tl.sum(tl.where(pick, first[None, :], 0), axis=1)
        row0 = tl.sum(tl.where(pick, starts[None, :], 0), axis=1) + i * BM
        rows = tl.minimum(tl.maximum(tl.sum(tl.where(pick, total[None, :], 0), axis=1) - i * BM, 0), BM)
        ok = b < NB
        tl.store(BLOCKS + b, tl.where(used, e, -1), mask=ok)
        tl.store(BLOCKS + NB + b, tl.where(used, row0, 0), mask=ok)
        tl.store(BLOCKS + 2 * NB + b, tl.where(used, rows, 0), mask=ok)


@triton.jit
def _align_scan_kernel(HIST, n_tiles, BLOCKS1, NB1, BLOCKS2, NB2, E: tl.constexpr, TB: tl.constexpr,
                       BM1: tl.constexpr, BM2: tl.constexpr, BB: tl.constexpr):
    """HIST counts -> (in place) each tile's first position per expert; also the block tables."""
    ex = tl.arange(0, E)
    total = tl.zeros([E], tl.int32)
    for t0 in range(0, n_tiles, TB):
        t = t0 + tl.arange(0, TB)
        total += tl.sum(tl.load(HIST + t[:, None] * E + ex[None, :], mask=t[:, None] < n_tiles, other=0), axis=0)
    starts = tl.cumsum(total, 0) - total
    run = starts
    for t0 in range(0, n_tiles, TB):
        t = t0 + tl.arange(0, TB)
        ptr = HIST + t[:, None] * E + ex[None, :]
        h = tl.load(ptr, mask=t[:, None] < n_tiles, other=0)
        tl.store(ptr, run[None, :] + tl.cumsum(h, 0) - h, mask=t[:, None] < n_tiles)
        run += tl.sum(h, axis=0)
    _align_blocks(total, starts, BLOCKS1, NB1, E, BM1, BB)
    if BM2 > 0:
        _align_blocks(total, starts, BLOCKS2, NB2, E, BM2, BB)


@triton.jit
def _align_scatter_kernel(IDX, OFF, ORDER, P, E: tl.constexpr, TILE: tl.constexpr):
    t = tl.program_id(0)
    p = t * TILE + tl.arange(0, TILE)
    e = tl.load(IDX + p, mask=p < P, other=E)
    hit = (e[:, None] == tl.arange(0, E)[None, :]).to(tl.int32)
    before = tl.cumsum(hit, 0) - hit
    pos = tl.sum(hit * (before + tl.load(OFF + t * E + tl.arange(0, E))[None, :]), axis=1)
    tl.store(ORDER + pos, p, mask=p < P)


@triton.jit
def _frag_order_kernel(X, OUT, n_groups, BLOCK: tl.constexpr):
    """bf16 -> fp16 with every 8 inputs in B-fragment order (moe_w4.FRAG_ORDER = 3, 7, 2, 6, 1, 5, 0, 4)."""
    grp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, 8)
    src = tl.where(j % 2 == 0, 3, 7) - j // 2
    ok = (grp < n_groups)[:, None]
    v = tl.load(X + grp[:, None].to(tl.int64) * 8 + src[None, :], mask=ok)
    tl.store(OUT + grp[:, None].to(tl.int64) * 8 + j[None, :], v.to(tl.float16), mask=ok)


@triton.jit
def _wg_order_kernel(X, OUT, n_steps, BLOCK: tl.constexpr):
    """bf16 -> fp16 with every 128 inputs in moe_w4.WG_ORDER (moe_w4.cu `wg_pos`)."""
    stp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = tl.arange(0, 128)
    m, j = p // 16, p % 16
    w, half, upper, t, i = m // 2, m % 2, j // 8, (j % 8) // 2, j % 2
    src = 32 * t + 8 * w + 2 * (1 - half) + (1 - upper) + 4 * i
    ok = (stp < n_steps)[:, None]
    v = tl.load(X + stp[:, None].to(tl.int64) * 128 + src[None, :], mask=ok)
    tl.store(OUT + stp[:, None].to(tl.int64) * 128 + p[None, :], v.to(tl.float16), mask=ok)


def to_wg_order(x: torch.Tensor) -> torch.Tensor:
    """bf16 (M, K) -> fp16 (M, K) in moe_w4.WG_ORDER."""
    M, K = x.shape
    assert x.is_contiguous() and K % 128 == 0
    out = torch.empty(M, K, dtype=torch.float16, device=x.device)
    n = M * K // 128
    _wg_order_kernel[(triton.cdiv(n, 16),)](x, out, n, BLOCK=16, num_warps=4)
    return out


def to_frag_order(x: torch.Tensor) -> torch.Tensor:
    """bf16 -> fp16 in moe_w4.FRAG_ORDER: the marlin_sorted gate_up input."""
    assert x.is_contiguous() and x.shape[-1] % 8 == 0
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    n = x.numel() // 8
    _frag_order_kernel[(triton.cdiv(n, 512),)](x, out, n, BLOCK=512, num_warps=4)
    return out


class SlotRows(NamedTuple):
    """Unsummed MoE output: weighted fp32 rows (M, 8, H); sum() matches fused_ops `_load_act` bit for bit."""
    rows: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.rows.shape[0], self.rows.shape[2]))

    def sum(self) -> torch.Tensor:
        M, top_k, H = self.rows.shape
        out = torch.empty(M, H, dtype=torch.bfloat16, device=self.rows.device)
        _sum_slots_kernel[(M, H // 256)](self.rows, self.rows, out, N=H, TOP_K=top_k, BLOCK_N=256, WEIGHTED=False)
        return out


@triton.jit
def _sum_slots_kernel(Y, TOPK_W, OUT, N: tl.constexpr, TOP_K: tl.constexpr, BLOCK_N: tl.constexpr,
                      WEIGHTED: tl.constexpr):
    """Slot sum in fixed order. WEIGHTED: Y holds unweighted bf16 rows; weights applied in fp32."""
    m, pid_n = tl.program_id(0), tl.program_id(1)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j = tl.arange(0, TOP_K)
    y = tl.load(Y + (m * TOP_K + j[:, None]) * N + n[None, :]).to(tl.float32)
    if WEIGHTED:
        y = y * tl.load(TOPK_W + m * TOP_K + j)[:, None]
    tl.store(OUT + m * N + n, tl.sum(y, axis=0).to(OUT.dtype.element_ty))


GEMV_MAX_TOKENS = {"nvfp4": 8, "mxfp8": 6}
# ROWS: tokens per tl.dot; PACKED: see `_dot_tile`.
TILES = {
    ("gate_up", "gemv", "nvfp4"): dict(BLOCK_N=8, BLOCK_K=256, num_warps=4, num_stages=1),
    ("gate_up", "gemv", "mxfp8"): dict(BLOCK_N=4, BLOCK_K=256, num_warps=2, num_stages=1),
    ("down", "gemv", "nvfp4"): dict(BLOCK_N=16, BLOCK_K=128, num_warps=2, num_stages=1),
    ("down", "gemv", "mxfp8"): dict(BLOCK_N=16, BLOCK_K=128, num_warps=2, num_stages=1),
    ("gate_up", "grouped", "nvfp4"): dict(BLOCK_N=64, BLOCK_K=128, ROWS=16, PACKED=2, num_warps=4, num_stages=3),
    ("gate_up", "grouped", "mxfp8"): dict(BLOCK_N=128, BLOCK_K=128, ROWS=16, PACKED=0, num_warps=4, num_stages=3),
    ("down", "grouped", "nvfp4"): dict(BLOCK_N=128, BLOCK_K=128, ROWS=16, PACKED=0, num_warps=4, num_stages=3),
    ("down", "grouped", "mxfp8"): dict(BLOCK_N=128, BLOCK_K=128, ROWS=16, PACKED=0, num_warps=4, num_stages=3),
    ("gate_up", "sorted", "nvfp4"): dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, PACKED=1, num_warps=4, num_stages=3),
    ("gate_up", "sorted", "mxfp8"): dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, PACKED=0, num_warps=4, num_stages=3),
    ("down", "sorted", "nvfp4"): dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, PACKED=1, num_warps=4, num_stages=3),
    ("down", "sorted", "mxfp8"): dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, PACKED=0, num_warps=4, num_stages=3),
}
if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    TILES[("down", "sorted", "mxfp8")] = dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=128, PACKED=0, num_warps=8,
                                              num_stages=3)
if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9:
    TILES[("gate_up", "sorted", "mxfp8")] = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, PACKED=0, num_warps=8,
                                                 num_stages=3)
    TILES[("down", "sorted", "mxfp8")] = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=128, PACKED=0, num_warps=4,
                                              num_stages=3)


MARLIN_MIN_TOKENS = 3
ROUTER_ROW_MAX = 8


def default_path(M: int, fmt: str) -> str:
    if fmt == "nvfp4" and MARLIN_MIN_TOKENS <= M <= MAX_TOKENS:
        return "marlin"
    if fmt == "nvfp4" and M > MAX_TOKENS:
        return "marlin_sorted"
    if M <= GEMV_MAX_TOKENS[fmt]:
        return "gemv"
    return "grouped" if M <= MAX_TOKENS else "sorted"


def _align_by_expert_torch(topk_idx: torch.Tensor, n_experts: int, block_m: int):
    """Plain-torch reference for `align_by_expert` with one block size: returns (order, blocks, n_blocks)."""
    flat = topk_idx.reshape(-1)
    order = torch.argsort(flat, stable=True).to(torch.int32)
    counts = torch.zeros(n_experts, dtype=torch.int64, device=flat.device)  # bincount would sync
    counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int64))
    starts = torch.cumsum(counts, 0) - counts
    per_expert = (counts + block_m - 1) // block_m
    ends = torch.cumsum(per_expert, 0)
    n_blocks = triton.cdiv(flat.numel(), block_m) + n_experts
    b = torch.arange(n_blocks, device=flat.device)
    e = torch.searchsorted(ends, b, right=True)
    used = e < n_experts
    e = e.clamp(max=n_experts - 1)
    i = b - (ends[e] - per_expert[e])
    blocks = torch.stack([torch.where(used, e, -1), starts[e] + i * block_m,
                          torch.where(used, (counts[e] - i * block_m).clamp(0, block_m), 0)]).to(torch.int32)
    return order, blocks.contiguous(), n_blocks


ALIGN_TILE = 256


_STAGES_FIT: dict = {}


def _launch(kernel, grid, *args, **consts):
    """Launch; on OutOfResources retry with fewer stages (results bit-identical) and remember the fit."""
    if not _STAGES_FIT:
        try:
            kernel[grid](*args, **consts)
            return
        except OutOfResources:
            pass
    key = (kernel.fn.__name__, tuple(sorted((k, v) for k, v in consts.items() if isinstance(v, (int, bool)))),
           args[0].device.index)
    stages = _STAGES_FIT.get(key, consts.get("num_stages", 3))
    while True:
        try:
            kernel[grid](*args, **{**consts, "num_stages": stages})
            break
        except OutOfResources:
            if stages <= 1:
                raise
            stages -= 1
    _STAGES_FIT[key] = stages


@functools.lru_cache(maxsize=None)
def _align_tile(device_index: int, n_experts: int) -> int:
    """Largest tile whose (TILE, E) int32 one-hot fits in shared memory; the sort does not depend on it."""
    limit = torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin
    tile = ALIGN_TILE
    while tile > 32 and tile * n_experts * 4 > limit:
        tile //= 2
    return tile


def align_by_expert(topk_idx: torch.Tensor, n_experts: int, block_ms: tuple[int, ...]):
    """Stable sort of pairs by expert -> (order, {block_m: (blocks int32 (3, n_blocks), n_blocks)}); no sync."""
    assert 1 <= len(block_ms) <= 2
    flat = topk_idx.reshape(-1)
    assert flat.dtype == torch.int32 and flat.is_contiguous()
    P, dev = flat.numel(), flat.device
    tile = _align_tile(dev.index or 0, n_experts)
    n_tiles = triton.cdiv(P, tile)
    hist = torch.empty(n_tiles, n_experts, dtype=torch.int32, device=dev)
    order = torch.empty(P, dtype=torch.int32, device=dev)
    tables = {}
    for bm in block_ms:
        nb = triton.cdiv(P, bm) + n_experts
        tables[bm] = (torch.empty(3, nb, dtype=torch.int32, device=dev), nb)
    (b1, nb1), (b2, nb2) = tables[block_ms[0]], tables[block_ms[-1]]
    _align_hist_kernel[(n_tiles,)](flat, hist, P, E=n_experts, TILE=tile, num_warps=4)
    _align_scan_kernel[(1,)](hist, n_tiles, b1, nb1, b2, nb2, E=n_experts, TB=64 if n_tiles > 64 else 16,
                             BM1=block_ms[0], BM2=block_ms[1] if len(block_ms) == 2 else 0, BB=64,
                             num_warps=8 if n_tiles > 64 else 4)
    _align_scatter_kernel[(n_tiles,)](flat, hist, order, P, E=n_experts, TILE=tile, num_warps=8)
    return order, tables


# zeroed slot-sum counters per device; assumes one stream at a time per device
_COUNTERS: dict = {}


def route(x: torch.Tensor, router_w: torch.Tensor, router_bias: torch.Tensor, top_k: int = TOP_K,
          route_scale: float = ROUTE_SCALE) -> tuple[torch.Tensor, torch.Tensor]:
    """x (M, H) -> (topk_idx int32 (M, k), topk_w fp32 (M, k))."""
    M, H = x.shape
    E = router_w.shape[0]
    assert x.is_contiguous() and router_w.is_contiguous()
    if M > MAX_TOKENS:
        # bf16 x bf16 -> fp32: exact products, only the summation order differs from the reference
        logits = torch.mm(x.to(torch.bfloat16), _bf16_copy(router_w).t(), out_dtype=torch.float32)
        return _topk_tensors(logits, router_bias, top_k, route_scale)
    return _topk_tensors(router_logits(x, router_w), router_bias, top_k, route_scale)


def _router_block_k(block_m: int) -> int:
    return min(1024, max(256, 16384 // block_m))


def _bf16_copy(w: torch.Tensor) -> torch.Tensor:
    """Exact bf16 copy of an fp32 tensor holding bf16 values, cached on the tensor itself."""
    if w.dtype == torch.bfloat16:
        return w
    c = getattr(w, "_nano_bf16", None)
    if c is None:
        c = w.to(torch.bfloat16)
        w._nano_bf16 = c
    return c


def router_logits(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """fp32 router logits (M, E) for M <= MAX_TOKENS."""
    M, H = x.shape
    E = router_w.shape[0]
    logits = torch.empty(M, E, dtype=torch.float32, device=x.device)
    # per-token programs up to ROUTER_ROW_MAX: a token's logits do not depend on the batch size
    block_m = 1 if M <= ROUTER_ROW_MAX else triton.next_power_of_2(M)
    block_k = _router_block_k(block_m)
    _router_logits_kernel[(E, triton.cdiv(M, block_m))](x, router_w, logits, M, K=H, E=E, BLOCK_M=block_m,
                                                        BLOCK_K=block_k, num_warps=8)
    return logits


def _topk_tensors(logits, router_bias, top_k, route_scale):
    M, E = logits.shape
    idx = torch.empty(M, top_k, dtype=torch.int32, device=logits.device)
    w = torch.empty(M, top_k, dtype=torch.float32, device=logits.device)
    _topk_kernel[(M,)](logits, router_bias, idx, w, route_scale, E=E, TOP_K=top_k, num_warps=1)
    return idx, w


def _packed_views(wt: NVFP4Weight | MXFP8Weight):
    """(weights as uint8, block scales as uint8, global scale (a dummy for MXFP8), is_nvfp4, format name)."""
    if isinstance(wt, NVFP4Weight):
        assert wt.tiled, "the NVFP4 kernels read the tiled layout (weights.tile_nvfp4_)"
        return wt.packed, wt.block_scale.view(torch.uint8), wt.global_scale, True, "nvfp4"
    return wt.data.view(torch.uint8), wt.block_scale, wt.block_scale, False, "mxfp8"


def _tiles(which: str, path: str, fmt: str, n_out: int, k_in: int) -> dict:
    if path == "marlin":
        return {}
    if path == "marlin_sorted":
        return dict(BLOCK_M=moe_w4.WGMMA_TILES["BN"] if moe_w4.wgmma_available() else moe_w4.sorted_tiles()["BM"])
    t = TILES[(which, path, fmt)]
    assert t.get("PACKED", 0) != 2 or t["BLOCK_K"] >= 128, "PACKED=2 needs BLOCK_K >= 128 (8 dots of K >= 16)"
    assert k_in % t["BLOCK_K"] == 0 and n_out % t["BLOCK_N"] == 0, "tiles must divide the matrix (no edge masks)"
    return t


def _path_for(path: str | None, M: int, fmt: str) -> str:
    """MXFP8 maps marlin / marlin_sorted to grouped / sorted."""
    path = path or default_path(M, fmt)
    if fmt != "nvfp4" and path in ("marlin", "marlin_sorted"):
        return "grouped" if path == "marlin" else "sorted"
    return path


def _counters(device, n: int) -> torch.Tensor:
    """Zeroed counters, made before graph capture; the kernels reset every counter they touch."""
    if device not in _COUNTERS or _COUNTERS[device].numel() < n:
        _COUNTERS[device] = torch.zeros(max(n, 1024), dtype=torch.int32, device=device)
    return _COUNTERS[device]


def expert_gate_up(x: torch.Tensor, topk_idx: torch.Tensor, gate_up: NVFP4Weight | MXFP8Weight,
                   gate_cap: float = GATE_SOFTCAP, up_cap: float = UP_SOFTCAP, path: str | None = None,
                   align=None) -> torch.Tensor:
    """h (M, k, I) per (token, slot). The marlin paths return fp16 h, readable only by their down kernels."""
    M, H = x.shape
    assert x.is_contiguous() and topk_idx.dtype == torch.int32
    top_k, I = topk_idx.shape[1], gate_up.block_scale.shape[1] // 2
    w, s, g, nvfp4, fmt = _packed_views(gate_up)
    path = _path_for(path, M, fmt)
    assert path in ("sorted", "marlin_sorted") or M <= MAX_TOKENS
    t = _tiles("gate_up", path, fmt, I, H)
    if path == "marlin":
        assert (gate_cap, up_cap) == (GATE_SOFTCAP, UP_SOFTCAP)
        h = torch.empty(M, top_k, I, dtype=torch.float16, device=x.device)
        return moe_w4.launch(0, x, topk_idx, w, s, g, h, None)
    if path == "marlin_sorted":
        assert (gate_cap, up_cap) == (GATE_SOFTCAP, UP_SOFTCAP)
        order, tables = align or align_by_expert(topk_idx, gate_up.block_scale.shape[0], (t["BLOCK_M"],))
        blocks, nb = tables[t["BLOCK_M"]]
        h = torch.empty(M, top_k, I, dtype=torch.float16, device=x.device)
        if moe_w4.wgmma_available():
            return moe_w4.launch_wgmma(0, to_wg_order(x), order, blocks, nb, w, s, g, h)
        return moe_w4.launch_sorted(0, to_frag_order(x), order, blocks, nb, w, s, g, h)
    h = torch.empty(M, top_k, I, dtype=x.dtype, device=x.device)
    consts = dict(K=H, I=I, TOP_K=top_k, NVFP4=nvfp4, GATE_CAP=gate_cap, UP_CAP=up_cap, **t)
    if path == "gemv":
        _launch(_gate_up_gemv_kernel, (M * top_k, I // t["BLOCK_N"]), x, topk_idx, w, s, g, h, **consts)
    elif path == "sorted":
        order, tables = align or align_by_expert(topk_idx, gate_up.block_scale.shape[0], (t["BLOCK_M"],))
        blocks, nb = tables[t["BLOCK_M"]]
        _launch(_gate_up_sorted_kernel, (I // t["BLOCK_N"], nb), x, order, blocks, nb, w, s, g, h, **consts)
    else:
        grid = (gate_up.block_scale.shape[0], I // t["BLOCK_N"])
        _launch(_gate_up_grouped_kernel, grid, x, topk_idx, w, s, g, h, M, BLOCK_M=max(16, triton.next_power_of_2(M)),
                **consts)
    return h


def expert_down(h: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor,
                down: NVFP4Weight | MXFP8Weight, path: str | None = None, align=None,
                defer_sum: bool = False) -> "torch.Tensor | SlotRows":
    """out (M, H) bf16 = sum over slots of w * (h W2[e]^T); defer_sum returns `SlotRows` (marlin, grouped)."""
    M, top_k, I = h.shape
    H = down.block_scale.shape[1]
    w, s, g, nvfp4, fmt = _packed_views(down)
    path = _path_for(path, M, fmt)
    t = _tiles("down", path, fmt, H, I)
    y = torch.empty(M, top_k, H, dtype=torch.bfloat16 if "sorted" in path else torch.float32, device=h.device)
    out = torch.empty(M, H, dtype=torch.bfloat16, device=h.device)
    consts = dict(K=I, N=H, TOP_K=top_k, NVFP4=nvfp4, **t)
    if path == "marlin":
        assert h.dtype == torch.float16, "marlin down reads h from marlin gate_up"
        moe_w4.launch(1, h, topk_idx, w, s, g, y, topk_w)
        if defer_sum:
            return SlotRows(y)
        _sum_slots_kernel[(M, H // 256)](y, topk_w, out, N=H, TOP_K=top_k, BLOCK_N=256, WEIGHTED=False)
    elif path == "marlin_sorted":
        assert h.dtype == torch.float16, "marlin_sorted down reads h from marlin_sorted gate_up"
        order, tables = align or align_by_expert(topk_idx, down.block_scale.shape[0], (t["BLOCK_M"],))
        blocks, nb = tables[t["BLOCK_M"]]
        if moe_w4.wgmma_available():
            moe_w4.launch_wgmma(1, h.view(M * top_k, I), order, blocks, nb, w, s, g, y)
        else:
            moe_w4.launch_sorted(1, h.view(M * top_k, I), order, blocks, nb, w, s, g, y)
        _sum_slots_kernel[(M, H // 256)](y, topk_w, out, N=H, TOP_K=top_k, BLOCK_N=256, WEIGHTED=True)
    elif path == "sorted":
        order, tables = align or align_by_expert(topk_idx, down.block_scale.shape[0], (t["BLOCK_M"],))
        blocks, nb = tables[t["BLOCK_M"]]
        _launch(_down_sorted_kernel, (H // t["BLOCK_N"], nb), h, order, blocks, nb, w, s, g, y, **consts)
        _sum_slots_kernel[(M, H // 256)](y, topk_w, out, N=H, TOP_K=top_k, BLOCK_N=256, WEIGHTED=True)
    elif path == "gemv":
        counters = _counters(h.device, MAX_TOKENS * H)
        _launch(_down_gemv_kernel, (M * top_k, H // t["BLOCK_N"]), h, topk_idx, topk_w, w, s, g, y, counters, out,
                **consts)
    else:
        grid = (down.block_scale.shape[0], H // t["BLOCK_N"])
        _launch(_down_grouped_kernel, grid, h, topk_idx, topk_w, w, s, g, y, M,
                BLOCK_M=max(16, triton.next_power_of_2(M)), **consts)
        if defer_sum:
            return SlotRows(y)
        _sum_slots_kernel[(M, H // 256)](y, topk_w, out, N=H, TOP_K=top_k, BLOCK_N=256, WEIGHTED=False)
    return out


def expert_forward(x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor,
                   gate_up: NVFP4Weight | MXFP8Weight, down: NVFP4Weight | MXFP8Weight,
                   path: str | None = None, defer_sum: bool = False) -> "torch.Tensor | SlotRows":
    """x (M, H) bf16 -> (M, H) bf16; M <= 64 except on the sorted paths."""
    topk_idx = topk_idx.to(torch.int32).contiguous()
    topk_w = topk_w.float().contiguous()
    align = None
    fmt = _packed_views(gate_up)[4]
    p = _path_for(path, x.shape[0], fmt)
    if p in ("sorted", "marlin_sorted"):
        H, I = x.shape[1], gate_up.block_scale.shape[1] // 2
        bms = (_tiles("gate_up", p, fmt, I, H)["BLOCK_M"], _tiles("down", p, fmt, H, I)["BLOCK_M"])
        align = align_by_expert(topk_idx, gate_up.block_scale.shape[0], tuple(dict.fromkeys(bms)))
    h = expert_gate_up(x, topk_idx, gate_up, path=path, align=align)
    return expert_down(h, topk_idx, topk_w, down, path=path, align=align, defer_sum=defer_sum)


def fused_moe(x: torch.Tensor, router_w: torch.Tensor, router_bias: torch.Tensor,
              gate_up: NVFP4Weight | MXFP8Weight, down: NVFP4Weight | MXFP8Weight,
              defer_sum: bool = False) -> "torch.Tensor | SlotRows":
    """x (..., H) bf16 -> (..., H) bf16. No host syncs; CUDA-graph capturable for M <= 64."""
    shape = x.shape
    x = x.reshape(-1, shape[-1]).contiguous()
    idx, w = route(x, router_w, router_bias)
    out = expert_forward(x, idx, w, gate_up, down, defer_sum=defer_sum and len(shape) == 2)
    return out if isinstance(out, SlotRows) else out.view(shape)


def expert_bytes(w: NVFP4Weight | MXFP8Weight, n_experts: int = TOP_K) -> int:
    """Bytes of packed weights + scales of `n_experts` experts of this matrix (what a kernel must read)."""
    tensors = (w.packed, w.block_scale, w.global_scale) if isinstance(w, NVFP4Weight) else (w.data, w.block_scale)
    return sum(t[0].numel() * t.element_size() for t in tensors) * n_experts


# ---- Checkpoint NVFP4 bytes -> the tiled layout of weights.tile_nvfp4_ (cpu_experts' prefill staging)
TILE_STEP_BYTES = TILE_K // 2  # an NVFP4 tile row: 128 codes in 64 bytes
TILE_ROWS_BLOCK = 64
assert BIT_POS == {3: (15, 9), 7: (31, 25), 2: (12, 6), 6: (28, 22), 1: (13, 0), 5: (29, 16), 0: (14, 3),
                   4: (30, 19)}, "_move_bits hard-codes weights.BIT_POS"


@triton.jit
def _move_bits(q):
    # int32 words of 8 NVFP4 codes: checkpoint nibble order -> weights.BIT_POS order
    q = q.to(tl.uint32, bitcast=True)
    o = (((q >> 3) & 1) << 14) | ((q & 7) << 3)
    o |= (((q >> 7) & 1) << 13) | (((q >> 4) & 7) << 0)
    o |= (((q >> 11) & 1) << 12) | (((q >> 8) & 7) << 6)
    o |= (((q >> 15) & 1) << 15) | (((q >> 12) & 7) << 9)
    o |= (((q >> 19) & 1) << 30) | (((q >> 16) & 7) << 19)
    o |= (((q >> 23) & 1) << 29) | (((q >> 20) & 7) << 16)
    o |= (((q >> 27) & 1) << 28) | (((q >> 24) & 7) << 22)
    o |= (((q >> 31) & 1) << 31) | (((q >> 28) & 7) << 25)
    return o.to(tl.int32, bitcast=True)


@triton.jit
def _tile_rows_kernel(src, dst, n_rows, T, S, G: tl.constexpr, W: tl.constexpr, MOVE: tl.constexpr,
                      BR: tl.constexpr):
    # dst rows [e][g][t][s][r] <- src rows [e][t][r][g][s] (W int32 words each); G = 2 de-interleaves gate/up, MOVE
    # also moves the code bits
    R = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    m = R < n_rows
    r = R % 16
    q = R // 16
    s = q % S
    q = q // S
    t = q % T
    q = q // T
    g = q % G
    e = q // G
    sr = (((e * T + t) * 16 + r) * G + g) * S + s
    w = tl.arange(0, W)
    q = tl.load(src + sr[:, None] * W + w[None, :], mask=m[:, None])
    if MOVE:
        q = _move_bits(q)
    tl.store(dst + R[:, None] * W + w[None, :], q, mask=m[:, None])


def tile_nvfp4_experts(src: dict, gate_up: NVFP4Weight, down: NVFP4Weight, j: int, I: int, H: int) -> None:
    """k experts' checkpoint codes and scales src {"w13", "s13", "w2", "s2"} -> experts j .. j + k - 1 of the stacks."""
    k = src["w13"].shape[0]
    assert I % TILE_ROWS == 0 and H % TILE_ROWS == 0 and (H // 2) % TILE_STEP_BYTES == 0 \
        and (I // 2) % TILE_STEP_BYTES == 0, "untiled NVFP4 (tiny model)"
    # (stack, checkpoint suffix, G = gate/up halves, tiles of rows, tile steps along a row)
    for w, suffix, G, T, S in ((gate_up, "13", 2, I // TILE_ROWS, H // 2 // TILE_STEP_BYTES),
                               (down, "2", 1, H // TILE_ROWS, I // 2 // TILE_STEP_BYTES)):
        for out, key, W, move in ((w.packed, "w", TILE_STEP_BYTES // 4, True), (w.block_scale, "s", 2, False)):
            n_rows = k * G * T * S * TILE_ROWS
            _tile_rows_kernel[(triton.cdiv(n_rows, TILE_ROWS_BLOCK),)](
                src[key + suffix].view(torch.int32), out[j : j + k].view(torch.int32), n_rows, T, S, G=G, W=W,
                MOVE=move, BR=TILE_ROWS_BLOCK)


# ---- SoloSpec's shared router: one expert set for a whole draft block (solospec.shared_route_ref, Eq. 9)
@triton.jit
def _shared_route_kernel(LOGITS, BIAS, ROWW, RES, IDX_OUT, W_OUT, M, route_scale, eta,
                         E: tl.constexpr, E_P2: tl.constexpr, BLOCK_M: tl.constexpr,
                         TOP_K: tl.constexpr, N_RES: tl.constexpr, MAX_COUNT: tl.constexpr):
    rows = tl.arange(0, BLOCK_M)
    e = tl.arange(0, E_P2)
    rok, eok = rows < M, e < E
    logits = tl.load(LOGITS + rows[:, None] * E + e[None, :], mask=rok[:, None] & eok[None, :], other=0.0)
    probs = tl.sigmoid(logits)
    bias = tl.load(BIAS + e, mask=eok, other=0.0)
    nu = tl.load(ROWW + rows, mask=rok, other=0.0)
    nu = nu / tl.sum(nu, axis=0)
    score = tl.sum(probs * nu[:, None], axis=0) + bias
    bonus = tl.zeros([E_P2], tl.float32)
    for i in tl.static_range(N_RES):
        pr = N_RES - 1 - i
        row = tl.load(RES + 2 * pr)
        count = tl.load(RES + 2 * pr + 1)
        choice = tl.sum(tl.where(rows[:, None] == row, probs, 0.0), axis=0) + bias
        choice = tl.where(eok, choice, float("-inf"))
        for c in tl.static_range(MAX_COUNT):
            best = tl.argmax(choice, axis=0)
            bonus = tl.where((e == best) & (c < count), 100.0 * (N_RES - pr), bonus)
            choice = tl.where(e == best, float("-inf"), choice)
    sel = tl.where(eok, score + bonus, float("-inf"))
    j = tl.arange(0, TOP_K)
    idx = tl.zeros([TOP_K], tl.int32)
    g = tl.zeros([BLOCK_M, TOP_K], tl.float32)
    for i in tl.static_range(TOP_K):
        best = tl.argmax(sel, axis=0)
        idx = tl.where(j == i, best, idx)
        col = tl.sum(tl.where(e[None, :] == best, probs, 0.0), axis=1)
        g = tl.where(j[None, :] == i, col[:, None], g)
        sel = tl.where(e == best, float("-inf"), sel)
    g = tl.exp(eta * tl.log(g))
    g = g / tl.sum(g, axis=1)[:, None] * route_scale
    out = rows[:, None] * TOP_K + j[None, :]
    tl.store(IDX_OUT + out, tl.broadcast_to(idx[None, :], [BLOCK_M, TOP_K]), mask=rok[:, None])
    tl.store(W_OUT + out, g, mask=rok[:, None])


class SharedRouter:
    """solospec.shared_route_ref as one Triton program; scfg: a solospec.SoloSpecConfig."""

    def __init__(self, scfg, rows: int, device, route_scale: float = 8.0):
        self.scfg, self.R, self.route_scale = scfg, rows, route_scale
        self.row_w = torch.tensor(scfg.moe_shared_row_weights[:rows], dtype=torch.float32, device=device)
        self.res = torch.tensor(scfg.moe_shared_reserved, dtype=torch.int32, device=device).flatten()
        self.max_count = max(c for _, c in scfg.moe_shared_reserved)

    def __call__(self, logits: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        R, E = logits.shape
        K = self.scfg.moe_top_k
        idx = torch.empty(R, K, dtype=torch.int32, device=logits.device)
        w = torch.empty(R, K, dtype=torch.float32, device=logits.device)
        _shared_route_kernel[(1,)](
            logits, bias, self.row_w, self.res, idx, w, R, self.route_scale,
            self.scfg.moe_shared_weight_power, E=E, E_P2=triton.next_power_of_2(E),
            BLOCK_M=triton.next_power_of_2(R), TOP_K=K, N_RES=len(self.scfg.moe_shared_reserved),
            MAX_COUNT=self.max_count, num_warps=4
        )
        return idx, w
