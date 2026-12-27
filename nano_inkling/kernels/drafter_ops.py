"""Fused kernels for one step of the drafter's Markov head, plus its opt-in block attention.

The Markov kernels round where the torch code rounds, with the same math functions, so drafts are bit-identical.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice


@triton.jit
def _bf(x):
    b = x.to(tl.uint32, bitcast=True)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.to(tl.float32, bitcast=True)


@triton.jit
def _markov_gate_kernel(Raw, Ctx, Inp, Latent, R: tl.constexpr):
    r = tl.arange(0, R)
    g = _bf(tl.load(Raw + r) + tl.load(Ctx + r))
    c = _bf(tl.load(Raw + R + r) + tl.load(Ctx + R + r))
    o = _bf(tl.load(Raw + 2 * R + r) + tl.load(Ctx + 2 * R + r))
    gate = _bf(libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g)))
    state = tl.load(Inp + r)
    state = _bf(_bf(gate * state) + _bf(_bf(1.0 - gate) * _bf(libdevice.tanh(c))))
    tl.store(Inp + r, state)
    tl.store(Latent + r, libdevice.tanh(o).to(tl.bfloat16))


@triton.jit
def _softcap_max_kernel(Base, Bias, PartMax, PartIdx, PartSum, V, inv_cap, cap, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < V
    z = tl.load(Base + offs, mask=ok, other=0.0).to(tl.float32)
    z = z + tl.load(Bias + offs, mask=ok, other=0.0).to(tl.float32)
    z = _bf(libdevice.tanh(_bf(z) * inv_cap) * cap)
    z = tl.where(ok, z, float("-inf"))
    m = tl.max(z, 0)
    tl.store(PartMax + pid, m)
    tl.store(PartIdx + pid, tl.min(tl.where(z == m, offs, V), 0))
    tl.store(PartSum + pid, tl.sum(tl.exp(z - m), 0))


@triton.jit
def _argmax_finish_kernel(PartMax, PartIdx, PartSum, NP, Out, Conf, W1, Inp, R: tl.constexpr, NPB: tl.constexpr):
    i = tl.arange(0, NPB)
    pm = tl.load(PartMax + i, mask=i < NP, other=float("-inf"))
    pi = tl.load(PartIdx + i, mask=i < NP, other=2**30)
    m = tl.max(pm, 0)
    idx = tl.min(tl.where(pm == m, pi, 2**30), 0)
    tl.store(Out, idx.to(tl.int64))
    ps = tl.load(PartSum + i, mask=i < NP, other=0.0)
    tl.store(Conf, 1.0 / tl.sum(ps * tl.exp(pm - m), 0))
    r = tl.arange(0, R)
    tl.store(Inp + R + r, tl.load(W1 + idx.to(tl.int64) * R + r).to(tl.float32))


class MarkovStep:
    BLOCK = 2048

    def __init__(self, rank: int, vocab: int, softcap: float, device):
        self.R, self.V, self.cap = rank, vocab, softcap
        self.inv_cap = float(np.float32(1.0) / np.float32(softcap))
        self.NP = triton.cdiv(vocab, self.BLOCK)
        self.part_max = torch.empty(self.NP, device=device)
        self.part_idx = torch.empty(self.NP, device=device, dtype=torch.int32)
        self.part_sum = torch.empty(self.NP, device=device)
        self.conf = torch.zeros(1, device=device)
        self.inp = torch.zeros(1, 2 * rank, device=device)
        self.latent = torch.empty(1, rank, device=device, dtype=torch.bfloat16)

    def gate(self, raw: Tensor, ctx: Tensor) -> Tensor:
        _markov_gate_kernel[(1,)](raw, ctx, self.inp, self.latent, R=self.R)
        return self.latent

    def pick(self, base: Tensor, bias: Tensor, out: Tensor, w1: Tensor, conf: Tensor | None = None) -> None:
        _softcap_max_kernel[(self.NP,)](base, bias, self.part_max, self.part_idx, self.part_sum, self.V,
                                        self.inv_cap, self.cap, BLOCK=self.BLOCK)
        _argmax_finish_kernel[(1,)](self.part_max, self.part_idx, self.part_sum, self.NP, out,
                                    self.conf if conf is None else conf, w1, self.inp, R=self.R,
                                    NPB=triton.next_power_of_2(self.NP))


@triton.jit
def _block_attn_split_kernel(Q, K, V, P, PartO, PartM, PartL, S, scale, WINDOW: tl.constexpr,
                             T: tl.constexpr, H: tl.constexpr, KV: tl.constexpr, HD: tl.constexpr,
                             NSPLIT: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr):
    kvh, sp = tl.program_id(0), tl.program_id(1)
    G: tl.constexpr = H // KV
    r = tl.arange(0, ROWS)
    d = tl.arange(0, HD)
    row_ok = r < G * T
    t, g = r % T, r // T
    q = tl.load(Q + (t * H + kvh * G + g)[:, None] * HD + d[None, :], mask=row_ok[:, None], other=0.0)
    p = tl.load(P)
    lo = p * 0
    if WINDOW > 0:
        lo = tl.maximum(p - WINDOW, 0)
    if sp < NSPLIT:
        chunk = tl.cdiv(p - lo, NSPLIT)
        start = lo + sp * chunk
        end = tl.minimum(start + chunk, p)
    else:
        start = p * 0 + S
        end = start + T
    m = tl.full([ROWS], float("-inf"), tl.float32)
    l = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, HD], tl.float32)
    for n0 in range(start, end, BLOCK_N):
        j = n0 + tl.arange(0, BLOCK_N)
        ok = j < end
        kv_off = (j * KV + kvh)[:, None] * HD + d[None, :]
        k = tl.load(K + kv_off, mask=ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp(m - m_new)
        e = tl.exp(s - m_new[:, None])
        l = l * alpha + tl.sum(e, 1)
        v = tl.load(V + kv_off, mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(e.to(tl.bfloat16), v)
        m = m_new
    base = kvh * (NSPLIT + 1) + sp
    tl.store(PartO + (base * ROWS + r)[:, None] * HD + d[None, :], acc)
    tl.store(PartM + base * ROWS + r, m)
    tl.store(PartL + base * ROWS + r, l)


@triton.jit
def _block_attn_combine_kernel(PartO, PartM, PartL, Out, T: tl.constexpr, H: tl.constexpr, KV: tl.constexpr,
                               HD: tl.constexpr, NSPLIT: tl.constexpr, ROWS: tl.constexpr):
    kvh = tl.program_id(0)
    G: tl.constexpr = H // KV
    r = tl.arange(0, ROWS)
    d = tl.arange(0, HD)
    M = tl.full([ROWS], float("-inf"), tl.float32)
    for sp in range(NSPLIT + 1):
        M = tl.maximum(M, tl.load(PartM + (kvh * (NSPLIT + 1) + sp) * ROWS + r))
    L = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, HD], tl.float32)
    for sp in range(NSPLIT + 1):
        base = kvh * (NSPLIT + 1) + sp
        w = tl.exp(tl.load(PartM + base * ROWS + r) - M)
        L += w * tl.load(PartL + base * ROWS + r)
        acc += w[:, None] * tl.load(PartO + (base * ROWS + r)[:, None] * HD + d[None, :])
    t, g = r % T, r // T
    out = (acc / L[:, None]).to(tl.bfloat16)
    tl.store(Out + (t * H + kvh * G + g)[:, None] * HD + d[None, :], out, mask=(r < G * T)[:, None])


class BlockAttention:
    NSPLIT, BLOCK_N = 16, 64

    def __init__(self, T: int, H: int, KV: int, HD: int, device):
        self.T, self.H, self.KV, self.HD = T, H, KV, HD
        self.rows = max(16, triton.next_power_of_2(H // KV * T))
        n = KV * (self.NSPLIT + 1) * self.rows
        self.part_o = torch.empty(n, HD, device=device)
        self.part_m = torch.empty(n, device=device)
        self.part_l = torch.empty(n, device=device)
        self.out = torch.empty(T, H * HD, device=device, dtype=torch.bfloat16)

    def __call__(self, q: Tensor, k_buf: Tensor, v_buf: Tensor, p: Tensor, window: int) -> Tensor:
        S = k_buf.shape[0] - self.T
        args = dict(T=self.T, H=self.H, KV=self.KV, HD=self.HD, NSPLIT=self.NSPLIT, ROWS=self.rows)
        _block_attn_split_kernel[(self.KV, self.NSPLIT + 1)](
            q.contiguous(), k_buf, v_buf, p, self.part_o, self.part_m, self.part_l, S, self.HD ** -0.5, WINDOW=window,
            BLOCK_N=self.BLOCK_N, num_warps=4, **args)
        _block_attn_combine_kernel[(self.KV,)](self.part_o, self.part_m, self.part_l, self.out, num_warps=4, **args)
        return self.out
