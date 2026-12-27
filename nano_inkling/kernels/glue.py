"""Small glue kernels: the attention output gate and the conv states of a speculative verify block."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _sigmoid_gate_kernel(A, G, Out, N, stride_am, stride_gm, stride_om, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    a = tl.load(A + m * stride_am + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + m * stride_gm + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + m * stride_om + cols, (a * tl.sigmoid(g)).to(Out.dtype.element_ty), mask=mask)


def sigmoid_gate(a: Tensor, gate: Tensor, block: int = 1024) -> Tensor:
    """a: [M, N] bf16 attention output, gate: [M, N] bf16 logits (any row stride) -> [M, N] bf16."""
    M, N = a.shape
    assert a.stride(-1) == 1 and gate.stride(-1) == 1
    out = torch.empty(M, N, device=a.device, dtype=torch.bfloat16)
    _sigmoid_gate_kernel[(M, triton.cdiv(N, block))](a, gate, out, N, a.stride(0), gate.stride(0), out.stride(0),
                                                      BLOCK=block, num_warps=4)
    return out


def sigmoid_gate_ref(a: Tensor, gate: Tensor) -> Tensor:
    return (a.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)


@triton.jit
def _block_conv_states_kernel(State, X, Out, C, stride_sc, stride_xr, stride_or, stride_oc,
                              K1: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    for i in tl.static_range(K1):
        j = r + i  # index into [state_0 .. state_{K1-1}, x_0, x_1, ...]
        if j < K1:
            v = tl.load(State + c * stride_sc + j, mask=mask, other=0.0)
        else:
            v = tl.load(X + (j - K1) * stride_xr + c, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out + r * stride_or + c * stride_oc + i, v, mask=mask)


def block_conv_states(state: Tensor, x: Tensor, out: Tensor, block: int = 512) -> Tensor:
    """state [C, K-1] fp32, x [T, C] -> out [T, C, K-1]: out[r] = last K-1 columns of [state, x_0 .. x_{r-1}]."""
    T, C, K1 = out.shape
    assert state.stride(-1) == 1 and x.stride(-1) == 1 and out.stride(-1) == 1
    _block_conv_states_kernel[(T, triton.cdiv(C, block))](state, x, out, C, state.stride(0), x.stride(0),
                                                           out.stride(0), out.stride(1), K1=K1, BLOCK=block,
                                                           num_warps=4)
    return out


def block_conv_states_ref(state: Tensor, x: Tensor) -> Tensor:
    context = torch.cat([state, x.float().t()], dim=-1)
    return context.unfold(-1, state.shape[-1], 1)[:, : x.shape[0]].transpose(0, 1).contiguous()
