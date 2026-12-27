"""Plain-PyTorch reference forward pass of Inkling 2 Mini (text only).

This is transformers' modeling_inkling2_loop.py rewritten with explicit caches (VisitCache), and it matches it exactly,
including where values round to bf16. It is the specification the fast kernels are tested against; model.py runs the
same math with them.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from nano_inkling.config import InklingConfig

# Ring slots beyond the window: a step (a verify or draft block) may write this many rows before it reads.
RING_SLACK = 64
# Default of allocate_cache(ring=None); False gives every visit max_seq_len slots.
RING_KV = True
# kv_dtype="fp8": the full-attention visits keep K/V in float8_e4m3fn with one fp32 scale per (token, head),
# amax -> 448 (the recipe of the FP8 dense weights, kernels/gemv.py); the sliding rings stay bf16.
KV_DTYPES = ("bf16", "fp8")
FP8_MAX = 448.0
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)

CONV_K, CONV_V, CONV_ATTN, CONV_MLP = range(4)


@dataclass
class VisitCache:
    k: Tensor  # [batch, n_kv_heads, S, head_dim] bf16; position p in slot p % S
    v: Tensor
    # fp32 [batch, channels, kernel - 1]: the last inputs of the k, v, post-attn and post-MLP convs
    conv: list[Tensor]
    # Set for a speculative block (rows = consecutive positions of one sequence): the sequence's conv states, read only.
    # `conv` then holds per-row scratch: row r = the state after row r.
    seq_conv: list[Tensor] | None = None
    # fp8 K/V: fp32 [batch, n_kv_heads, S], value = k * k_scale
    k_scale: Tensor | None = None
    v_scale: Tensor | None = None

    def put(self, index, k: Tensor, v: Tensor) -> None:
        """self.k[index] = k, self.v[index] = v (quantized if fp8); index covers the first three dims."""
        for cache, scale, x in ((self.k, self.k_scale, k), (self.v, self.v_scale, v)):
            if scale is None:
                cache[index] = x
            else:
                cache[index], scale[index] = quantize_kv(x)

    def get(self, index) -> tuple[Tensor, Tensor]:
        if self.k_scale is None:
            return self.k[index], self.v[index]
        return dequantize_kv(self.k[index], self.k_scale[index]), dequantize_kv(self.v[index], self.v_scale[index])

    def view(self, rows, conv: list[Tensor], seq_conv: list[Tensor] | None = None) -> "VisitCache":
        """rows(t) of K/V (and their scales), with these conv states."""
        ks, vs = (None if t is None else rows(t) for t in (self.k_scale, self.v_scale))
        return VisitCache(rows(self.k), rows(self.v), conv, seq_conv, ks, vs)


def quantize_kv(x: Tensor) -> tuple[Tensor, Tensor]:
    """[..., head_dim] -> (float8_e4m3fn, fp32 scale [...]); the kernels' writes are bit-identical."""
    x = x.float()
    scale = (x.abs().amax(-1) * (1 / FP8_MAX)).clamp(min=FP8_MIN_SCALE)
    return (x / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def dequantize_kv(q: Tensor, scale: Tensor) -> Tensor:
    return (q.float() * scale[..., None]).to(torch.bfloat16)


def cache_len(cfg: InklingConfig, layer: int, max_seq_len: int, ring: bool = True) -> int:
    if ring and cfg.sliding_layers[layer]:
        return min(max_seq_len, cfg.sliding_window + RING_SLACK)
    return max_seq_len


def allocate_cache(cfg: InklingConfig, batch: int, max_seq_len: int, device, dtype,
                   ring: bool | None = None, kv_dtype: str = "bf16") -> list[VisitCache]:
    assert kv_dtype in KV_DTYPES, kv_dtype
    ring = RING_KV if ring is None else ring
    conv_taps = cfg.conv_kernel_size - 1
    caches = []
    for layer, _ in cfg.visit_plan():
        _, n_kv, head_dim = cfg.attn_shape(layer)
        slots = cache_len(cfg, layer, max_seq_len, ring)
        conv_channels = (n_kv * head_dim, n_kv * head_dim, cfg.hidden_size, cfg.hidden_size)
        fp8 = kv_dtype == "fp8" and not cfg.sliding_layers[layer]
        kv = torch.float8_e4m3fn if fp8 else dtype
        scales = [torch.zeros(batch, n_kv, slots, device=device) for _ in range(2)] if fp8 else [None, None]
        caches.append(VisitCache(torch.zeros(batch, n_kv, slots, head_dim, device=device, dtype=kv),
                                 torch.zeros(batch, n_kv, slots, head_dim, device=device, dtype=kv),
                                 [torch.zeros(batch, c, conv_taps, device=device, dtype=torch.float32)
                                  for c in conv_channels], None, *scales))
    return caches


def kv_bytes(cfg: InklingConfig, batch: int, max_seq_len: int, ring: bool | None = None, kv_dtype: str = "bf16") -> int:
    ring = RING_KV if ring is None else ring
    total = 0
    for layer, _ in cfg.visit_plan():
        _, n_kv, head_dim = cfg.attn_shape(layer)
        fp8 = kv_dtype == "fp8" and not cfg.sliding_layers[layer]
        per_head = head_dim + 4 if fp8 else 2 * head_dim  # fp8: + the fp32 scale
        total += 2 * batch * n_kv * per_head * cache_len(cfg, layer, max_seq_len, ring)
    return total


def rows_of(cache: list[VisitCache], start: int, stop: int) -> list[VisitCache]:
    return [c.view(lambda t: t[start:stop], [s[start:stop] for s in c.conv]) for c in cache]


def reset_conv_states(cache: list[VisitCache], rows: int) -> None:
    for c in cache:
        for state in c.conv:
            state[:rows].zero_()


def rollback_conv(conv_log: list, n: int) -> None:
    """Undo a chunk's conv-state updates beyond its first n tokens.

    conv_log holds (state, state before the chunk, chunk inputs [B, T, C]); state <- the last K-1 inputs of [old state,
    x[:, :n]].
    """
    for state, old, x in conv_log:
        context = torch.cat([old, x[:, :n].float().transpose(1, 2)], dim=-1)
        state.copy_(context[..., -state.shape[-1] :])


# Guards a division by a vector norm, and the router's weight renormalisation.
NORM_EPS = 1e-6
ROUTER_EPS = 1e-20


def rms_norm(x: Tensor, weight: Tensor | None, eps: float) -> Tensor:
    in_dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        x = weight * x  # bf16 weight * fp32 -> fp32
    return x.to(in_dtype)


def l2_clip(x: Tensor, threshold: float, scale: Tensor | None = None) -> Tensor:
    in_dtype = x.dtype
    x = x.float()
    if scale is not None:
        x = x * scale.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return (x * (threshold / (norm + NORM_EPS)).clamp(max=1.0)).to(in_dtype)


def log_scale(x: Tensor, positions: Tensor, cfg: InklingConfig) -> Tensor:
    ratio = ((positions + 1).float() / cfg.log_scaling_n_floor).clamp(min=1.0)
    s = 1.0 + cfg.log_scaling_alpha * torch.log(ratio)
    return (x.float() * s[:, None, None]).to(x.dtype)


def softcap(x: Tensor, cap: float) -> Tensor:
    return torch.tanh(x / cap) * cap


def attention_residual(query: Tensor, blocks: Tensor, partial: Tensor) -> Tensor:
    """Depth attention: per token, attend over the finished blocks and the partial block.

    query [nq, H] over blocks [b, s, nb, H] + partial [b, s, H] -> [b, s, nq, H] fp32.
    """
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    stacked = rms_norm(stacked, None, NORM_EPS)
    hidden = stacked.shape[-1]
    q = query.float().view(-1, hidden).expand(*stacked.shape[:-2], -1, -1)
    scores = torch.matmul(q, stacked.transpose(-1, -2)) * hidden**-0.5
    return torch.matmul(F.softmax(scores, dim=-1, dtype=torch.float32), stacked)


def message_gate(w: dict, prefix: str, h: Tensor, msg: Tensor, eps: float) -> Tensor:
    """Blend in a message from the previous loop pass: (1 - tanh(f)) * h + tanh(m) * msg.

    The forget and message gates f and m come from a rank-64 projection of [h, msg].
    """
    h, msg = h.float(), msg.float()
    down = w[prefix + ".down_proj.weight"]
    g = torch.cat([rms_norm(h, None, eps), rms_norm(msg, None, eps)], dim=-1)
    g = F.linear(g.to(down.dtype), down).float()
    forget = torch.tanh(F.linear(g, w[prefix + ".forget_gate_proj.weight"]))
    message = torch.tanh(F.linear(g, w[prefix + ".message_gate_proj.weight"]))
    return (1 - forget) * h + message * msg


def short_conv(x: Tensor, weight: Tensor, state: Tensor) -> Tensor:
    """Causal depthwise conv over the sequence, plus the input; `state` holds (and gets) the previous inputs.
    """
    kernel = weight.shape[-1]
    xf = x.float()
    context = torch.cat([state, xf.transpose(1, 2)], dim=-1)
    state.copy_(context[..., -(kernel - 1) :])
    out = F.conv1d(context, weight.unsqueeze(1), groups=weight.shape[0])
    return ((out.transpose(1, 2) + xf) / math.sqrt(kernel + 1)).to(x.dtype)


def dynamic_short_conv(x: Tensor, dyn_input: Tensor, static_w: Tensor, proj_w: Tensor, n_heads: int,
                       state: Tensor) -> Tensor:
    """short_conv with taps = a static weight + a per-token, per-head offset from dyn_input."""
    batch, seq, channels = x.shape
    kernel = static_w.shape[0]
    dyn = F.linear(dyn_input, proj_w).view(batch, seq, n_heads, kernel)
    xf = x.float()
    context = torch.cat([state, xf.transpose(1, 2)], dim=-1)
    state.copy_(context[..., -(kernel - 1) :])
    windows = context.unfold(-1, kernel, 1).flip(-1)  # [b, C, seq, K], windows[..., lag]
    windows = windows.transpose(1, 2).reshape(batch, seq, n_heads, channels // n_heads, kernel)
    taps = static_w.float().T.view(n_heads, -1, kernel) + dyn.float().unsqueeze(-2)
    out = (windows * taps).sum(-1).reshape(batch, seq, channels)
    return ((out + xf) / math.sqrt(2 * kernel + 1)).to(x.dtype)


def relative_bias(w: dict, prefix: str, x: Tensor, dist: Tensor, n_heads: int, extent: int,
                  positions: Tensor, cfg: InklingConfig, full: bool, lin=None) -> Tensor:
    """Learned bias of each (query, key) pair: d_rel query features x a table over distances."""
    batch, seq, _ = x.shape
    lin = lin or (lambda name, t: F.linear(t, w[name + ".weight"]))
    rel = lin(prefix + "linear", x).view(batch, seq, n_heads, -1)
    rel = l2_clip(rel, cfg.rel_clip, w[prefix + "norm.scale"])
    if full:
        rel = log_scale(rel, positions, cfg)
    rel_logits = (rel @ w[prefix + "proj"]).transpose(1, 2)
    index = dist.clamp(0, extent - 1).expand(batch, n_heads, -1, -1)
    bias = rel_logits.gather(-1, index)
    return bias.masked_fill((dist < 0) | (dist >= extent), 0.0)


def softcapped_swiglu(gate: Tensor, up: Tensor, cfg: InklingConfig) -> Tensor:
    g, u = gate.float(), up.float()
    return (softcap(g, cfg.gate_softcap) * torch.sigmoid(g) * softcap(u, cfg.up_softcap)).to(gate.dtype)


def moe(w: dict, prefix: str, x: Tensor, cfg: InklingConfig) -> Tensor:
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    scores = torch.sigmoid(F.linear(x.float(), w[prefix + "gate.weight"]))
    biased = scores + w[prefix + "gate.e_score_correction_bias"]
    top_idx = torch.topk(biased, cfg.top_k, dim=-1, sorted=False).indices
    top_w = scores.gather(1, top_idx)
    top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + ROUTER_EPS) * cfg.route_scale
    gate_up, down = w[prefix + "experts.gate_up_proj"], w[prefix + "experts.down_proj"]
    out = torch.zeros_like(x, dtype=torch.float32)
    for e in top_idx.unique().tolist():
        # rows ordered by (slot, token), as the reference gathers them
        slot, tok = torch.where(top_idx.T == e)
        gate, up = F.linear(x[tok], gate_up[e]).chunk(2, dim=-1)
        y = F.linear(softcapped_swiglu(gate, up, cfg), down[e]) * top_w[tok, slot, None]
        out.index_add_(0, tok, y.float())
    return out.to(x.dtype).view(shape)


class InklingModel:
    def __init__(self, cfg: InklingConfig, weights: dict[str, Tensor], max_seq_len: int = 4096):
        self.cfg = cfg
        self.max_seq_len = max_seq_len
        w = {}
        for name, t in weights.items():
            name = name.removeprefix("model.language_model.")
            if not name.startswith(("model.vision", "vision", "mtp")):
                w[name] = t
        self.w = w
        self.layer_w = []
        for layer in range(cfg.num_layers):
            prefix = f"layers.{layer}."
            lw = {k[len(prefix) :]: t for k, t in w.items() if k.startswith(prefix)}
            for k in list(lw):
                if k.endswith("conv1d.weight"):  # stored [C, 1, K]; used as [C, K]
                    lw[k] = lw[k].squeeze(1)
            self.layer_w.append(lw)
        self.dtype = w["embed_tokens.weight"].dtype
        self.device = w["embed_tokens.weight"].device
        self.cache: list[VisitCache] | None = None

    def attention(self, layer: int, q_in: Tensor, k_in: Tensor, v_in: Tensor, vc: VisitCache,
                  start: int, lin=None, bidir: bool = False) -> Tensor:
        cfg, w = self.cfg, self.layer_w[layer]
        lin = lin or (lambda name, t: F.linear(t, w[name + ".weight"]))
        sliding = cfg.sliding_layers[layer]
        n_heads, n_kv, hd = cfg.attn_shape(layer)
        batch, seq, _ = q_in.shape
        end = start + seq
        positions = torch.arange(start, end, device=q_in.device)
        q = lin("self_attn.q_proj.linear", q_in).view(batch, seq, n_heads, hd)
        q = l2_clip(q, cfg.qk_clip, w["self_attn.q_proj.norm.scale"])
        if not sliding:
            q = log_scale(q, positions, cfg)
        k = lin("self_attn.k_proj.linear", k_in)
        v = lin("self_attn.v_proj.linear", v_in)
        if sliding:
            k = short_conv(k, w["self_attn.k_proj.sconv.conv1d.weight"], vc.conv[0])
            v = short_conv(v, w["self_attn.v_proj.sconv.conv1d.weight"], vc.conv[1])
        else:
            k = dynamic_short_conv(k, k_in, w["self_attn.k_proj.sconv.static_weight"],
                                   w["self_attn.k_proj.sconv.weight_proj.weight"], n_kv, vc.conv[0])
            v = dynamic_short_conv(v, v_in, w["self_attn.v_proj.sconv.static_weight"],
                                   w["self_attn.v_proj.sconv.weight_proj.weight"], n_kv, vc.conv[1])
        k = l2_clip(k.view(batch, seq, n_kv, hd), cfg.qk_clip)
        v = rms_norm(v.view(batch, seq, n_kv, hd), None, cfg.rms_norm_eps)

        # Write this chunk into the cache, then read every key it may attend to.
        kv_start = max(0, start - cfg.sliding_window + 1) if sliding else 0
        S = vc.k.shape[2]
        if end <= S:  # slot = position
            vc.put((slice(None), slice(None), slice(start, end)), k.transpose(1, 2), v.transpose(1, 2))
            keys, values = vc.get((slice(None), slice(None), slice(kv_start, end)))
        # ring: older keys from their slots, then the chunk's; store only the chunk's last S rows
        else:
            assert sliding, f"position {end - 1} is past the cache ({S})"
            old = torch.arange(kv_start, start, device=q_in.device) % S
            old_k, old_v = vc.get((slice(None), slice(None), old))
            keys = torch.cat([old_k, k.transpose(1, 2)], dim=2)
            values = torch.cat([old_v, v.transpose(1, 2)], dim=2)
            n = min(seq, S)
            new = torch.arange(end - n, end, device=q_in.device) % S
            vc.put((slice(None), slice(None), new), k.transpose(1, 2)[:, :, seq - n :],
                   v.transpose(1, 2)[:, :, seq - n :])
        keys = keys.repeat_interleave(n_heads // n_kv, dim=1)
        values = values.repeat_interleave(n_heads // n_kv, dim=1)
        dist = positions[:, None] - torch.arange(kv_start, end, device=q_in.device)[None, :]
        # a draft block (bidir) also sees the keys after the query
        allowed = torch.ones_like(dist, dtype=torch.bool) if bidir else dist >= 0
        if sliding:
            allowed &= dist < cfg.sliding_window
        extent = cfg.sliding_window if sliding else cfg.rel_extent
        bias = relative_bias(w, "self_attn.relative_position_bias.", q_in, dist, n_heads, extent,
                             positions, cfg, full=not sliding, lin=lin)
        sinks = lin("self_attn.sink_proj", q_in).transpose(1, 2).unsqueeze(-1)

        # scores in bf16 (as the reference), softmax in fp32 with a value-less sink logit
        scores = torch.matmul(q.transpose(1, 2), keys.transpose(2, 3)) * hd**-0.5 + bias
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        probs = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
        out = torch.matmul(probs, values).transpose(1, 2).reshape(batch, seq, n_heads * hd)
        gate = torch.sigmoid(lin("self_attn.o_proj.gate_proj", q_in).float())
        out = (out.float() * gate).to(out.dtype)
        return lin("self_attn.o_proj.linear", out)

    def layer(self, layer: int, x: Tensor, blocks: Tensor, messages: Tensor | None, vc: VisitCache,
              start: int, lin=None, bidir: bool = False, moe_fn=None) -> Tensor:
        cfg, w, dtype, eps = self.cfg, self.layer_w[layer], self.dtype, self.cfg.rms_norm_eps
        msg = messages.unbind(-2) if messages is not None else None
        block_input = x

        # 1) attention input: attention over [blocks..., x] (layer 0 just uses x)
        # (sliding layers: one query and one norm for q, k and v; global layers: three)
        h = attention_residual(w["attention_input.query"], blocks, x) if layer > 0 else x.unsqueeze(-2)
        ins = []
        for i, n in enumerate("qkv"):
            hi = h[..., min(i, h.shape[-2] - 1), :]
            if msg is not None:
                hi = message_gate(w, f"{n}_message_gate", hi, msg[i], eps)
            norm = w["input_layernorm.weight"] if cfg.sliding_layers[layer] else w[f"{n}_input_layernorm.weight"]
            ins.append(rms_norm(hi, norm, eps))
        q_in, k_in, v_in = ins
        a = self.attention(layer, q_in.to(dtype), k_in.to(dtype), v_in.to(dtype), vc, start, lin, bidir)
        a = short_conv(a, w["post_attention_convolution.conv1d.weight"], vc.conv[2])

        # 2) at a block boundary the partial block is finished and a new one starts from `a`
        if layer % cfg.block_size == 0:
            blocks = torch.cat([blocks, block_input.unsqueeze(-2)], dim=-2)
            partial = a.float()
        else:
            partial = block_input.float() + a.float()

        # 3) MLP input: attention over [blocks..., partial], then MoE and post-MLP conv
        h = attention_residual(w["mlp_input.query"], blocks, partial)[..., 0, :]
        if msg is not None:
            h = message_gate(w, "mlp_message_gate", h, msg[3], eps)
        h = rms_norm(h, w["post_attention_layernorm.weight"], eps).to(dtype)
        h = moe(w, "mlp.", h, cfg) if moe_fn is None else moe_fn(layer, h)
        h = short_conv(h, w["post_mlp_convolution.conv1d.weight"], vc.conv[3])
        return (partial + h).to(dtype)

    @torch.no_grad()
    def forward(self, input_ids: Tensor, start: int, trace: list | None = None, last_only: bool = False) -> Tensor:
        cfg, w = self.cfg, self.w
        assert self.cache is not None and start + input_ids.shape[1] <= max(c.k.shape[2] for c in self.cache)
        x = F.embedding(input_ids, w["embed_tokens.weight"])
        x = rms_norm(x, w["embed_tokens.embed_norm.weight"], cfg.rms_norm_eps)
        blocks = x.new_zeros(*x.shape[:-1], 0, x.shape[-1])
        visits = iter(self.cache)

        def run(layer, x, blocks, messages=None):
            out = self.layer(layer, x, blocks, messages, next(visits), start)
            if trace is not None:
                trace.append(out)
            if layer % cfg.block_size == 0:  # x was a finished block
                blocks = torch.cat([blocks, x.unsqueeze(-2)], dim=-2)
            return out, blocks

        for layer in range(cfg.loop_start):
            x, blocks = run(layer, x, blocks)
        loop_x, loop_blocks = x, blocks
        for p in range(cfg.n_passes):
            if p > 0:  # messages come from the previous pass's blocks and its final partial block
                prev_blocks, prev_x = blocks[..., loop_blocks.shape[-2] + 1 :, :], x
            x, blocks = loop_x, loop_blocks
            for j, layer in enumerate(cfg.core_layers):
                messages = None
                if p > 0:
                    messages = attention_residual(w["message_input.query"][j], prev_blocks, prev_x)
                x, blocks = run(layer, x, blocks, messages)
        for layer in range(cfg.loop_end, cfg.num_layers):
            x, blocks = run(layer, x, blocks)
        if last_only:
            blocks, x = blocks[:, -1:], x[:, -1:]
        h = attention_residual(w["final_input.query"], blocks, x)[..., 0, :]
        h = rms_norm(h, w["norm.weight"], cfg.rms_norm_eps).to(self.dtype)
        return softcap(F.linear(h, w["lm_head.weight"]).float(), cfg.logit_softcap)

    def prefill(self, input_ids: Tensor, max_seq_len: int | None = None, trace: list | None = None) -> Tensor:
        self.cache = allocate_cache(self.cfg, input_ids.shape[0], max_seq_len or self.max_seq_len,
                                    self.device, self.dtype)
        return self.forward(input_ids, 0, trace)

    def decode(self, token_ids: Tensor, pos: int, trace: list | None = None) -> Tensor:
        return self.forward(token_ids, pos, trace)[:, -1]

    def generate(self, prompt_ids: Tensor, n: int) -> Tensor:
        seq = prompt_ids.shape[1]
        token = self.prefill(prompt_ids, max(self.max_seq_len, seq + n))[:, -1].argmax(-1, keepdim=True)
        out = [token]
        for i in range(n - 1):
            token = self.decode(token, seq + i).argmax(-1, keepdim=True)
            out.append(token)
        return torch.cat(out, dim=1)
