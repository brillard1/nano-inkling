"""The fast forward pass of Inkling 2 Mini, written once and shared by every generation path.

`Inkling.forward_layers` walks the 48 layer visits: the prelude, three passes of the looped core (passes 2 and 3 receive
messages from the pass before), and the coda. `Inkling.visit` is one layer visit:

  1. attention input: depth attention over the finished blocks and the partial block, then RMSNorm
     (in loop passes 2 and 3, message gates first blend in the previous pass's state);
  2. self-attention: projections, short convs, the K/V cache write, attention, output gate, o_proj;
  3. post-attention short conv, added to the partial block (every 6 layers a new block starts);
  4. MoE input (depth attention again), the MoE, post-MoE short conv + residual.

Two kinds of step supply the kernels for these stages:

  RowStep    every row is one token at its own position: a decode step, a speculative verify block, the SoloSpec
             draft block. GEMV-style kernels; captured as a CUDA graph.
  ChunkStep  B sequences x T prompt tokens (prefill): cuBLAS GEMMs, flash-style attention, grouped MoE.

`Ops` switches each kernel off; with all switches off RowStep computes reference.py's math in plain PyTorch.
"""

import itertools
from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from nano_inkling.config import InklingConfig
from nano_inkling.kernels import attention, fused_ops, gemv, glue, prefill_ops
from nano_inkling.kernels import moe as moe_kernels
from nano_inkling.kernels.prefill_attention import prefill_attention
from nano_inkling.reference import (
    CONV_ATTN, CONV_K, CONV_MLP, CONV_V, ROUTER_EPS, InklingModel, VisitCache, attention_residual,
    dynamic_short_conv, l2_clip, log_scale, message_gate, rms_norm, short_conv, softcapped_swiglu)
from nano_inkling.weights import E2M1_VALUES, NVFP4Weight, dequant_mxfp8


NVFP4_GROUP = 16  # NVFP4: one e4m3 scale per 16 values


class PackedExperts:
    def __init__(self, w):
        self.w = w
        self.nvfp4 = isinstance(w, NVFP4Weight)
        tensor = w.packed if self.nvfp4 else w.data
        self.device = tensor.device
        self.lut = E2M1_VALUES.to(self.device)

    def gather(self, idx: Tensor) -> Tensor:
        w = self.w
        if not self.nvfp4:
            return dequant_mxfp8(w.data[idx], w.block_scale[idx])
        packed, block_scale = w.rowmajor(idx)
        codes = packed.int()  # [n, N, K/2], two codes per byte
        vals = self.lut[torch.stack((codes & 15, codes >> 4), -1)]  # low nibble first
        vals = vals.view(*codes.shape[:-1], -1, NVFP4_GROUP) * block_scale.float()[..., None]
        vals = vals * w.global_scale[idx].float()[:, None, None, None]
        return vals.flatten(-2).to(torch.bfloat16)

    def __getitem__(self, e: int) -> Tensor:
        return self.gather(torch.tensor([e], device=self.device))[0]


def route_torch(x: Tensor, router: Tensor, router_bias: Tensor, cfg: InklingConfig) -> tuple[Tensor, Tensor]:
    scores = torch.sigmoid(F.linear(x.float(), router))
    idx = torch.topk(scores + router_bias, cfg.top_k, dim=-1, sorted=False).indices
    top_w = scores.gather(1, idx)
    top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + ROUTER_EPS) * cfg.route_scale
    idx, order = idx.sort(-1)  # experts summed in ascending order, as reference.moe
    return idx, top_w.gather(1, order)


def experts_torch(x: Tensor, idx: Tensor, top_w: Tensor, gate_up: PackedExperts,
                  down: PackedExperts, cfg: InklingConfig) -> Tensor:
    out = torch.zeros_like(x, dtype=torch.float32)
    for k in range(idx.shape[1]):
        gate, up = torch.bmm(gate_up.gather(idx[:, k]), x.unsqueeze(-1))[..., 0].chunk(2, dim=-1)
        y = torch.bmm(down.gather(idx[:, k]), softcapped_swiglu(gate, up, cfg).unsqueeze(-1))[..., 0]
        out += y * top_w[:, k, None]
    return out.to(x.dtype)


# A multiple of every prefill_attention BLOCK_N: key tiles (and sums) match a plain cache exactly.
STAGE_ALIGN = 256


class RingStaging:
    """Attention for a prefill chunk whose window does not fit a sliding visit's ring of S slots.

    The chunk attends over a linear staging buffer: the old keys it can see (copied out of the ring), then its own keys.
    Afterwards the last S positions are stored back into the ring.
    """

    def __init__(self, start: int, T: int, window: int, S: int, n_valid: Tensor | None, device):
        base = max(0, start - window + 1) // STAGE_ALIGN * STAGE_ALIGN
        self.offset = start - base  # buffer row of position `start`
        self.old_slots = torch.arange(base, start, device=device) % S
        if n_valid is None:
            n = min(T, S)
            self.rows = torch.arange(self.offset + T - n, self.offset + T, device=device)
            self.slots = torch.arange(start + T - n, start + T, device=device) % S
        else:
            # A padded chunk (only the first n_valid tokens are real): slot s gets position end - S + ((s - end) mod S);
            # negative positions are never read and take row 0.
            end = n_valid.long()
            slot = torch.arange(S, device=device)
            self.rows = (end - S + (slot - end) % S).clamp(min=0) + self.offset
            self.slots = slot

    def stage(self, cache: Tensor, T: int) -> Tensor:
        buf = torch.empty(*cache.shape[:2], self.offset + T, cache.shape[3], device=cache.device, dtype=cache.dtype)
        buf[:, :, : self.offset] = cache.index_select(2, self.old_slots)
        return buf

    def store(self, cache: Tensor, buf: Tensor) -> None:
        cache.index_copy_(2, self.slots, buf.index_select(2, self.rows))


@dataclass(frozen=True)
class Ops:
    graphs: bool = True  # replay decode steps as CUDA graphs
    fused_small_ops: bool = True  # Triton kernels for norms, depth attention, message gates, convs
    gemv: bool = True  # Triton GEMV for the dense weights (cuBLAS above a crossover, see below)
    moe_kernel: bool = True  # MoE kernels on the packed NVFP4 / MXFP8 experts
    attn_kernel: bool = True  # split-K decode attention kernel
    compile: bool = False  # torch.compile the step: a baseline, not part of "all on"
    fast_prefill: bool = False  # chunked prefill on the kernels; False runs reference.py's forward
    dense_cublas: bool = True  # with gemv: cuBLAS above a per-shape crossover number of rows
    # opt-in, needs gemv: FP8 attention projections and lm_head (changes the model)
    fp8_dense: bool = False

    @classmethod
    def all_off(cls) -> "Ops":
        return cls(False, False, False, False, False)


# The six projections of a layer's normed input, fused into one matrix with rows in this order.
PROJECTIONS = (
    "self_attn.q_proj.linear.weight",
    "self_attn.relative_position_bias.linear.weight",
    "self_attn.sink_proj.weight",
    "self_attn.o_proj.gate_proj.weight",
    "self_attn.k_proj.linear.weight",
    "self_attn.v_proj.linear.weight",
)
# The weights Ops.fp8_dense stores in FP8.
FP8_DENSE_RE = (
    r"(layers\.\d+\.self_attn\.(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj\.linear"
    r"|o_proj\.gate_proj|relative_position_bias\.linear|sink_proj)\.weight|lm_head\.weight)$"
)

# Streams of a layer input: the attention's q, k, v inputs, and the MoE input.
QKV_STREAMS, MLP_STREAMS = slice(0, 3), slice(3, 4)
# Rows per copy when FP8 weights are dequantized into their bf16 copies.
DEQUANT_ROWS = 16384
# Row counts timed for the GEMV / cuBLAS crossover; a GEMV more than 25 % slower stops the search.
CROSSOVER_ROWS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
CROSSOVER_SLOWDOWN = 1.25


def free_storage(t: Tensor) -> None:
    try:
        t.untyped_storage().resize_(0)
    except RuntimeError:
        assert t.device.type == "cpu"


@dataclass
class DenseWeights:
    fused: object
    out: object
    sizes: list[int]
    kv: Tensor | None = None  # the k and v rows as one bf16 matrix, for gemv_pair

    def __post_init__(self):
        ends = list(itertools.accumulate(self.sizes))
        self.q_group = self.fused[: ends[3]]  # q, rel, sink and o-gate share one input
        self.k = self.fused[ends[3] : ends[4]]
        self.v = self.fused[ends[4] : ends[5]]


class LayerWeights:
    """One layer's weights, named for the forward pass (`raw`: the checkpoint's dict)."""

    def __init__(self, layer: int, w: dict, cfg: InklingConfig):
        self.index, self.raw, self.sliding = layer, w, cfg.sliding_layers[layer]
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.attn_shape(layer)
        self.starts_block = layer % cfg.block_size == 0  # this layer's input is a finished attention-residual block
        self.blocks_before = cfg.blocks_before(layer)  # finished blocks this layer attends over
        # [Q, D] RMSNorm gains of the q, k, v inputs and depth-attention queries of the attention input (Q = 1 or 3);
        # layer 0 has no blocks to attend over: its gains stand in for the (unused) query
        if self.sliding:
            self.attn_norm = w["input_layernorm.weight"].view(1, -1)
        else:
            self.attn_norm = torch.stack([w[f"{s}_input_layernorm.weight"] for s in "qkv"])
        self.attn_query = w["attention_input.query"].view(-1, cfg.hidden_size) if layer > 0 else self.attn_norm
        self.q_scale = w["self_attn.q_proj.norm.scale"]
        self.rel_scale = w["self_attn.relative_position_bias.norm.scale"]
        extent = cfg.sliding_window if self.sliding else cfg.rel_extent
        self.rel_proj = w["self_attn.relative_position_bias.proj"][:, :extent]  # [d_rel, extent]
        conv = "conv1d.weight" if self.sliding else "static_weight"
        self.k_conv, self.v_conv = w[f"self_attn.k_proj.sconv.{conv}"], w[f"self_attn.v_proj.sconv.{conv}"]
        # global layers: the dynamic conv taps
        self.k_dyn_proj = w.get("self_attn.k_proj.sconv.weight_proj.weight")
        self.v_dyn_proj = w.get("self_attn.v_proj.sconv.weight_proj.weight")
        self.post_attn_conv = w["post_attention_convolution.conv1d.weight"]
        self.post_mlp_conv = w["post_mlp_convolution.conv1d.weight"]
        self.mlp_query = w["mlp_input.query"].view(1, -1)  # [1, D]
        self.mlp_norm = w["post_attention_layernorm.weight"].view(1, -1)
        self.router, self.router_bias = w["mlp.gate.weight"], w["mlp.gate.e_score_correction_bias"]
        # PackedExperts, or a host-experts stand-in
        self.gate_up, self.down = w["mlp.experts.gate_up_proj"], w["mlp.experts.down_proj"]


class LayerMessages(NamedTuple):
    """Messages from the previous loop pass to one core layer: [N, 4, D] fp32 for its q, k, v and MoE inputs, and the
    message half of the gates' down projection [N, 4, R] (None on the PyTorch path)."""

    core_index: int
    values: Tensor
    down: Tensor | None


class Inkling:
    def __init__(self, cfg: InklingConfig, reference: InklingModel, max_seq_len: int, device,
                 offload=None, host_dense: bool = False):
        self.cfg, self.max_seq_len, self.device = cfg, max_seq_len, device
        self.offload = offload
        self.host_dense = host_dense  # the bf16 projections stay in host memory (offload + FP8)
        w = reference.w
        self.layers = [LayerWeights(i, lw, cfg) for i, lw in enumerate(reference.layer_w)]
        self.embed_tokens = w["embed_tokens.weight"]
        self.embed_norm = w["embed_tokens.embed_norm.weight"].view(1, -1)
        self.final_query = w["final_input.query"].view(1, -1)
        self.final_norm = w["norm.weight"].view(1, -1)
        self.message_query = w["message_input.query"]
        self.lm_head = w["lm_head.weight"]
        self.vocab_size = self.lm_head.shape[0]
        self.dense_bf16 = self._fuse_projections(reference)
        self.dense = self.dense_bf16
        self.fp8, self.fp8_lm_head, self.bf16_backup = None, None, None
        self.msg_w = None
        if cfg.n_passes > 1:
            self.msg_w = fused_ops.stack_message_weights(reference.layer_w, cfg.loop_start, cfg.loop_end)
        self.ops = Ops()
        self.dense_crossover: dict = {}
        self.dense_force: str | None = None  # "gemv" | "cublas": skip the crossover (tests)

    def _fuse_projections(self, reference: InklingModel) -> list[DenseWeights]:
        out = []
        for layer, lw in enumerate(reference.layer_w):
            weights = [lw[name] for name in PROJECTIONS]
            fused = torch.cat(weights).contiguous()
            if not self.host_dense:
                fused = fused.to(self.device)
            sizes = [t.shape[0] for t in weights]
            ends = list(itertools.accumulate(sizes))
            for name, a, b in zip(PROJECTIONS, [0] + ends[:-1], ends):
                lw[name] = fused[a:b]
                reference.w[f"layers.{layer}.{name}"] = lw[name]
            out.append(DenseWeights(fused, lw["self_attn.o_proj.linear.weight"], sizes, kv=fused[ends[3] : ends[5]]))
        torch.cuda.empty_cache()
        return out

    @property
    def bf16_freed(self) -> bool:
        return self.fp8 is not None and self.offload is not None

    def dense_bf16_weight(self, layer: int, name: str) -> Tensor:
        if self.bf16_freed:
            return getattr(self.fp8[layer], name).dequantize(torch.bfloat16)
        return getattr(self.dense_bf16[layer], name)

    def set_fp8(self, on: bool) -> None:
        """Quantize the dense weights to FP8 (one scale per row), or restore bf16.

        Without host experts the bf16 copies are overwritten with the dequantized values, so every path computes with
        the same weights; with host experts they are freed instead (never both on the GPU).
        """
        if on == (self.fp8 is not None):
            return
        freeing = self.offload is not None
        mats = [(P, name) for P in self.dense_bf16 for name in ("fused", "out")] + [(self, "lm_head")]
        if on:
            self.bf16_backup = None if freeing else [getattr(o, k).cpu() for o, k in mats]
            quantized = []
            for o, k in mats:
                quantized.append(gemv.Fp8Weight.quantize(getattr(o, k), self.device))
                if freeing:
                    free_storage(getattr(o, k))
            if not freeing:
                for (o, k), w8 in zip(mats, quantized):
                    t = getattr(o, k)  # in place: the views in the weight dicts see the update
                    for a in range(0, t.shape[0], DEQUANT_ROWS):
                        t[a : a + DEQUANT_ROWS].copy_(w8[a : a + DEQUANT_ROWS].dequantize(torch.bfloat16))
            it = iter(quantized)
            self.fp8 = [DenseWeights(next(it), next(it), P.sizes) for P in self.dense_bf16]
            self.fp8_lm_head = next(it)
            self.dense = self.fp8
        else:
            for (o, k), w in zip(mats, self.bf16_backup):
                getattr(o, k).copy_(w)
            self.fp8 = self.bf16_backup = self.fp8_lm_head = None
            self.dense = self.dense_bf16
        torch.cuda.empty_cache()

    def free_bf16(self) -> None:
        for P in self.dense_bf16:
            free_storage(P.fused)
            free_storage(P.out)
        free_storage(self.lm_head)
        torch.cuda.empty_cache()

    def use_gemv(self, x: Tensor, w, force_gemv: bool = False) -> bool:
        if not self.ops.gemv:
            return False
        if not isinstance(w, Tensor) or not self.ops.dense_cublas:
            return True
        force = "gemv" if force_gemv else self.dense_force
        if force is not None:
            return force == "gemv"
        rows = x.numel() // x.shape[-1]
        return rows <= self.dense_crossover.get(tuple(w.shape), 0)

    def linear(self, x: Tensor, w, out_dtype=None, defer: bool = False, force_gemv: bool = False) -> Tensor:
        if self.use_gemv(x, w, force_gemv):
            return gemv.linear(x, w, out_dtype=out_dtype, defer_reduce=defer)
        y = F.linear(x, w)
        return y.to(out_dtype) if out_dtype is not None else y

    @torch.no_grad()
    def tune_dense_crossover(self, max_rows: int, reps: int = 20) -> dict:
        """Per dense weight shape, the largest row count at which the GEMV kernel beats cuBLAS.

        Timed from a CUDA graph with a cold L2 cache (flushed before every call, flush time subtracted).
        """
        if self.device.type != "cuda" or self.host_dense:
            return {}
        shapes = {}
        for P in self.dense_bf16:
            for w in (P.fused, P.q_group, P.k, P.v, P.out):
                shapes[tuple(w.shape)] = w
        shapes[tuple(self.lm_head.shape)] = self.lm_head
        row_counts = [m for m in CROSSOVER_ROWS if m <= max_rows]
        l2_bytes = torch.cuda.get_device_properties(self.device).L2_cache_size
        scratch = torch.empty(2 * l2_bytes // 4, device=self.device, dtype=torch.int32)

        def graph_ms(fn) -> float:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
                fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(reps):
                    fn()
            graph.replay()
            torch.cuda.synchronize()
            times = []
            for _ in range(3):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) / reps)
            del graph
            return sorted(times)[1]

        flush_ms = graph_ms(scratch.zero_)

        def cold_ms(fn) -> float:
            return graph_ms(lambda: (scratch.zero_(), fn())) - flush_ms

        crossover = {}
        for shape, w in shapes.items():
            best = 0
            for m in row_counts:
                x = torch.randn(m, shape[1], device=self.device, dtype=torch.bfloat16)
                t_gemv, t_cublas = cold_ms(lambda: gemv.gemv(x, w)), cold_ms(lambda: F.linear(x, w))
                if t_gemv > CROSSOVER_SLOWDOWN * t_cublas and m > 8:
                    break
                best = m
            crossover[shape] = best
        scratch = None  # the closures above hold it; release it before emptying the cache
        torch.cuda.empty_cache()
        return crossover

    def forward_layers(self, step, ids: Tensor) -> Tensor:
        """Token ids -> embeddings -> every layer visit -> the final partial block [N, D].

        (Embedding here, not in the caller, lets the embeddings be freed after the first visit.)
        """
        cfg = self.cfg
        x = self.embed(step, ids)
        for layer in range(cfg.loop_start):
            x = self.visit(step, cfg.visit_index(layer), layer, x)
        loop_input = x
        # Messages read the previous pass's own blocks: its finished first block and its final partial block. (Block 1,
        # the prelude's output, is the same in every pass.)
        bank = slice(cfg.blocks_before(cfg.loop_start) + 1, cfg.blocks_before(cfg.loop_end))
        for p in range(1, cfg.n_passes + 1):
            if p > 1:
                step.prepare_messages(self, step.blocks[:, bank], x)
            x = loop_input
            for layer in cfg.core_layers:
                index = cfg.visit_index(layer, p)
                if p == 1:
                    x = self.visit(step, index, layer, x)
                else:
                    msg = step.layer_messages(self, layer - cfg.loop_start)
                    x = self.visit(step, index, layer, x, msg)
                    del msg  # free this layer's messages before the next layer computes its own
        for layer in range(cfg.loop_end, cfg.num_layers):
            x = self.visit(step, cfg.visit_index(layer), layer, x)
        return x

    def visit(self, step, index: int, layer: int, x: Tensor, msg: LayerMessages | None = None) -> Tensor:
        w = self.layers[layer]
        step.save_feature(index, x)
        blocks = step.blocks[:, : w.blocks_before] if w.blocks_before else None
        attn_in = self._layer_input(step, w, msg, QKV_STREAMS, w.attn_query, blocks, x, w.attn_norm)
        attn = step.self_attention(self, w, index, attn_in)
        if w.starts_block:
            step.blocks[:, w.blocks_before].copy_(x)
        residual = None if w.starts_block else x
        partial = step.conv_residual(index, CONV_ATTN, attn, w.post_attn_conv, residual, torch.float32)
        blocks = step.blocks[:, : w.blocks_before + w.starts_block]
        mlp_in = self._layer_input(step, w, msg, MLP_STREAMS, w.mlp_query, blocks, partial, w.mlp_norm)
        out = step.moe(self, w, mlp_in[:, 0])
        out = step.conv_residual(index, CONV_MLP, out, w.post_mlp_conv, partial, torch.bfloat16)
        step.end_visit()
        return out

    def _layer_input(self, step, w: LayerWeights, msg, streams: slice, query, blocks, x, gain) -> Tensor:
        if msg is None:
            return step.attn_residual(self, query, blocks, x, gain)
        return step.message_gated(self, w, msg, streams, query, blocks, x, gain)

    def embed(self, step, ids: Tensor) -> Tensor:
        x = step.embedding(self, ids)
        return step.attn_residual(self, self.embed_norm, None, x, self.embed_norm)[:, 0]

    def final_hidden(self, step, x: Tensor, blocks: Tensor) -> Tensor:
        return step.attn_residual(self, self.final_query, blocks, x, self.final_norm)[:, 0]


@dataclass
class RowContext:
    """What a row step reads and writes besides the model weights.

    Plain decoding uses the engine's caches; a speculative verify block (speculative.py) and the SoloSpec draft pass
    (solospec.py) run the same step over their own views of them.
    """

    cache: list[VisitCache]
    blocks: Tensor  # [rows, n_blocks, D] bf16: the finished attention-residual blocks
    dense: list[DenseWeights] | None = None  # None: the model's (bf16 or FP8)
    force_gemv: bool = False  # always the GEMV kernel for bf16 dense weights
    # rows are one sequence's positions: verify_attention over this span
    verify_span: int | None = None
    split_rows: int | None = None  # choose the attention's key splits as for this many rows
    # [rows] int32: row m attends to keys up to kv_ends[m] (bidirectional)
    kv_ends: Tensor | None = None
    moe_path: str | None = None  # MoE kernel path (None: the kernel's choice for the row count)
    moe_fn: Callable | None = None  # replaces the MoE: fn(layer, x)
    features: Tensor | None = None  # [rows, n_features, D]: inputs of the visits in feature_visits
    # {visit index: feature column}; len(plan) = the final hidden state
    feature_visits: dict | None = None


class RowStep:
    def __init__(self, model: Inkling, ctx: RowContext, pos: Tensor):
        self.ctx, self.cfg, self.ops = ctx, model.cfg, model.ops
        self.n_rows = pos.shape[0]
        self.pos = pos
        self.seq_lens = (pos + 1).int()
        self.blocks = ctx.blocks[: self.n_rows]
        self.dense = ctx.dense or model.dense
        # GEMV / MoE partial sums are added up inside the conv kernels
        self.defer = self.ops.fused_small_ops

    def save_feature(self, index: int, x: Tensor) -> None:
        if self.ctx.feature_visits is not None and index in self.ctx.feature_visits:
            self.ctx.features[: self.n_rows, self.ctx.feature_visits[index]].copy_(x)

    def end_visit(self) -> None:
        pass

    def embedding(self, model: Inkling, ids: Tensor) -> Tensor:
        host = model.offload
        if host is not None and host.embed_host is not None:
            return host.decode_embedding(self.n_rows)
        return F.embedding(ids, model.embed_tokens)

    def attn_residual(self, model, query: Tensor, blocks: Tensor | None, x: Tensor, gain: Tensor) -> Tensor:
        eps = self.cfg.rms_norm_eps
        if self.ops.fused_small_ops:
            return fused_ops.attn_residual_fused(query, blocks, x, gain, eps)
        if blocks is None or blocks.shape[1] == 0:
            h = x.unsqueeze(1).expand(-1, gain.shape[0], -1)
        else:
            h = attention_residual(query, blocks.unsqueeze(1), x.unsqueeze(1))[:, 0]
        normed = [rms_norm(h[:, i], gain[i], eps) for i in range(gain.shape[0])]
        return torch.stack(normed, 1).to(torch.bfloat16)

    def prepare_messages(self, model: Inkling, bank: Tensor, prev: Tensor) -> None:
        q, eps = model.message_query, self.cfg.rms_norm_eps
        if self.ops.fused_small_ops and bank.shape[1] > 0:
            self.messages = fused_ops.message_prepare_fused(q, bank, prev, model.msg_w["down"], eps)
            return
        # (the fused kernel treats an empty bank as "message = partial"; reference.py normalises it)
        msg = torch.stack([attention_residual(q[j], bank.unsqueeze(1), prev.unsqueeze(1))[:, 0]
                           for j in range(q.shape[0])], 1)
        down = None
        if self.ops.fused_small_ops:
            D = msg.shape[-1]
            normed = rms_norm(msg, None, eps).to(torch.bfloat16).float()
            down = torch.einsum("jsrd,mjsd->mjsr", model.msg_w["down"][..., D:].float(), normed)
        self.messages = (msg, down)

    def layer_messages(self, model: Inkling, j: int) -> LayerMessages:
        msg, down = self.messages
        return LayerMessages(j, msg[:, j], None if down is None else down[:, j])

    def message_gated(self, model, w: LayerWeights, msg: LayerMessages, streams: slice, query,
                      blocks, x, gain) -> Tensor:
        eps, j = self.cfg.rms_norm_eps, msg.core_index
        n_streams = streams.stop - streams.start
        gain = gain.expand(n_streams, -1) if gain.shape[0] == 1 else gain
        if self.ops.fused_small_ops:
            W = model.msg_w
            return fused_ops.message_gate_fused(
                query, blocks, x, msg.values[:, streams], msg.down[:, streams],
                W["down"][j, streams], W["forget"][j, streams], W["message"][j, streams], gain, eps)
        h = attention_residual(query, blocks.unsqueeze(1), x.unsqueeze(1))[:, 0]
        names = ["q", "k", "v", "mlp"][streams]
        gated = [message_gate(w.raw, f"{name}_message_gate", h[:, min(i, h.shape[1] - 1)],
                              msg.values[:, streams.start + i], eps) for i, name in enumerate(names)]
        outs = [rms_norm(g, gain[i], eps) for i, g in enumerate(gated)]
        return torch.stack(outs, 1).to(torch.bfloat16)

    def self_attention(self, model: Inkling, w: LayerWeights, index: int, h: Tensor) -> Tensor:
        vc, P = self.ctx.cache[index], self.dense[w.index]
        q_in, k_in, v_in = h[:, 0], h[:, 1 % h.shape[1]], h[:, 2 % h.shape[1]]
        if h.shape[1] == 1:  # one input for all six projections: one GEMV
            outs = self._project(model, q_in, P.fused, P.sizes)
        else:
            outs = self._project(model, q_in, P.q_group, P.sizes[:4])
            if self.ops.fused_small_ops and P.kv is not None and self._use_gemv(model, k_in, P.k):
                outs += list(gemv.gemv_pair(k_in, v_in, P.kv, defer_reduce=self.defer))
            else:
                outs += [self._linear(model, k_in, P.k), self._linear(model, v_in, P.v)]
        q, rel, sinks, gate, k, v = outs
        q, rel = self._qk_post(w, vc, q, k, v, rel, k_in, v_in)
        attn, gated = self._attention(model, w, vc, q, rel, sinks, gate)
        if not gated:
            if self.ops.fused_small_ops:
                attn = glue.sigmoid_gate(attn, gate)
            else:  # bf16(attn * sigmoid(gate)) computed in fp32
                attn = (attn.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        return self._linear(model, attn, P.out)

    def _use_gemv(self, model: Inkling, x: Tensor, w) -> bool:
        return model.use_gemv(x, w, self.ctx.force_gemv)

    def _linear(self, model: Inkling, x: Tensor, w) -> Tensor:
        return model.linear(x, w, defer=self.defer, force_gemv=self.ctx.force_gemv)

    def _project(self, model: Inkling, x: Tensor, w, sizes: list[int]) -> list[Tensor]:
        if self._use_gemv(model, x, w):
            return list(torch.split(gemv.linear(x, w), sizes, dim=-1))
        if self.ops.gemv:
            return list(torch.split(F.linear(x, w), sizes, dim=-1))
        # plain Python: no CPU tensor inside a compiled step
        ends = list(itertools.accumulate(sizes))
        return [F.linear(x, w[a:b]) for a, b in zip([0] + ends[:-1], ends)]

    def _conv_state(self, vc: VisitCache, which: int) -> tuple[Tensor, Tensor | None]:
        if vc.seq_conv is not None:
            return vc.seq_conv[which], vc.conv[which][: self.n_rows]
        return vc.conv[which][: self.n_rows], None

    def _conv_rows(self, vc: VisitCache, which: int, x: Tensor) -> Tensor:
        state, state_out = self._conv_state(vc, which)
        if state_out is None:
            return state
        return glue.block_conv_states(state, x, state_out)

    def _qk_post(self, w: LayerWeights, vc: VisitCache, q, k, v, rel, k_in, v_in) -> tuple[Tensor, Tensor]:
        cfg, M = self.cfg, self.n_rows
        full = not w.sliding
        if self.ops.fused_small_ops:
            (ks, ks_out), (vs, vs_out) = self._conv_state(vc, CONV_K), self._conv_state(vc, CONV_V)
            k_scale, v_scale = (None, None) if vc.k_scale is None else (vc.k_scale[:M], vc.v_scale[:M])
            return fused_ops.qk_post_fused(
                q, k, v, self.pos, w.q_scale, w.k_conv, w.v_conv, ks, vs, vc.k[:M], vc.v[:M], k_state_out=ks_out,
                v_state_out=vs_out, full=full, k_dyn_in=k_in, v_dyn_in=v_in, k_dyn_proj=w.k_dyn_proj,
                v_dyn_proj=w.v_dyn_proj, rel=rel, rel_scale=w.rel_scale, qk_clip=cfg.qk_clip, rel_clip=cfg.rel_clip,
                eps=cfg.rms_norm_eps, log_alpha=cfg.log_scaling_alpha, log_floor=float(cfg.log_scaling_n_floor),
                n_heads=w.n_heads, n_kv_heads=w.n_kv_heads, head_dim=w.head_dim, k_scale=k_scale, v_scale=v_scale)
        H, KV, hd = w.n_heads, w.n_kv_heads, w.head_dim
        k_state, v_state = self._conv_rows(vc, CONV_K, k), self._conv_rows(vc, CONV_V, v)
        qh = l2_clip(q.view(1, M, H, hd), cfg.qk_clip, w.q_scale)
        r = l2_clip(rel.view(1, M, H, -1), cfg.rel_clip, w.rel_scale)
        if full:
            qh, r = log_scale(qh, self.pos, cfg), log_scale(r, self.pos, cfg)
            kc = dynamic_short_conv(k.unsqueeze(1), k_in.unsqueeze(1), w.k_conv, w.k_dyn_proj, KV, k_state)
            vcv = dynamic_short_conv(v.unsqueeze(1), v_in.unsqueeze(1), w.v_conv, w.v_dyn_proj, KV, v_state)
        else:
            kc = short_conv(k.unsqueeze(1), w.k_conv, k_state)
            vcv = short_conv(v.unsqueeze(1), w.v_conv, v_state)
        kc = l2_clip(kc.view(M, KV, hd), cfg.qk_clip)
        vcv = rms_norm(vcv.view(M, KV, hd), None, cfg.rms_norm_eps)
        rows = torch.arange(M, device=q.device)
        slot = self.pos % vc.k.shape[2]
        vc.put((rows, slice(None), slot), kc, vcv)  # index_put: no host sync
        return qh[0], r[0]

    def _attention(self, model: Inkling, w: LayerWeights, vc: VisitCache, q, rel, sinks, gate) -> tuple[Tensor, bool]:
        ctx, M = self.ctx, self.n_rows
        window = None if not w.sliding else self.cfg.sliding_window
        k_cache, v_cache = vc.k[:M], vc.v[:M]
        scales = {} if vc.k_scale is None else dict(k_scale=vc.k_scale[:M], v_scale=vc.v_scale[:M])
        if not self.ops.attn_kernel:
            out = self._attention_torch(q, *vc.get(slice(0, M)), rel, w.rel_proj, sinks, window)
            return out.reshape(M, -1), False
        fuse_gate = self.ops.fused_small_ops and q.dtype == torch.bfloat16
        gate_arg = gate.reshape(M, -1) if fuse_gate else None
        if ctx.verify_span is not None:  # every row reads row 0's cache
            splits = attention.verify_num_chunks(model.max_seq_len, window)
            out = attention.verify_attention(q, k_cache[0], v_cache[0], self.seq_lens, rel, w.rel_proj, sinks, window,
                                             splits, span=ctx.verify_span, gate=gate_arg,
                                             **{k: t[0] for k, t in scales.items()})
        else:
            splits = attention.choose_num_splits(ctx.split_rows or M, w.n_kv_heads,
                                                 window or model.max_seq_len, model.device)
            out = attention.decode_attention(q, k_cache, v_cache, self.seq_lens, rel, w.rel_proj, sinks, window, splits,
                                             kv_ends=ctx.kv_ends, gate=gate_arg, **scales)
        return out.reshape(M, -1), fuse_gate

    def _attention_torch(self, q, k_cache, v_cache, rel, rel_proj, sinks, window):
        M, H, hd = q.shape
        KV, S = k_cache.shape[1], k_cache.shape[2]
        extent = rel_proj.shape[1]
        kv_ends, pos = self.ctx.kv_ends, self.pos
        # the position held by each slot (negative = never written)
        last = pos if kv_ends is None else kv_ends - 1
        keys = last[:, None] - (last[:, None] - torch.arange(S, device=q.device)[None, :]) % S
        dist = pos[:, None] - keys
        allowed = (keys >= 0) if kv_ends is not None else (keys >= 0) & (dist >= 0)
        if window:
            allowed &= dist < window
        table = rel.unsqueeze(2) @ rel_proj
        bias = table[:, :, 0].gather(-1, dist.clamp(0, extent - 1)[:, None, :].expand(M, H, S))
        bias = bias.masked_fill(((dist < 0) | (dist >= extent))[:, None, :], 0.0)
        # GQA without copying K/V: the H query heads as KV groups of H / KV
        scores = (q.view(M, KV, H // KV, hd) @ k_cache.transpose(2, 3)).view(M, H, S)
        scores = scores * hd**-0.5 + bias
        scores = scores.masked_fill(~allowed[:, None, :], torch.finfo(scores.dtype).min)
        probs = F.softmax(torch.cat([scores, sinks.unsqueeze(-1)], -1).float(), -1)
        probs = probs[..., :-1].to(q.dtype)
        return (probs.view(M, KV, H // KV, S) @ v_cache).view(M, H, hd)

    def conv_residual(self, index: int, which: int, x, conv_w: Tensor, residual: Tensor | None,
                      out_dtype: torch.dtype) -> Tensor:
        vc = self.ctx.cache[index]
        if self.ops.fused_small_ops:
            state, state_out = self._conv_state(vc, which)
            return fused_ops.conv_residual_fused(x, conv_w, state, residual, out_dtype=out_dtype, state_out=state_out)
        y = short_conv(x.unsqueeze(1), conv_w, self._conv_rows(vc, which, x))[:, 0]
        out = y.float() if residual is None else residual.float() + y.float()
        return out.to(out_dtype)

    def moe(self, model: Inkling, w: LayerWeights, x: Tensor) -> Tensor:
        ctx = self.ctx
        if ctx.moe_fn is not None:
            return ctx.moe_fn(w.index, x)
        if model.offload is not None:
            return model.offload.moe(w.index, x, ctx.moe_path)
        if not self.ops.moe_kernel:
            idx, top_w = route_torch(x, w.router, w.router_bias, self.cfg)
            return experts_torch(x, idx, top_w, w.gate_up, w.down, self.cfg)
        if ctx.moe_path is not None:
            idx, top_w = moe_kernels.route(x, w.router, w.router_bias)
            return moe_kernels.expert_forward(x, idx, top_w, w.gate_up.w, w.down.w,
                                              path=ctx.moe_path, defer_sum=self.defer)
        return moe_kernels.fused_moe(x, w.router, w.router_bias, w.gate_up.w, w.down.w, defer_sum=self.defer)


class ChunkStep:
    def __init__(self, model: Inkling, cache: list[VisitCache], B: int, T: int, start: int,
                 n_valid: Tensor | None = None, capture: dict | None = None, conv_log: list | None = None):
        cfg = model.cfg
        self.cfg, self.cache, self.B, self.T, self.start = cfg, cache, B, T, start
        self.n_rows = B * T
        self.n_valid, self.capture, self.conv_log = n_valid, capture, conv_log
        self.blocks = torch.empty(self.n_rows, cfg.n_blocks, cfg.hidden_size, device=model.device, dtype=torch.bfloat16)
        self.rings: dict[int, RingStaging] = {}
        # The attention's large temporaries, kept until the visit ends (see end_visit).
        self.attn_temps: tuple | None = None

    def save_feature(self, index: int, x: Tensor) -> None:
        if self.capture is not None and index in self.capture:
            self.capture[index] = x

    def end_visit(self) -> None:
        """Free the attention's temporaries only now, after the MoE.

        Freeing them before the MoE lowers the allocated peak, but the MoE's buffers then land in their gaps and the
        caching allocator reserves ~0.15 GB more at its peak; CPU-expert mode sizes the GPU expert pool from that peak.
        """
        self.attn_temps = None

    def embedding(self, model: Inkling, ids: Tensor) -> Tensor:
        host = model.offload
        if host is not None and host.embed_host is not None:
            return host.embed_host.index_select(0, ids.reshape(-1).cpu()).to(ids.device)
        return F.embedding(ids.reshape(-1), model.embed_tokens)

    def attn_residual(self, model, query, blocks, x, gain) -> Tensor:
        return fused_ops.attn_residual_fused(query, blocks, x, gain, self.cfg.rms_norm_eps)

    def prepare_messages(self, model: Inkling, bank: Tensor, prev: Tensor) -> None:
        # Computed layer by layer (a chunk has many rows). The bank is copied: this pass overwrites it.
        self.bank, self.prev = bank.clone(), prev

    def layer_messages(self, model: Inkling, j: int) -> LayerMessages:
        msg, down = fused_ops.message_prepare_fused(model.message_query[j : j + 1], self.bank, self.prev,
                                                    model.msg_w["down"][j : j + 1], self.cfg.rms_norm_eps)
        return LayerMessages(j, msg[:, 0], down[:, 0])

    def message_gated(self, model, w, msg: LayerMessages, streams: slice, query, blocks, x, gain) -> Tensor:
        j, W = msg.core_index, model.msg_w
        n_streams = streams.stop - streams.start
        gain = gain.expand(n_streams, -1) if gain.shape[0] == 1 else gain
        return prefill_ops.message_gate_prefill(
            query, blocks, x, msg.values[:, streams], msg.down[:, streams], W["down"][j, streams],
            W["forget"][j, streams], W["message"][j, streams], gain, self.cfg.rms_norm_eps,
            w_gates=W["gates"][j, streams])

    def self_attention(self, model: Inkling, w: LayerWeights, index: int, h: Tensor) -> Tensor:
        cfg, B, T, start = self.cfg, self.B, self.T, self.start
        vc, sizes = self.cache[index], model.dense_bf16[w.index].sizes
        H, KV, full = w.n_heads, w.n_kv_heads, not w.sliding
        q_in, k_in, v_in = h[:, 0], h[:, 1 % h.shape[1]], h[:, 2 % h.shape[1]]

        def dense(name):
            return model.dense_bf16_weight(w.index, name)

        if h.shape[1] == 1:
            outs = list(torch.split(F.linear(q_in, dense("fused")), sizes, dim=-1))
        else:
            outs = list(torch.split(F.linear(q_in, dense("q_group")), sizes[:4], dim=-1))
            outs += [F.linear(k_in, dense("k")), F.linear(v_in, dense("v"))]
        q, rel, sinks, gate, k, v = outs
        if full:
            k_dyn = F.linear(k_in, w.k_dyn_proj).view(B, T, KV, -1)
            v_dyn = F.linear(v_in, w.v_dyn_proj).view(B, T, KV, -1)
        log_alpha, log_floor = cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor)
        qh = prefill_ops.head_post(q, w.q_scale, H, cfg.qk_clip, T, start, full, log_alpha, log_floor)
        rh = prefill_ops.head_post(rel, w.rel_scale, H, cfg.rel_clip, T, start, full, log_alpha, log_floor)

        # Write the chunk's k and v into the cache, or into a staging buffer if it overruns a ring.
        k3, v3 = k.view(B, T, -1), v.view(B, T, -1)
        k_cache, v_cache, kv_at = vc.k, vc.v, start
        S = vc.k.shape[2]
        ring = None
        if start + T > S:
            assert not full and vc.k_scale is None, f"position {start + T - 1} is past the cache ({S})"
            if S not in self.rings:
                self.rings[S] = RingStaging(start, T, cfg.sliding_window, S, self.n_valid, vc.k.device)
            ring = self.rings[S]
            k_cache, v_cache, kv_at = ring.stage(vc.k, T), ring.stage(vc.v, T), ring.offset
        prefill_ops.seq_kv_post(k3, w.k_conv, vc.conv[CONV_K], k_cache, kv_at, is_k=True, full=full,
                                dyn=k_dyn if full else None, clip=cfg.qk_clip, eps=cfg.rms_norm_eps, scale=vc.k_scale)
        prefill_ops.seq_kv_post(v3, w.v_conv, vc.conv[CONV_V], v_cache, kv_at, is_k=False, full=full,
                                dyn=v_dyn if full else None, clip=cfg.qk_clip, eps=cfg.rms_norm_eps, scale=vc.v_scale)
        self._update_conv(vc.conv[CONV_K], k3)
        self._update_conv(vc.conv[CONV_V], v3)
        window = None if full else cfg.sliding_window
        attn = prefill_attention(qh.view(B, T, H, w.head_dim), k_cache, v_cache, rh.view(B, T, H, -1), w.rel_proj,
                                 sinks.view(B, T, H), kv_at, window, k_scale=vc.k_scale, v_scale=vc.v_scale)
        if ring is not None:
            ring.store(vc.k, k_cache)
            ring.store(vc.v, v_cache)
        attn = glue.sigmoid_gate(attn.view(self.n_rows, -1), gate)
        self.attn_temps = (outs, qh, rh, k_cache, v_cache) + ((k_dyn, v_dyn) if full else ())
        return F.linear(attn, dense("out"))

    def _update_conv(self, state: Tensor, x: Tensor) -> None:
        if self.conv_log is not None:
            self.conv_log.append((state, state.clone(), x))
        prefill_ops.update_conv_state(state, x, self.n_valid)

    def conv_residual(self, index: int, which: int, x: Tensor, conv_w: Tensor,
                      residual: Tensor | None, out_dtype: torch.dtype) -> Tensor:
        state = self.cache[index].conv[which]
        B, T, D = self.B, self.T, x.shape[-1]
        x3 = x.view(B, T, D)
        out = prefill_ops.seq_conv_residual(
            x3, conv_w, state, None if residual is None else residual.view(B, T, D), out_dtype)
        self._update_conv(state, x3)
        return out.view(self.n_rows, D)

    def moe(self, model: Inkling, w: LayerWeights, x: Tensor) -> Tensor:
        host = model.offload
        if host is not None and host.runs_prefill_moe:
            return host.prefill_moe(w.index, x)
        # (with LRU offload, .w stages the layer's experts on the GPU)
        return moe_kernels.fused_moe(x, w.router, w.router_bias, w.gate_up.w, w.down.w)
