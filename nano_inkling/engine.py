"""The engine: loads Inkling 2 Mini onto one GPU, owns the caches, runs prefill and decode steps.

The experts stay packed (NVFP4 / MXFP8) and are read directly by the MoE kernels. Each row's next token and position
live on the GPU (`tok`, `pos`), so a decode step never syncs with the host and is replayed as one CUDA graph. With
`offload`, the experts live in host memory instead (offload.py, cpu_experts.py).
"""

import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from nano_inkling.config import checkpoint_file, load_config, snapshot_path
from nano_inkling.model import (FP8_DENSE_RE, PROJECTIONS, ChunkStep, Inkling, Ops, PackedExperts, RowContext, RowStep)
from nano_inkling.reference import (InklingModel, allocate_cache, reset_conv_states, rows_of, softcap)
from nano_inkling.weights import iter_bf16_tensors, load_packed_experts

# Rows of a speculative verify step: the anchor token and 7 drafts.
SPEC_ROWS = 8
# Prompt tokens per prefill chunk (B x T rows): vLLM's default chunked-prefill size for this model.
DEFAULT_CHUNK = 16384
# Above LONG_CONTEXT positions the KV cache dominates memory: smaller chunks keep prefill's temporaries (~190 KB per
# token of the chunk) small, for a ~2% slower prefill at 1M.
LONG_CONTEXT, LONG_CONTEXT_CHUNK = 262144, 4096
# Reference prefill (reference.py): at most this many tokens per chunk, at least 64 per sequence.
REFERENCE_CHUNK, REFERENCE_MIN_CHUNK = 4096, 64
MOE_KERNEL_HIDDEN_MULTIPLE = 256
TEXT_PREFIX = "model.language_model."


class Engine:
    def __init__(self, model: str, ops: Ops = Ops(), max_batch: int = 16, max_seq_len: int = 2048,
                 device: str = "cuda", cfg_overrides: dict | None = None, offload=None, kv_dtype: str = "bf16"):
        self.path: Path = snapshot_path(model)
        self.device, self.max_batch, self.max_seq_len = torch.device(device), max_batch, max_seq_len
        self.prefill_chunk = DEFAULT_CHUNK if max_seq_len <= LONG_CONTEXT else LONG_CONTEXT_CHUNK
        self.cfg = cfg = load_config(self.path, cfg_overrides)
        self.ckpt = checkpoint_file(self.path)

        # With offload, weights to be transformed pass through host memory, so loading needs no more GPU memory than
        # running.
        host_dense = offload is not None and ops.fp8_dense
        weights = self._load_dense_weights(offload, host_dense)
        self.offload = self._load_experts(weights, offload)
        self.reference = InklingModel(cfg, weights, max_seq_len)
        del weights
        self.model = Inkling(cfg, self.reference, max_seq_len, self.device, self.offload, host_dense)

        # K/V and conv states are per sequence; per-row buffers get step_rows rows (verify uses 8).
        # kv_dtype "fp8": e4m3 K/V in the full-attention visits (reference.allocate_cache).
        self.step_rows = max(max_batch, SPEC_ROWS)
        self.plan = cfg.visit_plan()
        self.kv_dtype = kv_dtype
        self.cache = allocate_cache(cfg, max_batch, max_seq_len, device, torch.bfloat16, kv_dtype=kv_dtype)
        self.blocks = torch.zeros(self.step_rows, cfg.n_blocks, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        self.tok = torch.zeros(self.step_rows, dtype=torch.long, device=device)
        self.pos = torch.zeros(self.step_rows, dtype=torch.long, device=device)
        self.batch, self.host_len = 0, 0  # rows in use; the longest sequence, as the host knows it
        self.decode_ctx = RowContext(cache=self.cache, blocks=self.blocks)
        self.graphs: dict = {}
        self.pool = None
        self.model.dense_crossover = self.model.tune_dense_crossover(self.step_rows)
        self.set_ops(ops)
        # Drop cuBLAS's side-stream workspaces before any graph is captured.
        if self.device.type == "cuda" and hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()

    def _load_dense_weights(self, offload, host_dense: bool) -> dict[str, Tensor]:
        if offload is None:
            return dict(iter_bf16_tensors(self.ckpt, self.device, match_transformers=False, include_experts=False))
        # Load through host memory; what is transformed (fused, quantized) stays there until then.
        embed_on_host = getattr(offload, "embed_on_host", False)

        def stays_on_host(name: str) -> bool:
            return ((host_dense and re.search(FP8_DENSE_RE, name) is not None) or name.endswith(PROJECTIONS)
                    or (embed_on_host and name.endswith("embed_tokens.weight")))

        weights = dict(iter_bf16_tensors(self.ckpt, "cpu", match_transformers=False, include_experts=False))
        return {name: t if stays_on_host(name) else t.to(self.device) for name, t in weights.items()}

    def _load_experts(self, weights: dict, offload):
        def key(layer, which):
            return f"{TEXT_PREFIX}layers.{layer}.mlp.experts.{which}"

        if offload is None:
            for layer, packed in load_packed_experts(self.ckpt, self.device).items():
                weights[key(layer, "gate_up_proj")] = PackedExperts(packed["gate_up"])
                weights[key(layer, "down_proj")] = PackedExperts(packed["down"])
            return None
        from nano_inkling.cpu_experts import CpuExperts, CpuExpertsConfig
        from nano_inkling.offload import ExpertOffload
        backend_cls = CpuExperts if isinstance(offload, CpuExpertsConfig) else ExpertOffload
        backend = backend_cls(self, self.ckpt, offload)
        for layer in range(self.cfg.num_layers):
            gate_up, down = backend.experts_for_model(layer)
            weights[key(layer, "gate_up_proj")], weights[key(layer, "down_proj")] = gate_up, down
        return backend

    def set_ops(self, ops: Ops) -> None:
        if ops.moe_kernel and self.cfg.hidden_size % MOE_KERNEL_HIDDEN_MULTIPLE:
            raise NotImplementedError("moe_kernel needs hidden_size % 256 == 0 (the tiny test model has 128)")
        if ops.fp8_dense and not ops.gemv:
            raise NotImplementedError("fp8_dense runs through the GEMV kernels: it needs gemv=True")
        if self.offload is not None and (ops.compile or (self.model.fp8 is not None and not ops.fp8_dense)):
            raise NotImplementedError("offload: no torch.compile; fp8_dense cannot be turned off (bf16 freed)")
        self.model.set_fp8(ops.fp8_dense)
        if self.offload is not None:
            self.offload.drop_graphs()
            if ops.fp8_dense:
                self.model.free_bf16()
        self.ops = self.model.ops = ops
        self.step_fn = self._step
        if ops.compile:
            self.step_fn = torch.compile(self._step, mode="max-autotune-no-cudagraphs", dynamic=False, fullgraph=False)
        self.graphs.clear()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def prefill(self, prompts: list[list[int]], chunk: int | None = None) -> Tensor:
        if self.offload is None:
            return self._prefill(prompts, chunk, self.ops.fast_prefill)
        self.offload.reset()
        if self.offload.prefill_by_decode or (self.model.fp8 is not None and not self.offload.runs_prefill_moe):
            return self.prefill_by_decode(prompts)
        with self.offload.prefill_session():
            fast = self.ops.fast_prefill or self.offload.runs_prefill_moe
            return self._prefill(prompts, chunk or self.offload.prefill_chunk, fast)

    def _prefill(self, prompts: list[list[int]], chunk: int | None, fast: bool) -> Tensor:
        B = len(prompts)
        assert 0 < B <= self.max_batch and max(map(len, prompts)) < self.max_seq_len
        reset_conv_states(self.cache, B)
        lengths = [len(p) for p in prompts]
        # prompts of one length prefill together; otherwise one at a time
        groups = [list(range(B))] if len(set(lengths)) == 1 else [[m] for m in range(B)]
        last = torch.empty(B, self.model.vocab_size, device=self.device)
        for rows in groups:
            a, b = rows[0], rows[-1] + 1
            ids = torch.tensor([prompts[m] for m in rows], device=self.device)
            if fast:
                step = max(1, (chunk or self.prefill_chunk) // len(rows))
                for s in range(0, ids.shape[1], step):
                    out = self.forward_chunk(ids[:, s : s + step], s, a)
            else:
                step = chunk or max(REFERENCE_MIN_CHUNK, REFERENCE_CHUNK // len(rows))
                self.reference.cache = rows_of(self.cache, a, b)
                for s in range(0, ids.shape[1], step):
                    out = self.reference.forward(ids[:, s : s + step], s, last_only=True)[:, -1]
            last[a:b] = out
        self.reference.cache = None
        self.batch, self.host_len = B, max(lengths)
        self.pos[:B] = torch.tensor(lengths, device=self.device)
        self.tok[:B] = last.argmax(-1)
        return last

    @torch.no_grad()
    def forward_chunk(self, ids: Tensor, start: int, row0: int = 0, capture: dict | None = None,
                      all_logits: bool = False, conv_log: list | None = None, n_valid: Tensor | None = None) -> Tensor:
        cfg, model = self.cfg, self.model
        B, T = ids.shape
        assert n_valid is None or (B == 1 and start == 0 and not all_logits)
        step = ChunkStep(model, rows_of(self.cache, row0, row0 + B), B, T, start, n_valid, capture, conv_log)
        x = model.forward_layers(step, ids)
        final = len(self.plan)
        every_row = all_logits or (capture is not None and final in capture)
        if every_row:
            rows = torch.arange(B * T, device=ids.device)
        elif n_valid is not None:
            rows = (n_valid - 1).view(1)
        else:
            rows = torch.arange(B, device=ids.device) * T + (T - 1)
        h = model.final_hidden(step, x[rows], step.blocks[rows, : cfg.n_blocks])
        if capture is not None and final in capture:
            capture[final] = h
        if every_row and not all_logits:  # keep the last real token of each sequence
            if n_valid is not None:
                h = h.index_select(0, (n_valid - 1).view(1))
            else:
                h = h.view(B, T, -1)[:, -1]
        if model.bf16_freed:
            logits = softcap(model.linear(h, model.fp8_lm_head).float(), cfg.logit_softcap)
        else:
            logits = softcap(F.linear(h, model.lm_head).float(), cfg.logit_softcap)
        return logits.view(B, T, -1) if all_logits else logits

    @torch.no_grad()
    def prefill_by_decode(self, prompts: list[list[int]]) -> Tensor:
        assert len({len(p) for p in prompts}) == 1, "prefill_by_decode: prompts of equal length"
        B = len(prompts)
        reset_conv_states(self.cache, B)
        self.batch, self.host_len = B, 0
        self.pos[:B] = 0
        ids = torch.tensor(prompts, device=self.device)
        for t in range(ids.shape[1]):
            logits = self.decode_step(ids[:, t])
        return logits.clone()

    @torch.no_grad()
    def decode_step(self, tokens: Tensor | None = None) -> Tensor:
        M = self.batch
        assert self.host_len < self.max_seq_len, "KV cache is full"
        if tokens is not None:
            self.tok[:M].copy_(tokens)
        self.host_len += 1
        if self.offload is not None:
            return self.offload.step(M)
        if not self.ops.graphs:
            return self.step_fn(M)
        if M not in self.graphs:
            self.graphs[M] = self._capture(M)
        graph, logits = self.graphs[M]
        graph.replay()
        return logits

    def _step(self, M: int, ctx: RowContext | None = None) -> Tensor:
        model, cfg = self.model, self.cfg
        step = RowStep(model, ctx or self.decode_ctx, self.pos[:M])
        x = model.forward_layers(step, self.tok[:M])
        h = model.final_hidden(step, x, step.blocks)
        step.save_feature(len(self.plan), h)
        if model.fp8 is not None:
            logits = softcap(model.linear(h, model.fp8_lm_head, out_dtype=torch.float32), cfg.logit_softcap)
        else:
            logits = softcap(model.linear(h, model.lm_head).float(), cfg.logit_softcap)
        self.tok[:M].copy_(logits.argmax(-1))
        self.pos[:M] += 1
        return logits

    def step_state(self, M: int) -> list[Tensor]:
        return [s[:M] for c in self.cache for s in c.conv] + [self.tok[:M], self.pos[:M]]

    def _capture(self, M: int) -> tuple[torch.cuda.CUDAGraph, Tensor]:
        state = self.step_state(M)
        saved = [t.clone() for t in state]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.step_fn(M)
                self.pos[:M] -= 1
        torch.cuda.current_stream().wait_stream(stream)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()  # all batch sizes share one memory pool
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            logits = self.step_fn(M)
        for t, s in zip(state, saved):
            t.copy_(s)
        return graph, logits
