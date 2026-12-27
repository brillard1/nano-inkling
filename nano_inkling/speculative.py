"""Speculative decoding (greedy, batch 1): a drafter proposes tokens, one model step verifies them.

FastSpecDecoder verifies T = 8 rows (the last accepted token and 7 drafts) as one row step of the engine. The rows share
row 0's K/V cache, and each row's conv state is built from the rows before it into scratch rows, so committing the
accepted rows is one copy. A step is three CUDA graphs (draft, verify, commit) with one host sync; every row is computed
exactly as plain decoding computes it. With tau, only the drafts up to the first the drafter is less than tau sure of
are verified: faster, same output. SpecDecoder is the plain reference (verify through prefill, roll the conv states
back).
"""

from types import SimpleNamespace

import torch
from torch import Tensor

from nano_inkling.reference import reset_conv_states, rollback_conv
from nano_inkling.model import RowContext

# Prompts up to this length (padded to a multiple of 16) prefill through a CUDA graph.
PREFILL_BUCKETS = tuple(range(16, 257, 16))
MIN_GRAPH_PROMPT = 3
# Prompts up to this length verify with the per-row attention kernel (chosen once per sequence, so every step computes
# its rows alike); longer ones with the block kernel.
ROW_ATTN_MAX_PROMPT = 8192
# The visits whose inputs feed the drafter when there is none (dummy drafts): the drafter's default.
DUMMY_FEATURE_VISITS = (5, 23, 41)


def _visit_features(eng, drafter) -> tuple[int, ...]:
    return drafter.cfg.target_layer_ids if drafter else (*DUMMY_FEATURE_VISITS, len(eng.plan))


class _Generate:
    @torch.no_grad()
    def generate(self, prompt: list[int], n: int, eos: set | None = None) -> tuple[list[int], list[int]]:
        """Returns (tokens, tokens per step); stops after an eos token."""
        eos = eos or set()
        out, per_step = [self.prefill(prompt)], []
        while len(out) < n and not eos.intersection(out) and self.room():
            new = self.step()
            per_step.append(len(new))
            out += new
        out = out[:n]
        return out[: next((i + 1 for i, t in enumerate(out) if t in eos), len(out))], per_step


class FastSpecDecoder(_Generate):
    def __init__(self, eng, drafter=None, block: int = 8, moe_path: str | None = None, graphs: bool = True,
                 compile_draft: bool = False, prefill_graphs: bool = True, verify_tau: float | None = None):
        assert eng.step_rows >= block and eng.ops.moe_kernel
        self.eng, self.drafter, self.T = eng, drafter, block
        self.moe_path, self.graphs = moe_path, graphs
        # CPU experts: the verify step is captured as graphs cut around the CPU work
        self.cpu_experts = False
        if eng.offload is not None:
            from nano_inkling.cpu_experts import CpuExperts
            self.cpu_experts = isinstance(eng.offload, CpuExperts)
        self.reach = block  # a step writes K/V up to position p + reach - 1
        # the sequence must fit the drafter's context too
        self.max_seq_len = min(eng.max_seq_len, drafter.max_seq_len) if drafter else eng.max_seq_len
        dev, D, T = eng.device, eng.cfg.hidden_size, block
        self.feature_ids = _visit_features(eng, drafter)
        self.feature_visits = {visit: col for col, visit in enumerate(self.feature_ids)}
        self.propose = drafter.propose if drafter else None
        if drafter and compile_draft:
            drafter.compile_backbone()

        # The sequence's conv states live in one flat buffer and the block's scratch rows in another, so a commit is one
        # row copy.
        n_state = sum(s[0].numel() for c in eng.cache for s in c.conv)
        self.state_all = torch.zeros(n_state, device=dev)
        self.scratch_all = torch.zeros(T, n_state, device=dev)
        self.vcache, self.pairs, offset = [], [], 0
        for c in eng.cache:
            scratch, states = [], []
            for s in c.conv:
                n, shape = s[0].numel(), s.shape[1:]
                state = self.state_all[offset : offset + n].view(shape)
                scratch.append(self.scratch_all[:, offset : offset + n].view(T, *shape))
                states.append(state)
                self.pairs.append((s[0], state))  # (the engine's row-0 state, ours)
                offset += n
            self.vcache.append(c.view(lambda t: t[:1].expand(T, *t.shape[1:]), scratch, states))
        self.p = torch.zeros((), dtype=torch.long, device=dev)  # position of the anchor
        self.anchor = torch.zeros(1, dtype=torch.long, device=dev)  # the last accepted token
        self.feat_last = torch.zeros(len(self.feature_ids), D, device=dev, dtype=torch.bfloat16)
        self.drafts = torch.zeros(T - 1, dtype=torch.long, device=dev)
        self.feat = torch.zeros(eng.step_rows, len(self.feature_ids), D, device=dev, dtype=torch.bfloat16)
        self.result = torch.zeros(T + 1, dtype=torch.long, device=dev)
        self.rows = torch.arange(T, device=dev)
        self.logits = None
        self.g = None  # graphs (draft, verify, commit)
        self.gl = {}  # tau: {verify length: (verify graph, its logits, commit graph)}
        self.row_attn = False
        self.graph_sets = {}
        self.pool = None
        self.tau = verify_tau if (drafter is not None and graphs) else None
        self.vlen = torch.full((), T, dtype=torch.long, device=dev)
        # (padded prompts round differently from the "gemv" MoE path's)
        self.prefill_graphs = prefill_graphs and graphs and eng.offload is None and moe_path != "gemv"
        self.pf = {}
        self.pf_ids = torch.zeros(1, PREFILL_BUCKETS[-1], dtype=torch.long, device=dev)
        self.pf_n = torch.zeros((), dtype=torch.long, device=dev)
        self.pf_pos = torch.arange(PREFILL_BUCKETS[-1], device=dev)

    def _draft(self):
        if self.drafter is not None:
            self.drafts.copy_(self.propose(self.anchor, self.p, self.feat_last)[: self.T - 1])
            if self.tau is not None:
                sure = (self.drafter.conf[: self.T - 1] >= self.tau).int().cumprod(0).sum()
                self.vlen.copy_((sure + 1).clamp(min=2))

    def _verify(self, L: int | None = None) -> Tensor:
        """The first L (default T) rows as one row step of the engine -> logits [L, vocab]."""
        eng, L = self.eng, L or self.T
        eng.tok[:L].copy_(torch.cat([self.anchor, self.drafts[: L - 1]]))
        eng.pos[:L].copy_(self.p + self.rows[:L])
        ctx = RowContext(cache=self.vcache, blocks=eng.blocks, moe_path=self.moe_path,
                         verify_span=None if self.row_attn else self.T, features=self.feat,
                         feature_visits=self.feature_visits)
        if self.tau is not None:
            # Every row is computed as in the T-row verify (MoE path, key splits), so the output does not depend on L.
            ctx.moe_path = self.moe_path or "marlin"
            ctx.split_rows = self.T
        return eng.step_fn(L, ctx)

    def _commit(self, L: int | None = None):
        """Greedy acceptance: commit rows 0 .. m (m = accepted drafts), all on the GPU."""
        T, L = self.T, L or self.T
        target = self.eng.tok[:L]
        m = (self.drafts[: L - 1] == target[:-1]).int().cumprod(0).sum().long().view(1)
        self.state_all.copy_(self.scratch_all.index_select(0, m)[0])
        if self.drafter is not None:  # rows > m are masked until overwritten
            self.drafter.add_context(self.feat[:T], self.p + self.rows)
        self.feat_last.copy_(self.feat.index_select(0, m)[0])
        self.anchor.copy_(target.index_select(0, m))
        self.result[:L].copy_(target)
        self.result[T:].copy_(m + 1)
        self.p += m[0] + 1

    def _capture(self):
        state = [self.state_all, self.p, self.anchor, self.feat_last]
        saved = [t.clone() for t in state]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        lengths = range(2, self.T + 1) if self.tau is not None else ()
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._draft()
                self._verify()
                self._commit()
                for L in lengths:
                    self._verify(L)
                    self._commit(L)
        torch.cuda.current_stream().wait_stream(stream)
        for t, s in zip(state, saved):
            t.copy_(s)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graphs = [self._graph(self._draft) if self.propose is not None else None]
        verify, self.logits = self._capture_verify(self._verify)
        graphs += [verify, self._graph(self._commit)]
        self.gl = {}
        for L in lengths:
            verify, logits = self._capture_verify(lambda L=L: self._verify(L))
            self.gl[L] = (verify, logits, self._graph(lambda L=L: self._commit(L)))
        for t, s in zip(state, saved):
            t.copy_(s)
        self.g = graphs
        self.graph_sets[self.row_attn] = (self.g, self.gl, self.logits)

    def _graph(self, fn) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            fn()
        return graph

    def _capture_verify(self, fn):
        if self.cpu_experts:
            logits, run = self.eng.offload.capture_segments(fn, self.pool)
            return SimpleNamespace(replay=run), logits
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            logits = fn()
        return graph, logits

    def _use_row_attn(self, n: int):
        row = n <= ROW_ATTN_MAX_PROMPT
        if row != self.row_attn:
            self.row_attn = row
            self.g, self.gl, self.logits = self.graph_sets.get(row, (None, {}, None))

    def _prefill_chunk(self, ids: Tensor, start: int, n_valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        capture = {i: None for i in self.feature_ids}
        last = self.eng.forward_chunk(ids, start, capture=capture, n_valid=n_valid)
        feats = torch.stack([capture[i] for i in self.feature_ids], 1)
        if self.drafter is not None:  # (padded rows >= n_valid are masked, overwritten later)
            T = feats.shape[0]
            self.drafter.add_context(feats, self.pf_pos[:T] if n_valid is not None else
                                     torch.arange(start, start + T, device=ids.device))
        return last, feats

    def _prefill_end(self, last: Tensor, feat_last: Tensor) -> None:
        for theirs, mine in self.pairs:
            mine.copy_(theirs)
        self.anchor.copy_(last.argmax(-1))
        self.feat_last.copy_(feat_last)

    def _prefill_body(self, T: int) -> Tensor:
        reset_conv_states(self.eng.cache, 1)
        last, feats = self._prefill_chunk(self.pf_ids[:, :T], 0, self.pf_n)
        self.p.copy_(self.pf_n)
        self._prefill_end(last, feats.index_select(0, (self.pf_n - 1).view(1))[0])
        return last

    def _capture_prefill(self):
        pool = torch.cuda.graph_pool_handle()
        for T in PREFILL_BUCKETS:
            self.pf_n.fill_(T)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._prefill_body(T)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                logits = self._prefill_body(T)
            self.pf[T] = (graph, logits)

    @torch.no_grad()
    def prefill(self, prompt: list[int]) -> int:
        eng, n = self.eng, len(prompt)
        assert n + self.T < self.max_seq_len
        self._use_row_attn(n)
        if self.prefill_graphs and MIN_GRAPH_PROMPT <= n <= PREFILL_BUCKETS[-1]:
            if not self.pf:
                self._capture_prefill()
            T = next(b for b in PREFILL_BUCKETS if b >= n)
            self.pf_ids[0, :n].copy_(torch.tensor(prompt, device=eng.device))
            self.pf_ids[0, n:T].zero_()
            self.pf_n.fill_(n)
            graph, last = self.pf[T]
            graph.replay()
            return self._prefill_done(n, last)
        if self.cpu_experts:
            with eng.offload.prefill_session():
                return self._prefill_eager(prompt)
        return self._prefill_eager(prompt)

    def _prefill_eager(self, prompt: list[int]) -> int:
        eng, n = self.eng, len(prompt)
        reset_conv_states(eng.cache, 1)
        ids = torch.tensor([prompt], device=eng.device)
        chunk = eng.offload.prefill_chunk if self.cpu_experts else eng.prefill_chunk
        for s in range(0, n, chunk):
            last, feats = self._prefill_chunk(ids[:, s : s + chunk], s)
        self.p.fill_(n)
        self._prefill_end(last, feats[-1])
        return self._prefill_done(n, last)

    def _prefill_done(self, n: int, last: Tensor) -> int:
        self.host_pos = n
        self.prefill_logits = last  # a graph's static output: clone it to keep it
        return int(self.anchor)

    @torch.no_grad()
    def step(self) -> list[int]:
        assert self.room(), "KV cache is full"
        if not self.graphs:
            self._draft()
            self._verify()
            self._commit()
        else:
            if self.g is None:
                self._capture()
            draft, verify, commit = self.g
            if draft is not None:
                draft.replay()
            if self.tau is not None:  # the second host sync: the verify length
                verify, _, commit = self.gl[int(self.vlen)]
            verify.replay()
            commit.replay()
        result = self.result.tolist()  # the one host sync per step
        n = result[-1]
        self.host_pos += n
        return result[:n]

    def room(self) -> bool:
        return self.host_pos + self.reach <= self.max_seq_len


class SpecDecoder(_Generate):
    def __init__(self, eng, drafter=None):
        self.eng, self.drafter = eng, drafter
        self.block = drafter.cfg.block_size if drafter else 8
        self.feature_ids = _visit_features(eng, drafter)
        self.max_seq_len = min(eng.max_seq_len, drafter.max_seq_len) if drafter else eng.max_seq_len

    def _target(self, ids: Tensor, start: int, all_logits: bool, conv_log: list | None = None):
        capture = {i: None for i in self.feature_ids}
        logits = self.eng.forward_chunk(ids, start, capture=capture, all_logits=all_logits, conv_log=conv_log)
        return logits, torch.stack([capture[i] for i in self.feature_ids], 1)

    @torch.no_grad()
    def prefill(self, prompt: list[int]) -> int:
        eng = self.eng
        assert len(prompt) + self.block < self.max_seq_len
        reset_conv_states(eng.cache, 1)
        ids = torch.tensor([prompt], device=eng.device)
        chunk = eng.prefill_chunk
        for s in range(0, len(prompt), chunk):
            last, feats = self._target(ids[:, s : s + chunk], s, all_logits=False)
            if self.drafter:
                self.drafter.add_context(feats, torch.arange(s, s + feats.shape[0], device=eng.device))
        self.pos = len(prompt)
        self.anchor = last.argmax(-1)
        self.feat_last = feats[-1]
        return int(self.anchor)

    @torch.no_grad()
    def step(self) -> list[int]:
        eng, T = self.eng, self.block
        assert self.room(), "KV cache is full"
        if self.drafter:
            drafts = self.drafter.propose(self.anchor, torch.tensor(self.pos, device=eng.device), self.feat_last)
        else:
            drafts = torch.zeros(T - 1, dtype=torch.long, device=eng.device)
        conv_log = []
        logits, feats = self._target(torch.cat([self.anchor, drafts])[None], self.pos, True, conv_log)
        target = logits[0].argmax(-1)
        m = int((drafts == target[:-1]).int().cumprod(0).sum())  # one host sync
        n = m + 1
        if n < T:
            rollback_conv(conv_log, n)
        if self.drafter:
            self.drafter.add_context(feats[:n], torch.arange(self.pos, self.pos + n, device=eng.device))
        self.pos += n
        self.anchor, self.feat_last = target[m : m + 1], feats[n - 1]
        return target[:n].tolist()

    def room(self) -> bool:
        return self.pos + self.block <= self.max_seq_len
