"""SoloSpec self-speculative decoding for Inkling 2 Mini (greedy, batch 1).

A LoRA draft pass fills a block in one forward; the unchanged model verifies it, so output stays exactly greedy.
"""

import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from nano_inkling.config import InklingConfig
from nano_inkling.kernels import moe as moe_kernels
from nano_inkling.kernels.moe import SharedRouter
from nano_inkling.kernels.gemv import Fp8Weight
from nano_inkling.model import DenseWeights, RowContext, RowStep, experts_torch
from nano_inkling.reference import (InklingModel, VisitCache, attention_residual, rms_norm, softcap, softcapped_swiglu)
from nano_inkling.speculative import FastSpecDecoder

PROJECTIONS = {"q": "self_attn.q_proj.linear", "k": "self_attn.k_proj.linear", "v": "self_attn.v_proj.linear",
               "o": "self_attn.o_proj.linear", "r": "self_attn.relative_position_bias.linear",
               "gate": "self_attn.o_proj.gate_proj", "sink": "self_attn.sink_proj"}
FUSED_ORDER = ["q", "r", "sink", "gate", "k", "v"]


@dataclass
class SoloSpecConfig:
    # ASSUMPTION: Inkling has no mask token; <|unused|> until the trained one is released
    mask_token_id: int = 199998
    carry_top_k: int = 8  # Table 11
    block_size: int = 16  # §7
    draft_core_passes: int = 1  # §7
    moe_routing: str = "shared"  # Table 11
    moe_top_k: int = 8
    # Eq. 9 row weights (App. A.3 gives 8 rows; ASSUMPTION: rows 8-15)
    moe_shared_row_weights: list = field(
        default_factory=lambda: [0, 10, 8, 7, 6, 5, 4, 3, 2, 2, 2, 2, 1, 1, 1, 1]
    )
    # App. A.3: [row, count] reserved first, in priority order
    moe_shared_reserved: list = field(default_factory=lambda: [[1, 2], [0, 2], [2, 1], [3, 1]])
    moe_shared_weight_power: float = 0.8  # eta, Eq. 9
    serve_rank: int = 256  # §7: trained at 768, served via SVD
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, path) -> "SoloSpecConfig":
        d = json.loads(Path(path).read_text())
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        cfg.extra = {k: v for k, v in d.items() if k not in known}
        if len(cfg.moe_shared_row_weights) < cfg.block_size:
            raise ValueError("solospec_config.json: moe_shared_row_weights needs one weight per draft row")
        return cfg


_KEY = re.compile(r"layers\.(\d+)\.(.+)\.lora_([AB])(?:\.[\w]+)?\.weight$")


class LoraAdapter:
    def __init__(self, factors: dict, rank: int, source: str):
        self.factors, self.rank, self.source = factors, rank, source

    @classmethod
    def from_peft(cls, folder, cfg: InklingConfig, device="cuda") -> "LoraAdapter":
        from safetensors.torch import load_file
        folder = Path(folder)
        peft = json.loads((folder / "adapter_config.json").read_text())
        r, alpha = peft["r"], peft["lora_alpha"]
        scale = alpha / math.sqrt(r) if peft.get("use_rslora") else alpha / r
        if peft.get("use_dora") or peft.get("rank_pattern") or peft.get("alpha_pattern"):
            raise NotImplementedError("DoRA and per-module ranks are not used by SoloSpec adapters")
        by_path = {v: k for k, v in PROJECTIONS.items()}
        raw = {}
        for name, t in load_file(str(folder / "adapter_model.safetensors"), device=str(device)).items():
            m = _KEY.search(name)
            if m is None or m.group(2) not in by_path:
                raise ValueError(f"adapter tensor {name}: not one of the seven Inkling attention projections")
            raw[(int(m.group(1)), by_path[m.group(2)], m.group(3))] = t.float()
        factors = {}
        for l in range(cfg.num_layers):
            for key in PROJECTIONS:
                if (l, key, "A") not in raw or (l, key, "B") not in raw:
                    raise ValueError(f"adapter has no LoRA for layer {l} {PROJECTIONS[key]}")
                A, B = raw.pop((l, key, "A")), raw.pop((l, key, "B"))
                assert A.shape[0] == r and B.shape[1] == r, (l, key, A.shape, B.shape)
                factors[(l, key)] = (A, B * scale)
        return cls(factors, r, str(folder))

    @classmethod
    def random(cls, eng_or_model, rank: int = 256, seed: int = 0, b_std: float = 1e-3) -> "LoraAdapter":
        model = getattr(eng_or_model, "reference", eng_or_model)
        lw = model.layer_w
        g = torch.Generator(device="cpu").manual_seed(seed)
        factors = {}
        for l, w in enumerate(lw):
            for key, path in PROJECTIONS.items():
                out_f, in_f = w[path + ".weight"].shape
                bound = 1 / math.sqrt(in_f)  # kaiming_uniform_(a=sqrt(5)) on [rank, in_f]
                A = (torch.rand(rank, in_f, generator=g) * 2 - 1) * bound
                B = torch.randn(out_f, rank, generator=g) * b_std * 2.0
                dev = w[path + ".weight"].device
                factors[(l, key)] = (A.to(dev), B.to(dev))
        return cls(factors, rank, f"random(rank={rank}, seed={seed})")

    def save_peft(self, folder, prefix: str = "base_model.model.model.language_model.") -> None:
        from safetensors.torch import save_file
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = {}
        for (l, key), (A, B) in self.factors.items():
            stem = f"{prefix}layers.{l}.{PROJECTIONS[key]}"
            out[stem + ".lora_A.weight"], out[stem + ".lora_B.weight"] = (A.cpu().contiguous(), B.cpu().contiguous())
        save_file(out, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
        cfg = {
            "peft_type": "LORA",
            "r": self.rank,
            "lora_alpha": self.rank,
            "use_rslora": False,
            "target_modules": (
                "(?:^|.*\\.)layers\\.\\d+\\.self_attn\\.(?:q_proj\\.linear|k_proj\\.linear|"
                "v_proj\\.linear|o_proj\\.linear|o_proj\\.gate_proj|"
                "relative_position_bias\\.linear|sink_proj)$"
            ),
        }
        (folder / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    def compress(self, rank: int) -> "LoraAdapter":
        """Rank-`rank` SVD of each update B A, via QR of the factors; a no-op if already small."""
        if rank >= self.rank:
            return self
        out = {}
        for k, (A, B) in self.factors.items():
            qb, rb = torch.linalg.qr(B.double())
            qa, ra = torch.linalg.qr(A.double().T)
            u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            B2 = (qb @ u[:, :rank]) * s[:rank]
            A2 = (qa @ vh[:rank].T).T
            k2 = B2.shape[1]  # < rank for small matrices: pad with 0
            B2, A2 = F.pad(B2, (0, rank - k2)), F.pad(A2, (0, 0, 0, rank - k2))
            out[k] = (A2.float().contiguous(), B2.float().contiguous())
        return LoraAdapter(out, rank, f"{self.source} -> SVD rank {rank}")

    def delta(self, l: int, key: str) -> Tensor:
        A, B = self.factors[(l, key)]
        return B @ A

    def n_params(self) -> int:
        return sum(A.numel() + B.numel() for A, B in self.factors.values())


def lora_linear(x: Tensor, w: Tensor, A: Tensor, B: Tensor) -> Tensor:
    delta = F.linear(F.linear(x.float(), A), B)
    return F.linear(x, w) + delta.to(x.dtype)


def shared_route_ref(logits: Tensor, bias: Tensor, scfg: SoloSpecConfig, route_scale: float = 8.0):
    """One expert set for a draft block (Eq. 9).

    logits [R, E] fp32 -> (idx [K] int64, gates [R, K] fp32).
    """
    R = logits.shape[0]
    probs = logits.float().sigmoid()
    nu = logits.new_tensor(scfg.moe_shared_row_weights[:R])
    score = (probs * (nu / nu.sum())[:, None]).sum(0) + bias.float()
    reserved = scfg.moe_shared_reserved
    bonus = torch.zeros_like(score)
    for priority in reversed(range(len(reserved))):  # higher priority last, so it wins
        row, count = reserved[priority]
        own = (probs[row] + bias).argsort(descending=True, stable=True)[:count]
        bonus[own] = 100.0 * (len(reserved) - priority)
    idx = (score + bonus).argsort(descending=True, stable=True)[: scfg.moe_top_k]
    gates = (F.logsigmoid(logits.float()[:, idx]) * scfg.moe_shared_weight_power).softmax(-1) * route_scale
    return idx, gates


def draft_visits(cfg: InklingConfig, core_passes: int = 1) -> list[tuple[int, int]]:
    """(visit index, layer) of the draft pass: prelude, the last `core_passes` core passes, coda."""
    first = cfg.n_passes - core_passes + 1
    return [(i, l) for i, (l, p) in enumerate(cfg.visit_plan()) if p == 0 or p >= first]


def draft_mask(start: int, rows: int, kv_start: int, window: int | None = None) -> Tensor:
    q = torch.arange(start, start + rows)[:, None]
    k = torch.arange(kv_start, start + rows)[None, :]
    dist = q - k
    return (dist < window) if window else torch.ones(rows, k.shape[1], dtype=torch.bool)


def carry_rows(verify_logits: Tensor, m: Tensor, rows: int, scfg: SoloSpecConfig) -> tuple[Tensor, Tensor]:
    """Next block's inputs for rows 1.. (Eq. 3), with no host sync.

    The verifier's top-k ids and their weights, or the mask token.
    """
    T, k, mask_id = verify_logits.shape[0], scfg.carry_top_k, scfg.mask_token_id
    vals, ids = verify_logits[1:].float().topk(k, dim=-1)
    probs = vals.masked_fill(ids == mask_id, float("-inf")).softmax(-1)
    src = m + torch.arange(1, rows, device=ids.device)
    valid = (src <= T - 1)[:, None]
    g = (src - 1).clamp(0, T - 2)
    mask_ids = torch.full((rows - 1, k), mask_id, dtype=ids.dtype, device=ids.device)
    one_hot = torch.zeros(rows - 1, k, device=ids.device)
    one_hot[:, 0] = 1
    return torch.where(valid, ids[g], mask_ids), torch.where(valid, probs[g], one_hot)


def mix_embeddings(ids: Tensor, weights: Tensor, embed: Tensor, embed_norm: Tensor, eps: float) -> Tensor:
    e = rms_norm(F.embedding(ids, embed), embed_norm, eps)
    return (e * weights.unsqueeze(-1).to(e.dtype)).sum(-2)


@torch.no_grad()
def reference_draft(model: InklingModel, adapter: LoraAdapter, scfg: SoloSpecConfig,
                    cache: list[VisitCache], x: Tensor, start: int) -> Tensor:
    cfg, w = model.cfg, model.w
    key_of = {path: key for key, path in PROJECTIONS.items()}

    def lora_projections(layer):
        def lin(name, t):
            weight = model.layer_w[layer][name + ".weight"]
            if name not in key_of:
                return F.linear(t, weight)
            A, B = adapter.factors[(layer, key_of[name])]
            return lora_linear(t, weight, A, B)

        return lin

    def shared_moe(layer, h):
        lw = model.layer_w[layer]
        h2 = h.reshape(-1, h.shape[-1])
        logits = F.linear(h2.float(), lw["mlp.gate.weight"])
        idx, gates = shared_route_ref(logits, lw["mlp.gate.e_score_correction_bias"], scfg, cfg.route_scale)
        out = torch.zeros_like(h2, dtype=torch.float32)
        for s in idx.argsort().tolist():
            e = int(idx[s])
            gate, up = F.linear(h2, lw["mlp.experts.gate_up_proj"][e]).chunk(2, dim=-1)
            y = F.linear(softcapped_swiglu(gate, up, cfg), lw["mlp.experts.down_proj"][e])
            out += y.float() * gates[:, s, None]
        return out.to(h.dtype).view(h.shape)

    x = x[None]
    blocks = x.new_zeros(1, x.shape[1], 0, x.shape[-1])
    for i, layer in draft_visits(cfg, scfg.draft_core_passes):
        vc = cache[i]
        # the draft never commits conv states
        vc = vc.view(lambda t: t, [s.clone() for s in vc.conv])
        out = model.layer(layer, x, blocks, None, vc, start, lin=lora_projections(layer), bidir=True, moe_fn=shared_moe)
        if layer % cfg.block_size == 0:
            blocks = torch.cat([blocks, x.unsqueeze(-2)], dim=-2)
        x = out
    h = attention_residual(w["final_input.query"], blocks, x)[..., 0, :]
    h = rms_norm(h, w["norm.weight"], cfg.rms_norm_eps).to(x.dtype)
    logits = softcap(F.linear(h, w["lm_head.weight"]).float(), cfg.logit_softcap)[0]
    logits[:, scfg.mask_token_id] = float("-inf")
    return logits


class DraftPass:
    """The draft pass on the engine's kernels: one row step (model.RowStep) over the draft visits, with LoRA-merged
    projections, a bidirectional block, and one shared expert set per layer."""

    def __init__(self, eng, adapter: LoraAdapter, scfg: SoloSpecConfig, states: list,
                 rows: int | None = None, fp8: bool = True):
        self.eng, self.model, self.scfg, self.R = eng, eng.model, scfg, rows or scfg.block_size
        cfg, R, dev = eng.cfg, self.R, eng.device
        self.visits = draft_visits(cfg, scfg.draft_core_passes)
        adapter = adapter.compress(scfg.serve_rank)
        self.adapter, self.fp8 = adapter, fp8 and eng.ops.gemv
        self.dense, self.lm_head = self._merged_weights(adapter)
        self.router = SharedRouter(scfg, R, dev, cfg.route_scale) if eng.ops.moe_kernel else None
        self.moe_paths = {"nvfp4": None, "mxfp8": None}

        # Each visit's conv states: the sequence's (read) and this block's scratch rows (written).
        used = sorted(i for i, _ in self.visits)
        sizes = [s.numel() for i in used for s in states[i]]
        self.scratch_all = torch.zeros(R, sum(sizes), device=dev)
        cache, offset = [None] * len(eng.plan), 0
        for i in used:
            c, scratch = eng.cache[i], []
            for s in states[i]:
                n = s.numel()
                scratch.append(self.scratch_all[:, offset : offset + n].view(R, *s.shape))
                offset += n
            cache[i] = c.view(lambda t: t[:1].expand(R, *t.shape[1:]), scratch, states[i])
        self.blocks = torch.zeros(R, cfg.n_blocks, cfg.hidden_size, device=dev, dtype=torch.bfloat16)
        self.ctx = RowContext(cache=cache, blocks=self.blocks, dense=self.dense,
                              force_gemv=eng.ops.gemv, moe_fn=self._shared_moe)
        self.rows = torch.arange(R, device=dev)

    def _merged_weights(self, adapter: LoraAdapter) -> tuple[list[DenseWeights], object]:
        model = self.model
        out = []
        for layer, P in enumerate(model.dense_bf16):
            ends = list(itertools.accumulate(P.sizes))
            fused = P.fused.float()
            for key, a, b in zip(FUSED_ORDER, [0] + ends[:-1], ends):
                fused[a:b] += adapter.delta(layer, key)
            fused = fused.to(torch.bfloat16)
            o = (P.out.float() + adapter.delta(layer, "o")).to(torch.bfloat16)
            if self.fp8:
                fused, o = Fp8Weight.quantize(fused), Fp8Weight.quantize(o)
            out.append(DenseWeights(fused, o, P.sizes))
        lm_head = Fp8Weight.quantize(model.lm_head) if self.fp8 else model.lm_head
        torch.cuda.empty_cache()
        return out, lm_head

    def _shared_moe(self, layer: int, x: Tensor) -> Tensor:
        w = self.model.layers[layer]
        if self.router is not None:
            x = x.contiguous()
            idx, gates = self.router(moe_kernels.router_logits(x, w.router), w.router_bias)
            fmt = "nvfp4" if w.gate_up.nvfp4 else "mxfp8"
            return moe_kernels.expert_forward(x, idx, gates, w.gate_up.w, w.down.w, path=self.moe_paths[fmt])
        logits = F.linear(x.float(), w.router)
        idx, gates = shared_route_ref(logits, w.router_bias, self.scfg, self.eng.cfg.route_scale)
        order = idx.argsort()  # ascending expert order, as reference.moe adds them up
        idx = idx[order].expand(x.shape[0], -1)
        return experts_torch(x, idx, gates[:, order], w.gate_up, w.down, self.eng.cfg)

    def __call__(self, x: Tensor, p: Tensor) -> Tensor:
        model, cfg, R = self.model, self.eng.cfg, self.R
        self.ctx.kv_ends = (p + R).int().expand(R).contiguous()  # every row sees the whole block
        step = RowStep(model, self.ctx, p + self.rows)
        for i, layer in self.visits:
            x = model.visit(step, i, layer, x)
        h = model.final_hidden(step, x, self.blocks)
        if self.fp8:
            logits = model.linear(h, self.lm_head, out_dtype=torch.float32, force_gemv=self.ctx.force_gemv)
        else:
            logits = model.linear(h, self.lm_head, force_gemv=self.ctx.force_gemv).float()
        logits = softcap(logits, cfg.logit_softcap)
        logits[:, self.scfg.mask_token_id] = float("-inf")
        return logits


class SoloSpecDecoder(FastSpecDecoder):
    def __init__(self, eng, adapter: LoraAdapter, scfg: SoloSpecConfig | None = None, block: int = 8,
                 moe_path: str | None = None, graphs: bool = True, fp8: bool = True):
        super().__init__(eng, None, block=block, moe_path=moe_path, graphs=graphs)
        self.scfg = scfg = scfg or SoloSpecConfig()
        R, dev = scfg.block_size, eng.device
        assert block <= R
        states = [vc.seq_conv for vc in self.vcache]
        self.draft_pass = DraftPass(eng, adapter, scfg, states, R, fp8)
        self.R, self.reach = R, R  # the draft writes K/V up to position p + R - 1
        self.propose = self.draft_pass  # not None: _capture records the draft graph
        k = scfg.carry_top_k
        self.in_ids = torch.full((R, k), scfg.mask_token_id, dtype=torch.long, device=dev)
        self.in_w = torch.zeros(R, k, device=dev)
        self.in_w[:, 0] = 1
        self.vlogits = None  # read by the carry in the commit graph
        self.draft_logits = None
        self.drafts_all = torch.zeros(R - 1, dtype=torch.long, device=dev)

    def _draft(self):
        w = self.eng.reference.w
        self.in_ids[0, 0].copy_(self.anchor[0])
        x = mix_embeddings(self.in_ids, self.in_w, w["embed_tokens.weight"],
                           w["embed_tokens.embed_norm.weight"], self.eng.cfg.rms_norm_eps)
        logits = self.draft_pass(x, self.p)
        self.draft_logits = logits
        self.drafts_all.copy_(logits[1:].argmax(-1))  # row j proposes the token AT position p + j
        self.drafts.copy_(self.drafts_all[: self.T - 1])

    def _verify(self) -> Tensor:
        self.vlogits = super()._verify()
        return self.vlogits

    def _commit(self):
        super()._commit()
        m = self.result[self.T] - 1
        ids, w = carry_rows(self.vlogits, m, self.R, self.scfg)
        self.in_ids[1:].copy_(ids)
        self.in_w[1:].copy_(w)

    def _capture(self):
        saved = [self.in_ids.clone(), self.in_w.clone()]
        super()._capture()
        self.in_ids.copy_(saved[0])
        self.in_w.copy_(saved[1])

    @torch.no_grad()
    def prefill(self, prompt: list[int]) -> int:
        self.in_ids.fill_(self.scfg.mask_token_id)  # no carry from the previous sequence
        self.in_w.zero_()
        self.in_w[:, 0] = 1
        return super().prefill(prompt)
