"""DSpark drafter of Inkling 2 Mini (mtp.safetensors) in plain PyTorch, batch 1.

Numerics follow vLLM's dspark.py, including where values are rounded to bf16.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from nano_inkling.kernels.drafter_ops import BlockAttention, MarkovStep
from nano_inkling.kernels.gemv import gemv as _gemv
from nano_inkling.reference import rms_norm

gemv = torch.compiler.disable(_gemv)
# vocabulary rows per fp64 block when hidden_out is folded into the LM head
FOLD_ROWS = 4096


@dataclass
class DrafterConfig:
    hidden_size: int = 2304
    num_layers: int = 3
    n_heads: int = 24
    n_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    local_layers: tuple = (0, 2)
    sliding_window: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    target_layer_ids: tuple = (5, 23, 41, 48)
    logit_softcap: float = 30.0

    @classmethod
    def from_target_config(cls, path: Path) -> "DrafterConfig":
        d = json.loads((path / "config.json").read_text())
        m = d.get("mtp_config") or d.get("text_config", {}).get("mtp_config")
        assert m and m["markov_head_type"] == "rnn_hidden", "only the rnn_hidden Markov head is implemented"
        text = d.get("text_config", d)
        return cls(hidden_size=m["hidden_size"], num_layers=m["num_hidden_layers"], n_heads=m["num_attention_heads"],
                   n_kv_heads=m["num_key_value_heads"], head_dim=m["head_dim"],
                   intermediate_size=m["intermediate_size"], rms_norm_eps=m["rms_norm_eps"], rope_theta=m["rope_theta"],
                   local_layers=tuple(m["local_layer_ids"]), sliding_window=m["sliding_window_size"],
                   block_size=m["block_size"], markov_rank=m["markov_rank"],
                   target_layer_ids=tuple(m["target_layer_ids"]), logit_softcap=text["final_logit_softcapping"])

    def context_bytes(self, positions: int) -> int:
        """The context K/V cache (bf16) of a drafter that holds this many positions."""
        return 2 * self.num_layers * (positions + self.block_size) * self.n_kv_heads * self.head_dim * 2


def find_drafter_file(model_path: Path, drafter: str | None = None) -> Path:
    if drafter is None:
        return model_path / "mtp.safetensors"
    if Path(drafter).is_dir():
        return Path(drafter) / "mtp.safetensors"
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(drafter, "mtp.safetensors", local_files_only=True))


def rope(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=x.device) / dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    cos, sin = freqs.cos()[:, None, :], freqs.sin()[:, None, :]
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class Drafter:
    def __init__(self, cfg: DrafterConfig, file: Path, target_w: dict, max_seq_len: int, device):
        self.cfg, self.device = cfg, torch.device(device)
        with safe_open(str(file), "pt", device=str(device)) as f:
            w = {k: f.get_tensor(k) for k in f.keys()}
        assert all(t.dtype == torch.bfloat16 for t in w.values()), "the drafter file must be bf16 (as vLLM checks)"
        self.w = w
        self.embed = target_w["embed_tokens.weight"]
        self.embed_norm = target_w["embed_tokens.embed_norm.weight"]
        self.lm_head = target_w["lm_head.weight"]
        self.vocab = self.lm_head.shape[0]
        self.alpha = torch.softmax(w["fuse_weight"].float(), dim=-1)
        # hidden_out folded into lm_head in fp64, stored bf16: lm_head(hidden_out(o)) = o @ fold_w.T + fold_b
        hw, hb = w["markov_head.hidden_out.weight"].double(), w["markov_head.hidden_out.bias"].double()
        self.fold_w = torch.empty(self.vocab, cfg.markov_rank, device=device, dtype=torch.bfloat16)
        self.fold_b = torch.empty(self.vocab, device=device, dtype=torch.bfloat16)
        for a in range(0, self.vocab, FOLD_ROWS):
            head = self.lm_head[a : a + FOLD_ROWS].double()
            self.fold_w[a : a + FOLD_ROWS] = (head @ hw).to(torch.bfloat16)
            self.fold_b[a : a + FOLD_ROWS] = (head @ hb).to(torch.bfloat16)
        # fp32 GEMMs on bf16 values with an fp32 bias (vLLM addmm out_dtype=fp32)
        r = cfg.markov_rank
        rnn_w = w["markov_head.rnn_proj.weight"].float()
        self.rnn_w_step, self.rnn_w_ctx = (rnn_w[:, : 2 * r].contiguous(), rnn_w[:, 2 * r :].contiguous())
        self.rnn_b = w["markov_head.rnn_proj.bias"].float()
        self.mstep = MarkovStep(cfg.markov_rank, self.vocab, cfg.logit_softcap, device)
        self.drafts = torch.zeros(cfg.block_size - 1, dtype=torch.long, device=device)
        self.conf = torch.zeros(cfg.block_size - 1, device=device)
        L = range(cfg.num_layers)

        def cat(layer, kind, names, suffix=""):
            return torch.cat([w[f"layers.{layer}.{kind}.{n}_proj{suffix}.weight"] for n in names])

        self.fused = {"qkv": [cat(i, "self_attn", ("q", "k", "v")) for i in L],
                      "gate_up": [cat(i, "mlp", ("gate", "up")) for i in L],
                      "kv_ctx": [cat(i, "self_attn", ("k", "v"), "_ctx") for i in L]}
        self.block_attn = torch.compiler.disable(
            BlockAttention(cfg.block_size, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, self.device))
        self.backbone_fn = self.backbone
        self.context_fn = None

        # context K/V [max_seq_len + block_size, kv_heads, head_dim]; the last block_size rows hold the block's K/V
        self.max_seq_len = S = max_seq_len
        T = cfg.block_size
        shape = (S + T, cfg.n_kv_heads, cfg.head_dim)
        self.ctx_k = [torch.zeros(shape, device=device, dtype=torch.bfloat16) for _ in range(cfg.num_layers)]
        self.ctx_v = [torch.zeros(shape, device=device, dtype=torch.bfloat16) for _ in range(cfg.num_layers)]
        self.block_offsets = torch.arange(T, device=device)

    def compile_backbone(self) -> None:
        self.backbone_fn = torch.compile(self.backbone, dynamic=False, fullgraph=False)
        self.context_fn = torch.compile(self._add_context, dynamic=False, fullgraph=False)

    def mix(self, feats: Tensor, row: int, norm_w: Tensor) -> Tensor:
        a = self.alpha[row]
        mixed = sum(feats[:, j].float() * a[j] for j in range(feats.shape[1]))
        mixed = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
        return (mixed * norm_w.float()).to(torch.bfloat16)

    @torch.no_grad()
    def add_context(self, feats: Tensor, pos: Tensor) -> None:
        if self.context_fn is not None and feats.shape[0] == self.cfg.block_size:
            return self.context_fn(feats, pos)
        return self._add_context(feats, pos)

    def _add_context(self, feats: Tensor, pos: Tensor) -> None:
        cfg = self.cfg
        T, kv = feats.shape[0], cfg.n_kv_heads * cfg.head_dim
        for l in range(cfg.num_layers):
            p = f"layers.{l}."
            c = self.mix(feats, l, self.w[p + "dflare_norm.weight"])
            k, v = gemv(c, self.fused["kv_ctx"][l]).split([kv, kv], -1)
            k, v = (k.reshape(T, cfg.n_kv_heads, cfg.head_dim), v.reshape(T, cfg.n_kv_heads, cfg.head_dim))
            k = rope(rms_norm(k, self.w[p + "self_attn.k_norm_ctx.weight"], cfg.rms_norm_eps), pos, cfg.rope_theta)
            self.ctx_k[l].index_copy_(0, pos, k)
            self.ctx_v[l].index_copy_(0, pos, v)

    def attention(self, l: int, x: Tensor, p: Tensor) -> Tensor:
        cfg, w = self.cfg, self.w
        pre = f"layers.{l}.self_attn."
        T, H, KV, hd = x.shape[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        pos = p + self.block_offsets[:T]
        q, k, v = gemv(x, self.fused["qkv"][l]).split([H * hd, KV * hd, KV * hd], -1)
        q, k, v = q.reshape(T, H, hd), k.reshape(T, KV, hd), v.reshape(T, KV, hd)
        # per-head RMSNorm rounded to bf16, then RoPE in fp32
        q = rope(rms_norm(q, w[pre + "q_norm.weight"], cfg.rms_norm_eps), pos, cfg.rope_theta)
        k = rope(rms_norm(k, w[pre + "k_norm.weight"], cfg.rms_norm_eps), pos, cfg.rope_theta)
        keys, values = self.ctx_k[l], self.ctx_v[l]
        keys[-T:], values[-T:] = k, v
        window = cfg.sliding_window if l in cfg.local_layers else 0
        return self.lin(self.block_attn(q, keys, values, p, window), w[pre + "o_proj.weight"])

    def mlp(self, l: int, x: Tensor) -> Tensor:
        pre = f"layers.{l}.mlp."
        gate, up = gemv(x, self.fused["gate_up"][l]).chunk(2, -1)
        return self.lin((F.silu(gate.float()) * up.float()).to(torch.bfloat16), self.w[pre + "down_proj.weight"])

    def lin(self, x: Tensor, w: Tensor) -> Tensor:
        return gemv(x, w)

    def backbone(self, anchor: Tensor, p: Tensor) -> Tensor:
        """[anchor, 7 masks] at positions p..p+7 -> final-norm hidden [8, D] bf16."""
        cfg, w, eps = self.cfg, self.w, self.cfg.rms_norm_eps
        x = w["mask_embed"].expand(cfg.block_size, -1).clone()
        x[0] = rms_norm(F.embedding(anchor, self.embed), self.embed_norm, eps)
        # residual stored bf16; the norm reads the unrounded fp32 sum (vLLM fused add + RMSNorm)
        residual = x
        h = rms_norm(x, w["layers.0.input_layernorm.weight"], eps)
        for l in range(cfg.num_layers):
            if l > 0:
                s = residual.float() + h.float()
                residual = s.to(torch.bfloat16)
                h = rms_norm(s, w[f"layers.{l}.input_layernorm.weight"], eps).bfloat16()
            a = self.attention(l, h, p)
            s = residual.float() + a.float()
            residual = s.to(torch.bfloat16)
            h = self.mlp(l, rms_norm(s, w[f"layers.{l}.post_attention_layernorm.weight"], eps).bfloat16())
        s = residual.float() + h.float()
        return rms_norm(s, w["norm.weight"], eps).bfloat16()

    @torch.no_grad()
    def propose(self, anchor: Tensor, p: Tensor, feat_last: Tensor) -> Tensor:
        h = self.backbone_fn(anchor, p)[1:]
        return self.markov_head(h, anchor, feat_last)

    def markov_head(self, h: Tensor, anchor: Tensor, feat_last: Tensor) -> Tensor:
        cfg, w = self.cfg, self.w
        base = self.lin(h, self.lm_head)
        f_rnn = self.mix(feat_last[None], -1, w["markov_head.dflare_norm.weight"])
        ctx = torch.cat([h, f_rnn.expand_as(h)], -1).float() @ self.rnn_w_ctx.T + self.rnn_b
        w1 = w["markov_head.markov_w1.weight"]
        # fused kernels, bit-identical to markov_loop_torch
        m, r = self.mstep, cfg.markov_rank
        m.inp[:, :r].zero_()
        m.inp[:, r:].copy_(F.embedding(anchor, w1))
        for k in range(cfg.block_size - 1):
            raw = m.inp @ self.rnn_w_step.T
            latent = m.gate(raw, ctx[k])
            # fp32 GEMV + bias, rounded once (as cuBLAS's fused bias)
            bias = (gemv(latent, self.fold_w, out_dtype=torch.float32) + self.fold_b.float()).to(torch.bfloat16)
            m.pick(base[k], bias, self.drafts[k : k + 1], w1, self.conf[k : k + 1])
        return self.drafts


def load_drafter(eng, drafter: str | None = None, max_seq_len: int | None = None) -> Drafter:
    """max_seq_len: positions the drafter's context holds (default and at most the engine's)."""
    cfg = DrafterConfig.from_target_config(eng.path)
    assert eng.cfg.n_passes == 3 and len(eng.plan) == cfg.target_layer_ids[-1], (
        "the drafter reads features at fixed layer visits: run the target with its 3 loop passes")
    S = min(eng.max_seq_len, max_seq_len or eng.max_seq_len)
    return Drafter(cfg, find_drafter_file(eng.path, drafter), eng.reference.w, S, eng.device)
