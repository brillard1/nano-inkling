"""Model configuration of Inkling 2 Mini and where its files are.

Inkling 2 Mini is a *looped* transformer: a prelude of 6 layers, a core of 12 layers that runs 3 times with the same
weights, and a coda of 6 layers. Every run of a layer is a *visit*; a token makes 6 + 3 * 12 + 6 = 48 visits, and each
visit keeps its own K/V cache.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class InklingConfig:
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    hidden_size: int = 2304
    num_layers: int = 24
    n_heads: int = 24
    n_kv_heads: int = 8
    head_dim: int = 128
    swa_n_heads: int = 24
    swa_n_kv_heads: int = 8
    swa_head_dim: int = 128
    sliding_window: int = 1024
    # learned relative-position bias: d_rel features per head, over the last rel_extent keys (global layers)
    d_rel: int = 16
    rel_extent: int = 1024
    # global layers scale q by 1 + alpha * log(position / n_floor) beyond n_floor tokens
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    qk_clip: float = 22.627416997969522
    rel_clip: float = 8.0
    rms_norm_eps: float = 1e-6
    conv_kernel_size: int = 4
    # mixture of experts: sigmoid router, top-8 of 128
    n_experts: int = 128
    top_k: int = 8
    moe_dim: int = 1152
    route_scale: float = 8.0
    gate_softcap: float = 4.0
    up_softcap: float = 25.0
    logit_softcap: float = 30.0
    # attention residuals: a layer's input attends over the outputs of earlier blocks of block_size layers
    block_size: int = 6
    # the loop: layers loop_start .. loop_end - 1 run n_passes times
    loop_start: int = 6
    loop_end: int = 18
    n_passes: int = 3
    gate_rank: int = 64
    # every 6th layer (5, 11, 17, 23) attends globally; the rest use a sliding window
    sliding_layers: list[bool] = field(default_factory=lambda: [(i + 1) % 6 != 0 for i in range(24)])

    @classmethod
    def from_json(cls, path: str | Path) -> "InklingConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, d: dict) -> "InklingConfig":
        d = d.get("text_config", d)
        loop = d.get("loop_config", {})
        n = d["num_hidden_layers"]
        if "layer_types" in d:
            sliding = [t == "hybrid_sliding" for t in d["layer_types"]]
        elif "local_layer_ids" in d:
            sliding = [i in d["local_layer_ids"] for i in range(n)]
        else:
            sliding = [(i + 1) % 6 != 0 for i in range(n)]
        return cls(vocab_size=d["vocab_size"], unpadded_vocab_size=d["unpadded_vocab_size"],
                   hidden_size=d["hidden_size"], num_layers=n, n_heads=d["num_attention_heads"],
                   n_kv_heads=d["num_key_value_heads"], head_dim=d["head_dim"],
                   swa_n_heads=d["swa_num_attention_heads"], swa_n_kv_heads=d["swa_num_key_value_heads"],
                   swa_head_dim=d["swa_head_dim"], sliding_window=d["sliding_window_size"], d_rel=d["d_rel"],
                   rel_extent=d["rel_extent"], log_scaling_n_floor=d["log_scaling_n_floor"],
                   log_scaling_alpha=d["log_scaling_alpha"], qk_clip=d["qk_l2_clip_threshold"],
                   rel_clip=d["rel_l2_clip_threshold"], rms_norm_eps=d["rms_norm_eps"],
                   conv_kernel_size=d.get("sconv_kernel_size", 4), n_experts=d["n_routed_experts"],
                   top_k=d["num_experts_per_tok"], moe_dim=d["intermediate_size"], route_scale=d["route_scale"],
                   gate_softcap=d["mlp_gate_softcap"], up_softcap=d["mlp_up_softcap"],
                   logit_softcap=d["final_logit_softcapping"], block_size=d["n_layers_per_attn_res_block"],
                   loop_start=loop.get("core_start", 6), loop_end=loop.get("core_end", 18),
                   n_passes=loop.get("num_passes", 3), gate_rank=loop.get("gate_rank", 64), sliding_layers=sliding)

    def attn_shape(self, layer: int) -> tuple[int, int, int]:
        if self.sliding_layers[layer]:
            return self.swa_n_heads, self.swa_n_kv_heads, self.swa_head_dim
        return self.n_heads, self.n_kv_heads, self.head_dim

    @property
    def core_layers(self) -> range:
        return range(self.loop_start, self.loop_end)

    @property
    def n_blocks(self) -> int:
        return -(-self.num_layers // self.block_size)

    def blocks_before(self, layer: int) -> int:
        return -(-layer // self.block_size)

    def visit_plan(self) -> list[tuple[int, int]]:
        """(layer, pass) of every visit in execution order; prelude and coda visits have pass 0."""
        prelude = [(layer, 0) for layer in range(self.loop_start)]
        core = [(layer, p) for p in range(1, self.n_passes + 1) for layer in self.core_layers]
        coda = [(layer, 0) for layer in range(self.loop_end, self.num_layers)]
        return prelude + core + coda

    def visit_index(self, layer: int, pass_: int = 0) -> int:
        if layer < self.loop_start:
            return layer
        n_core = self.loop_end - self.loop_start
        if layer < self.loop_end:
            return self.loop_start + (pass_ - 1) * n_core + (layer - self.loop_start)
        return layer + (self.n_passes - 1) * n_core


CHECKPOINT_FILE = "model-00001-of-00001.safetensors"


def snapshot_path(model: str) -> Path:
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(model, "config.json", local_files_only=True)).parent


def checkpoint_file(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_dir():
        return path
    ckpt = path / CHECKPOINT_FILE
    return ckpt if ckpt.exists() else path / "model.safetensors"


def load_config(path: Path, overrides: dict | None = None) -> InklingConfig:
    cfg = InklingConfig.from_json(path / "config.json")
    for key, value in (overrides or {}).items():
        setattr(cfg, key, value)
    return cfg


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))
