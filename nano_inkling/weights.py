"""Load the Inkling 2 Mini checkpoint from safetensors.

The experts are NVFP4 (layers 0-19) or MXFP8 (20-23). This gives a bf16 state dict named as in transformers, or the
experts still quantized for our kernels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from safetensors import safe_open

from nano_inkling.config import CHECKPOINT_FILE

TEXT_PREFIX = "model.language_model."
UNPADDED_VOCAB_SIZE = 200_058  # config.text_config.unpadded_vocab_size
SKIPPED_PREFIXES = ("model.visual.",)

# kept in fp32 by transformers (_keep_in_fp32_modules_strict); matched by substring
FP32_MODULES = (
    "e_score_correction_bias",
    "mlp.gate.weight",
    "post_attention_convolution",
    "post_mlp_convolution",
    "sconv.conv1d",
    "attention_input",
    "mlp_input",
    "final_input",
    "message_input",
    "message_gate_proj",
    "forget_gate_proj",
)

# checkpoint name -> transformers name, applied in order
_RENAMES = [
    (r"^embed\.weight$", "embed_tokens.weight"), (r"^embed_norm\.", "embed_tokens.embed_norm."),
    (r"^attn_res\.mlp_queries\.(\d+)$", r"layers.\1.mlp_input.query"),
    (r"^attn_res\.output_query$", "final_input.query"),
    (r"\.attn\.wq_du\.", ".self_attn.q_proj.linear."),
    (r"\.attn\.wk_dv\.", ".self_attn.k_proj.linear."),
    (r"\.attn\.wv_dv\.", ".self_attn.v_proj.linear."),
    (r"\.attn\.([kv])_sconv\.weight$", r".self_attn.\1_proj.sconv.conv1d.weight"),
    (r"\.attn\.([kv])_sconv\.static_w$", r".self_attn.\1_proj.sconv.static_weight"),
    (r"\.attn\.([kv])_sconv\.weight_proj$", r".self_attn.\1_proj.sconv.weight_proj.weight"),
    (r"\.attn\.rel_logits_proj\.proj$", ".self_attn.relative_position_bias.proj"),
    (r"\.attn\.wr_du\.", ".self_attn.relative_position_bias.linear."),
    (r"\.attn\.q_l2_clip\.", ".self_attn.q_proj.norm."),
    (r"\.attn\.rel_l2_clip\.", ".self_attn.relative_position_bias.norm."),
    (r"\.attn\.wo_ud\.", ".self_attn.o_proj.linear."),
    (r"\.attn\.gate_attn\.", ".self_attn.o_proj.gate_proj."),
    (r"\.attn\.attn_sink_proj\.", ".self_attn.sink_proj."),
    (r"\.attn_sconv\.weight$", ".post_attention_convolution.conv1d.weight"),
    (r"\.mlp_sconv\.weight$", ".post_mlp_convolution.conv1d.weight"),
    (r"\.attn_norm\.", ".input_layernorm."), (r"\.mlp_norm\.", ".post_attention_layernorm."),
    (r"\.([qkv])_input_norm\.", r".\1_input_layernorm."),
    (r"\.mlp\.gate\.bias$", ".mlp.gate.e_score_correction_bias"),
    (r"\.controllers\.attn\.", ".q_message_gate."),
    (r"\.controllers\.(k|v|mlp)\.", r".\1_message_gate."),
    (r"_message_gate\.down_weight$", "_message_gate.down_proj.weight"),
    (r"_message_gate\.gain_weight$", "_message_gate.message_gate_proj.weight"),
    (r"_message_gate\.forget_weight$", "_message_gate.forget_gate_proj.weight")
]


def rename(ckpt_name: str) -> str:
    if ckpt_name == "model.llm.unembed.weight":
        return "lm_head.weight"
    name = ckpt_name.removeprefix("model.llm.")
    m = re.fullmatch(r"attn_res\.attn_queries\.(\d+)", name)
    if m:  # attn_queries[i] feeds layer i + 1
        return f"{TEXT_PREFIX}layers.{int(m.group(1)) + 1}.attention_input.query"
    for pattern, replacement in _RENAMES:
        name = re.sub(pattern, replacement, name)
    return TEXT_PREFIX + name


def target_dtype(name: str) -> torch.dtype:
    return torch.float32 if any(module in name for module in FP32_MODULES) else torch.bfloat16


# e2m1 code -> value (bit 3 = sign); codes 8-15 are 0-7 negated
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                           dtype=torch.float32)


def dequant_nvfp4(packed: torch.Tensor, block_scale: torch.Tensor, global_scale: torch.Tensor,
                  out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    codes = packed.to(torch.uint8).long()
    low, high = codes & 0xF, codes >> 4
    values = E2M1_VALUES.to(packed.device)[torch.stack((low, high), dim=-1)]  # (..., rows, cols // 2, 2)
    values = values.reshape(*block_scale.shape, 16)
    values = values * block_scale.float()[..., None]
    values = values * global_scale.float().reshape(*global_scale.shape, *([1] * 3))
    return values.reshape(*packed.shape[:-1], packed.shape[-1] * 2).to(out_dtype)


def dequant_mxfp8(data: torch.Tensor, block_scale_e8m0: torch.Tensor,
                  out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """e4m3 * 2^(e8m0 - 127), one scale per 32 inputs of a row (not 32x32 as the config says)."""
    values = data.float().reshape(*block_scale_e8m0.shape, 32)
    values = values * torch.exp2(block_scale_e8m0.float() - 127)[..., None]
    return values.reshape(data.shape).to(out_dtype)


@dataclass
class NVFP4Weight:
    """(E, N, K) stack of NVFP4 matrices.

    packed uint8 (E, N, K/2), block_scale e4m3 (E, N, K/16), global_scale fp32 (E,).
    """

    packed: torch.Tensor
    block_scale: torch.Tensor
    global_scale: torch.Tensor
    tiled: bool = False

    def rowmajor(self, experts=slice(None)) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.tiled:
            return self.packed[experts], self.block_scale[experts]
        return untile_nvfp4(self.packed[experts], self.block_scale[experts])

    def dequant(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequant_nvfp4(*self.rowmajor(), self.global_scale, out_dtype)


# Tiled NVFP4 layout read by the decode kernels, made once at load, in place:
#     packed      [row // 16][k // 128][row % 16][64 bytes]
#     block_scale [row // 16][k // 128][row % 16][8 scales]
# Within each int32 word of 8 codes the bits are moved to BIT_POS, so decoding to fp16 is cheap.

TILE_ROWS, TILE_K = 16, 128
BIT_POS = {3: (15, 9), 7: (31, 25), 2: (12, 6), 6: (28, 22), 1: (13, 0), 5: (29, 16), 0: (14, 3), 4: (30, 19)}


def _move_bits(words: torch.Tensor, to_tiled: bool) -> torch.Tensor:
    q = words.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(q)
    for i, (sp, mp) in BIT_POS.items():
        if to_tiled:
            c = (q >> (4 * i)) & 0xF
            out |= ((c >> 3) << sp) | ((c & 7) << mp)
        else:
            out |= ((((q >> sp) & 1) << 3) | ((q >> mp) & 7)) << (4 * i)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32)


def tile_nvfp4_(w: NVFP4Weight) -> NVFP4Weight:
    """Reorder codes (blocks and bits) and scales into the tiled layout, in place."""
    E, N, hk = w.packed.shape
    if w.tiled or N % TILE_ROWS or hk % (TILE_K // 2):
        return w
    steps = hk // (TILE_K // 2)
    scale = w.block_scale.view(torch.uint8)
    for e in range(E):
        blocks = w.packed[e].view(N // TILE_ROWS, TILE_ROWS, steps, 64).transpose(1, 2).contiguous()
        w.packed[e].copy_(_move_bits(blocks.view(torch.int32), True).view(torch.uint8).view(N, hk))
        scale[e].copy_(scale[e].view(N // TILE_ROWS, TILE_ROWS, steps, 8).transpose(1, 2).reshape(N, hk // 8))
    w.tiled = True
    return w


def untile_nvfp4(packed: torch.Tensor, block_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    *lead, N, hk = packed.shape
    steps = hk // (TILE_K // 2)
    p = _move_bits(packed.contiguous().view(torch.int32), False).view(torch.uint8)
    p = p.reshape(*lead, N // TILE_ROWS, steps, TILE_ROWS, 64).transpose(-3, -2).reshape(packed.shape)
    s = block_scale.view(torch.uint8).reshape(*lead, N // TILE_ROWS, steps, TILE_ROWS, 8).transpose(-3, -2)
    return p, s.reshape(block_scale.shape).view(block_scale.dtype)


@dataclass
class MXFP8Weight:
    data: torch.Tensor
    block_scale: torch.Tensor

    def dequant(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequant_mxfp8(self.data, self.block_scale, out_dtype)


def deinterleave_rows(t: torch.Tensor) -> torch.Tensor:
    return torch.cat((t[:, 0::2], t[:, 1::2]), dim=1).contiguous()


def _read_expert(f, layer: int, which: str, deinterleave: bool, device,
                 tiled: bool = False) -> NVFP4Weight | MXFP8Weight:
    p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    fix = deinterleave_rows if (deinterleave and which == "w13") else (lambda t: t)
    weight, scale = fix(f.get_tensor(p)).to(device), fix(f.get_tensor(p + "_scale")).to(device)
    if weight.dtype == torch.uint8:
        amax, denominator = f.get_tensor(p + "_amax"), f.get_tensor(p + "_outer_scale_denominator")
        w = NVFP4Weight(weight, scale, (amax.float() / denominator.float()).to(device))
        return tile_nvfp4_(w) if tiled else w
    return MXFP8Weight(weight, scale)


def load_packed_experts(path: str | Path, device: str | torch.device = "cpu", deinterleave: bool = True,
                        tiled: bool = True) -> dict[int, dict[str, NVFP4Weight | MXFP8Weight]]:
    with safe_open(_checkpoint_file(path), framework="pt") as f:
        out = {}
        for layer in range(_num_layers(f)):
            out[layer] = {"gate_up": _read_expert(f, layer, "w13", deinterleave, device, tiled),
                          "down": _read_expert(f, layer, "w2", deinterleave, device, tiled)}
        return out


def _checkpoint_file(path: str | Path) -> Path:
    path = Path(path)
    return path / CHECKPOINT_FILE if path.is_dir() else path


def iter_bf16_tensors(path: str | Path, device: str | torch.device = "cpu", match_transformers: bool = True,
                      include_experts: bool = True) -> Iterator[tuple[str, torch.Tensor]]:
    with safe_open(_checkpoint_file(path), framework="pt") as f:
        names = [n for n in f.keys() if not n.startswith(SKIPPED_PREFIXES)]
        for name in names:
            if ".mlp.experts." in name or name.startswith("model.llm.middle_cycle_cross_pass_"):
                continue
            new = rename(name)
            tensor = f.get_tensor(name)
            if new == "lm_head.weight":
                tensor = tensor[:UNPADDED_VOCAB_SIZE]
            yield new, tensor.to(device=device, dtype=target_dtype(new)).contiguous()

        # message queries: (2n, H) + (2n, H) -> (n, 4, H), order q, k, v, mlp
        q_mlp = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").unflatten(0, (-1, 2))
        k_v = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
        merged = torch.cat((q_mlp[:, :1], k_v, q_mlp[:, 1:]), dim=1)
        yield (TEXT_PREFIX + "message_input.query", merged.to(device=device, dtype=torch.float32).contiguous())
        if not include_experts:
            return
        for layer in range(_num_layers(f)):
            for which, target in (("w13", "gate_up_proj"), ("w2", "down_proj")):
                w = _read_expert(f, layer, which, deinterleave=True, device=device)
                if match_transformers and isinstance(w, NVFP4Weight):
                    w.global_scale = _transformers_global_scale(f, layer, which).to(device)
                out = torch.empty(*w.block_scale.shape[:2], _cols(w), dtype=torch.bfloat16, device=device)
                for e in range(0, out.shape[0], 8):
                    out[e : e + 8] = _dequant_slice(w, slice(e, e + 8))
                yield f"{TEXT_PREFIX}layers.{layer}.mlp.experts.{target}", out


def _num_layers(f) -> int:
    return 1 + max(int(m.group(1)) for n in f.keys() if (m := re.match(r"model\.llm\.layers\.(\d+)\.", n)))


def _cols(w: NVFP4Weight | MXFP8Weight) -> int:
    return w.packed.shape[-1] * 2 if isinstance(w, NVFP4Weight) else w.data.shape[-1]


def _dequant_slice(w: NVFP4Weight | MXFP8Weight, s: slice) -> torch.Tensor:
    if isinstance(w, NVFP4Weight):
        return dequant_nvfp4(*w.rowmajor(s), w.global_scale[s])
    return dequant_mxfp8(w.data[s], w.block_scale[s])


def _transformers_global_scale(f, layer: int, which: str) -> torch.Tensor:
    p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    amax = f.get_tensor(p + "_amax").to(torch.bfloat16).float()
    denominator = f.get_tensor(p + "_outer_scale_denominator").to(torch.bfloat16).float()
    return amax / denominator


def load_bf16_state_dict(path: str | Path, device: str | torch.device = "cpu",
                         match_transformers: bool = True) -> dict[str, torch.Tensor]:
    return dict(iter_bf16_tensors(path, device, match_transformers))
