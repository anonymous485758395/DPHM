#!/usr/bin/env python3
"""
amber_head_mean_replacement_metrics.py

Mean-replacement intervention for selected attention heads, followed by
per-token MLP activation / attention DSC / MLP-neuron DSC measurement.

For each selected head (layer l, head h), the attention head contribution in
residual space is replaced with the mean contribution of the remaining H-1 heads:

    o_h <- (1 / (H - 1)) * sum_{h' != h} o_{h'}

The intervention is applied during a real model forward pass for the prompt plus
the generated prefix at each labeled token's prediction time. Metrics are saved
per selected head. For each metric, the script also saves:

    delta = baseline - intervention

Baseline files are expected to be produced by:
  - amber_mlp_activation.py
  - amber_dsc_attn.py
  - amber_dsc_mlp_per_sample.py

Usage:
    python amber_head_mean_replacement_metrics.py \
      --output_dir /dataset/data/chair_500_analysis/logit_proj/head_mean_replace_metrics \
      --n_samples 5

Notes:
  - This script is intentionally exact rather than purely offline: downstream
    layers see the intervened residual stream.
  - Outputs are large. Use --n_samples/--sample_id first to smoke-test.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import types
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


NUM_LAYERS = 32
N_HEADS = 32
HEAD_DIM = 128
HIDDEN_DIM = 4096
MLP_DIM = 11008

AMBER_QUESTION = "Please describe this image in detail."
IMAGE_TOKEN_INDEX = -200

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_DTYPE = torch.float16 if _DEVICE.type == "cuda" else torch.float32


# ── Loading helpers ───────────────────────────────────────────────────────────

def load_label_data(label_json: Path) -> List[dict]:
    import json
    with open(label_json) as f:
        return json.load(f)["data"]


def load_component_pt(sid: int, hs_dir: Path) -> Optional[dict]:
    """Full component state is required because we need compressed input_ids."""
    for prefix in ("component_AMBER_Original", "component_GQA_Original"):
        p = hs_dir / f"{prefix}_id{sid}.pt"
        if p.exists():
            return torch.load(p, map_location="cpu", weights_only=False)
    return None


def group_tokens_by_word(item: dict, output_ids: torch.Tensor):
    token_texts = item["all_token_texts"]
    space = "▁"

    def _find(indices):
        wmap: Dict[str, List[Tuple[int, int]]] = {}
        idx_set = set(i for i in indices if i is not None)
        i, n = 0, len(token_texts)
        while i < n:
            if i not in idx_set:
                i += 1
                continue
            j = i
            while (
                j + 1 < n
                and (j + 1) in idx_set
                and not token_texts[j + 1].startswith(space)
            ):
                j += 1
            word = "".join(t.lstrip(space) for t in token_texts[i:j + 1]).lower()
            wmap.setdefault(word, []).append((i, int(output_ids[i].item())))
            i = j + 1
        return wmap

    return _find(item["hallu_token_indices"]), _find(item["truth_token_indices"])


def load_selected_heads(csv_path: Path, top_n_each: int) -> List[dict]:
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "direction": row["direction"],
                "rank": int(row["rank"]),
                "layer": int(row["layer"]),
                "head": int(row["head"]),
                "overall": float(row.get("overall", 0.0)),
                "dominant_src": row.get("dominant_src", ""),
            })

    selected = []
    for direction in ("negative", "positive"):
        sub = [r for r in rows if r["direction"] == direction]
        sub.sort(key=lambda r: r["rank"])
        selected.extend(sub[:top_n_each])
    return selected


def load_random_heads(csv_path: Path, n_random: int, seed: int) -> List[dict]:
    """
    Exclude all (layer, head) pairs present in csv_path, then randomly sample
    n_random pairs from the remaining NUM_LAYERS × N_HEADS candidates.
    Returns head dicts with direction='random'.
    """
    excluded: set = set()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            excluded.add((int(row["layer"]), int(row["head"])))

    candidates = [
        (l, h)
        for l in range(NUM_LAYERS)
        for h in range(N_HEADS)
        if (l, h) not in excluded
    ]

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(candidates), size=min(n_random, len(candidates)), replace=False)
    chosen = sorted([candidates[i] for i in chosen_idx])   # sort for determinism

    return [
        {
            "direction": "random",
            "rank": 0,
            "layer": l,
            "head": h,
            "overall": 0.0,
            "dominant_src": "",
        }
        for l, h in chosen
    ]


def get_coco_image(item: dict, image_dir: Path) -> Image.Image:
    coco_id = int(item["coco_image_id"])
    p = image_dir / f"COCO_val2014_{coco_id:012d}.jpg"
    if not p.exists():
        raise FileNotFoundError(f"COCO image not found: {p}")
    return Image.open(p).convert("RGB")


def load_llava(model_path: str, device_map: str):
    import sys as _sys
    _mi = Path(__file__).resolve().parents[1]
    if str(_mi) not in _sys.path:
        _sys.path.insert(0, str(_mi))
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path,
        None,
        get_model_name_from_path(model_path),
        device_map=device_map,
    )
    model.eval()
    return tokenizer, model, image_processor


def process_llava_image(image: Image.Image, image_processor, model_config: object) -> torch.Tensor:
    from llava.mm_utils import process_images
    return process_images([image], image_processor, model_config)[0]


# ── Baseline alignment ────────────────────────────────────────────────────────

def _load_npz(path: Path) -> dict:
    return dict(np.load(path, allow_pickle=True))


def _index_by_sid_pos(data: dict, tag: str) -> Dict[Tuple[int, int], int]:
    sids = data[f"sample_id_{tag}"]
    poss = data[f"token_pos_{tag}"]
    return {(int(s), int(p)): i for i, (s, p) in enumerate(zip(sids, poss))}


class Baselines:
    def __init__(self, activation_npz: Path, attn_npz: Path, mlp_npz: Path):
        self.act = _load_npz(activation_npz)
        self.attn = _load_npz(attn_npz)
        self.mlp = _load_npz(mlp_npz)
        self.idx = {
            "act": {t: _index_by_sid_pos(self.act, t) for t in ("hallu", "truth")},
            "attn": {t: _index_by_sid_pos(self.attn, t) for t in ("hallu", "truth")},
            "mlp": {t: _index_by_sid_pos(self.mlp, t) for t in ("hallu", "truth")},
        }

    def get(self, tag: str, sid: int, pos: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (int(sid), int(pos))
        ia = self.idx["act"][tag][key]
        it = self.idx["attn"][tag][key]
        im = self.idx["mlp"][tag][key]
        return (
            self.act[f"act_{tag}"][ia],
            self.attn[f"dsc_attn_{tag}"][it],
            self.mlp[f"dsc_{tag}"][im],
        )

    def entropy(self, tag: str, sid: int, pos: int) -> Tuple[np.ndarray, float, np.ndarray]:
        key = (int(sid), int(pos))
        ia = self.idx["act"][tag][key]
        it = self.idx["attn"][tag][key]
        im = self.idx["mlp"][tag][key]
        attn = self.attn[f"dsc_attn_{tag}"][it]
        return (
            self.act[f"entropy_{tag}"][ia],
            entropy_abs_1d(attn),
            self.mlp[f"entropy_{tag}"][im],
        )


# ── Math helpers ──────────────────────────────────────────────────────────────

def rms_norm_like_llama(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    input_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean()
    out = xf * torch.rsqrt(var + eps)
    return weight * out.to(input_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def entropy_abs_1d(x: np.ndarray) -> float:
    abs_vals = np.abs(x.astype(np.float64))
    total = abs_vals.sum()
    if total < 1e-12:
        return 0.0
    p = abs_vals / total
    return float(-(p * np.log(p + 1e-12)).sum())


def entropy_abs_lastdim(x: np.ndarray) -> np.ndarray:
    abs_vals = np.abs(x.astype(np.float32))
    totals = abs_vals.sum(axis=-1, keepdims=True)
    safe = np.where(totals < 1e-12, 1.0, totals)
    p = abs_vals / safe
    ent = -(p * np.log(p + 1e-12)).sum(axis=-1)
    ent = np.where(totals.squeeze(-1) < 1e-12, 0.0, ent)
    return ent.astype(np.float32)


# ── Attention mean-replacement patch ──────────────────────────────────────────

def _make_mean_replace_attention_forward(original_forward, target_head: int):
    """
    Patch LlamaAttention.forward for one module. Replacement is applied in
    residual space after each head's O-projection contribution is computed.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated; use `attention_mask` instead.",
                stacklevel=2,
            )

        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            # Fall back to the original implementation for uncommon tensor-parallel checkpoints.
            return original_forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                **kwargs,
            )

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError("LlamaAttention cache requires layer_idx.")
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.attention_dropout, training=self.training
        )
        attn_heads = torch.matmul(attn_weights, value_states)  # (B, H, T, dh)
        attn_heads = attn_heads.transpose(1, 2).contiguous()   # (B, T, H, dh)

        # Compute each head's residual-space contribution and replace target head.
        # o_proj.weight: (D_out, H * dh), chunks over input columns correspond to heads.
        o_weight = self.o_proj.weight.reshape(self.hidden_size, self.num_heads, self.head_dim)
        per_head = torch.einsum("bthd,ohd->btho", attn_heads, o_weight)

        h = int(target_head)
        target = per_head[:, :, h:h + 1, :]
        mean_other = (per_head.sum(dim=2, keepdim=True) - target) / float(self.num_heads - 1)
        per_head = per_head.clone()
        per_head[:, :, h:h + 1, :] = mean_other

        attn_output = per_head.sum(dim=2)
        if self.o_proj.bias is not None:
            attn_output = attn_output + self.o_proj.bias

        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value

    return forward


class MeanReplaceHead:
    def __init__(self, model, layer: int, head: int):
        self.model = model
        self.layer = int(layer)
        self.head = int(head)
        self.module = model.model.layers[self.layer].self_attn
        self.original = self.module.forward

    def __enter__(self):
        patched = _make_mean_replace_attention_forward(self.original, self.head)
        self.module.forward = types.MethodType(patched, self.module)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.module.forward = self.original
        return False


def _make_multi_head_replace_forward(original_forward, target_heads: List[int]):
    """Replace multiple heads in one layer simultaneously.
    All replacements are computed from the *original* per_head to avoid
    contamination between replaced heads.
    """
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated; use `attention_mask` instead.",
                stacklevel=2,
            )

        bsz, q_len, _ = hidden_states.size()
        if self.config.pretraining_tp > 1:
            return original_forward(
                hidden_states, attention_mask=attention_mask,
                position_ids=position_ids, past_key_value=past_key_value,
                output_attentions=output_attentions, use_cache=use_cache, **kwargs,
            )

        query_states = self.q_proj(hidden_states)
        key_states   = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states   = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError("LlamaAttention cache requires layer_idx.")
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states   = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_heads = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()

        o_weight = self.o_proj.weight.reshape(self.hidden_size, self.num_heads, self.head_dim)
        per_head = torch.einsum("bthd,ohd->btho", attn_heads, o_weight)

        # Compute all replacements from the *original* per_head, then apply at once.
        replacements = {}
        for h in target_heads:
            target = per_head[:, :, h:h + 1, :]
            replacements[h] = (per_head.sum(dim=2, keepdim=True) - target) / float(self.num_heads - 1)

        per_head = per_head.clone()
        for h, new_val in replacements.items():
            per_head[:, :, h:h + 1, :] = new_val

        attn_output = per_head.sum(dim=2)
        if self.o_proj.bias is not None:
            attn_output = attn_output + self.o_proj.bias

        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value

    return forward


class MultiMeanReplaceHead:
    """Context manager that simultaneously replaces heads across one or more layers."""

    def __init__(self, model, head_list: List[Tuple[int, int]]):
        # Group (layer, head) pairs by layer.
        from collections import defaultdict
        by_layer: Dict[int, List[int]] = defaultdict(list)
        for layer, head in head_list:
            by_layer[int(layer)].append(int(head))

        self.patches: List[Tuple] = []  # (module, original_forward, heads)
        for layer_idx, heads in by_layer.items():
            module = model.model.layers[layer_idx].self_attn
            self.patches.append((module, module.forward, heads))

    def __enter__(self):
        for module, original, heads in self.patches:
            if len(heads) == 1:
                patched = _make_mean_replace_attention_forward(original, heads[0])
            else:
                patched = _make_multi_head_replace_forward(original, heads)
            module.forward = types.MethodType(patched, module)
        return self

    def __exit__(self, *_):
        for module, original, _ in self.patches:
            module.forward = original
        return False


# ── Forward capture / metrics ─────────────────────────────────────────────────

def run_intervened_forward(
    model,
    input_ids: torch.Tensor,
    image_tensor: torch.Tensor,
    image_size: Tuple[int, int],
    layer: int,
    head: int,
    head_list: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
    """Return (embedding_last, post_attn_last[32], layer_out_last[32]) on CPU.
    If head_list is provided, uses MultiMeanReplaceHead instead of single-head patch.
    """
    post_attn = [None] * NUM_LAYERS
    layer_out = [None] * NUM_LAYERS

    def make_post_hook(idx: int):
        def hook(_module, args):
            tensor = args[0] if isinstance(args, tuple) else args
            post_attn[idx] = tensor[0, -1].detach().cpu()
        return hook

    def make_layer_hook(idx: int):
        def hook(_module, _args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            layer_out[idx] = tensor[0, -1].detach().cpu()
        return hook

    handles = []
    for idx, layer_mod in enumerate(model.model.layers):
        handles.append(layer_mod.post_attention_layernorm.register_forward_pre_hook(make_post_hook(idx)))
        handles.append(layer_mod.register_forward_hook(make_layer_hook(idx)))

    ctx = MultiMeanReplaceHead(model, head_list) if head_list is not None else MeanReplaceHead(model, layer, head)
    try:
        with ctx:
            with torch.inference_mode():
                out = model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device),
                    images=image_tensor.unsqueeze(0).to(device=input_ids.device, dtype=_MODEL_DTYPE),
                    image_sizes=[image_size],
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
    finally:
        for h in handles:
            h.remove()

    if any(x is None for x in post_attn) or any(x is None for x in layer_out):
        raise RuntimeError("forward capture incomplete")

    embedding_last = out.hidden_states[0][0, -1].detach().cpu()
    return embedding_last, post_attn, layer_out


def compute_metrics_from_capture(
    token_id: int,
    embedding_last: torch.Tensor,
    post_attn: List[torch.Tensor],
    layer_out: List[torch.Tensor],
    model,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Returns:
      activation     (L, MLP_DIM) float32
      attn_dsc       (L,) float32
      mlp_dsc        (L, MLP_DIM) float32
      act_entropy    (L,) float32
      attn_entropy   scalar float
      mlp_entropy    (L,) float32
      logit_wt       scalar array-ish not saved as metric entropy
    """
    dev = _DEVICE
    layers = model.model.layers
    gamma = model.model.norm.weight.detach().float().to(dev)

    h_states = [embedding_last] + layer_out
    h_L = h_states[NUM_LAYERS].to(dev).float()
    s_L = h_L.pow(2).mean().sqrt().clamp(min=1e-12)
    u_w = model.lm_head.weight[int(token_id)].detach().float().to(dev)
    P_wt = (gamma * u_w) / s_L
    logit_wt = float((h_L @ P_wt).detach().cpu())

    activation = np.zeros((NUM_LAYERS, MLP_DIM), dtype=np.float32)
    attn_dsc = np.zeros(NUM_LAYERS, dtype=np.float32)
    mlp_dsc = np.zeros((NUM_LAYERS, MLP_DIM), dtype=np.float32)

    for l in range(NUM_LAYERS):
        layer = layers[l]
        h_a = post_attn[l].to(dev, dtype=_MODEL_DTYPE)
        h_norm = rms_norm_like_llama(h_a, layer.post_attention_layernorm.weight)
        z_gate = layer.mlp.gate_proj(h_norm)
        z_up = layer.mlp.up_proj(h_norm)
        act = silu(z_gate) * z_up

        down_p = layer.mlp.down_proj.weight.detach().float().T @ P_wt
        dsc = act.float() * down_p

        activation[l] = act.float().detach().cpu().numpy()
        mlp_dsc[l] = dsc.detach().cpu().numpy()
        a_l = post_attn[l].float() - h_states[l].float()
        attn_dsc[l] = float((a_l.to(dev) @ P_wt).detach().cpu())

    act_entropy = entropy_abs_lastdim(activation)
    mlp_entropy = entropy_abs_lastdim(mlp_dsc)
    attn_entropy = entropy_abs_1d(attn_dsc)
    return activation, attn_dsc, mlp_dsc, act_entropy, attn_entropy, mlp_entropy, logit_wt


def make_context_input_ids(pt: dict, token_pos: int) -> Tuple[torch.Tensor, int, int]:
    input_ids = pt["input_ids"]
    if input_ids.dim() > 1:
        input_ids = input_ids.squeeze(0)
    oids = pt["output_ids"]
    if oids.dim() > 1:
        oids = oids.squeeze(0)
    gen_ids = oids[1:-1]
    token_id = int(gen_ids[token_pos].item())
    pred_step = -1 if token_pos == 0 else token_pos - 1
    if token_pos == 0:
        ctx = input_ids
    else:
        ctx = torch.cat([input_ids, gen_ids[:token_pos].cpu()], dim=0)
    return ctx.to(_DEVICE, dtype=torch.long).unsqueeze(0), token_id, pred_step


def save_head_npz(path: Path, head_meta: dict, arrays: dict) -> None:
    save_kw = {
        "head_order": np.array(int(head_meta["order"]), dtype=np.int32),
        "head_direction": np.array(str(head_meta["direction"])),
        "head_rank": np.array(int(head_meta["rank"]), dtype=np.int32),
        "head_layer": np.array(int(head_meta["layer"]), dtype=np.int32),
        "head_index": np.array(int(head_meta["head"]), dtype=np.int32),
        "head_overall": np.array(float(head_meta["overall"]), dtype=np.float32),
        "head_dominant_src": np.array(str(head_meta.get("dominant_src", ""))),
    }
    save_kw.update(arrays)
    np.savez_compressed(path, **save_kw)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--head_csv", type=Path,
                   default=Path("/dataset/data/chair_500_analysis/logit_proj/dsc_attn_out2/head_analysis/top20_heads_ablation.csv"))
    p.add_argument("--top_n_each", type=int, default=10,
                   help="Select this many negative heads and this many positive heads.")
    p.add_argument("--output_dir", type=Path,
                   default=Path("/dataset/data/chair_500_analysis/logit_proj/head_mean_replace_metrics"))
    p.add_argument("--hs_dir", type=Path,
                   default=Path("/dataset/data/chair_500_new/Generative_Task/component_state_logs"))
    p.add_argument("--label_json", type=Path,
                   default=Path("/dataset/data/chair_500_new/Generative_Task/AMBER_Original_v2_token_labels_fixed.json"))
    p.add_argument("--image_dir", type=Path,
                   default=Path("/dataset/vla_dataset/coco2014/val2014"))
    p.add_argument("--activation_baseline", type=Path,
                   default=Path("/dataset/data/chair_500_analysis/logit_proj/mlp_activation/mlp_activation.npz"))
    p.add_argument("--attn_baseline", type=Path,
                   default=Path("/dataset/data/chair_500_analysis/logit_proj/dsc_attn_out2/amber_attn_decomp.npz"))
    p.add_argument("--mlp_baseline", type=Path,
                   default=Path("/dataset/data/chair_500_analysis/logit_proj/dsc_mlp_per_sample/mlp_per_token.npz"))
    p.add_argument("--model_path", type=str, default="liuhaotian/llava-v1.5-7b")
    p.add_argument("--device_map", type=str, default="cuda",
                   help="Use a single-device map by default; device_map=auto can shard layers and break metric tensors.")
    p.add_argument("--n_samples", type=int, default=-1)
    p.add_argument("--sample_id", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--delta_only", action="store_true",
                   help="Save only baseline-minus-intervention deltas, not raw intervention arrays.")
    p.add_argument("--multi_head", action="store_true",
                   help="If set, intervene on all selected heads of each direction "
                        "(negative / positive) simultaneously in one forward pass, "
                        "saving one NPZ per direction instead of one per head.")
    p.add_argument("--random_heads", action="store_true",
                   help="If set, ignore --top_n_each and instead randomly sample "
                        "--n_random heads from those NOT present in --head_csv.")
    p.add_argument("--n_random", type=int, default=20,
                   help="Number of random heads to sample when --random_heads is set.")
    p.add_argument("--random_seed", type=int, default=42,
                   help="RNG seed for random head sampling.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if _DEVICE.type != "cuda":
        print("[WARN] CUDA is not available; this script will be extremely slow.")

    print("=== Loading selected heads ===")
    if args.random_heads:
        heads = load_random_heads(args.head_csv, args.n_random, args.random_seed)
        print(f"  Random mode: excluding CSV heads, sampled {len(heads)} from remaining "
              f"({NUM_LAYERS * N_HEADS} total − {NUM_LAYERS * N_HEADS - len(heads) - args.n_random} excluded)")
    else:
        heads = load_selected_heads(args.head_csv, args.top_n_each)
    for i, h in enumerate(heads):
        h["order"] = i
    print("  Selected:", ", ".join(
        f"{h['order']}:{h['direction']}#R{h['rank']}:L{h['layer']}H{h['head']}" for h in heads
    ))

    print("=== Loading baselines ===")
    baselines = Baselines(args.activation_baseline, args.attn_baseline, args.mlp_baseline)

    print("=== Loading labels ===")
    all_items = load_label_data(args.label_json)
    if args.sample_id != -1:
        target = [it for it in all_items if int(it["id"]) == int(args.sample_id)]
        if not target:
            raise ValueError(f"sample_id={args.sample_id} not found")
    elif args.n_samples != -1:
        target = all_items[: args.n_samples]
    else:
        target = all_items
    print(f"  Processing {len(target)} sample(s)")

    print("=== Loading model ===")
    _tokenizer, model, image_processor = load_llava(args.model_path, args.device_map)

    # Build list of (head_meta, head_list, out_path) jobs to run.
    # In single-head mode (default): one job per head.
    # In multi_head mode: one job per direction (negative / positive).
    jobs: List[Tuple[dict, Optional[List[Tuple[int, int]]], Path]] = []

    if args.multi_head:
        for direction in ("negative", "positive"):
            dir_heads = [h for h in heads if h["direction"] == direction]
            if not dir_heads:
                continue
            head_list = [(h["layer"], h["head"]) for h in dir_heads]
            heads_str = "_".join(f"L{h['layer']}H{h['head']}" for h in dir_heads)
            out_path = args.output_dir / f"multi_{direction}_top{len(dir_heads)}_{heads_str}.npz"
            meta = {
                "order": 0 if direction == "negative" else 1,
                "direction": direction,
                "rank": 0,
                "layer": -1,
                "head": -1,
                "overall": 0.0,
                "dominant_src": f"multi_{len(dir_heads)}_heads",
            }
            jobs.append((meta, head_list, out_path))
    else:
        for head_meta in heads:
            order = int(head_meta["order"])
            layer = int(head_meta["layer"])
            head  = int(head_meta["head"])
            rank_str = "NA" if head_meta["direction"] == "random" else f"{head_meta['rank']:02d}"
            out_path = args.output_dir / (
                f"head_{order:02d}_{head_meta['direction']}_"
                f"rank{rank_str}_L{layer:02d}_H{head:02d}.npz"
            )
            jobs.append((head_meta, None, out_path))

    for head_meta, head_list, out_path in jobs:
        layer = int(head_meta["layer"])
        head  = int(head_meta["head"])

        if out_path.exists() and not args.overwrite:
            print(f"\n[SKIP] exists: {out_path}")
            continue

        if head_list is not None:
            desc_str = f"multi {head_meta['direction']} ({len(head_list)} heads)"
        else:
            desc_str = f"Head {head_meta['order']:02d}: {head_meta['direction']} rank={head_meta['rank']} L{layer}H{head}"
        print(f"\n=== {desc_str} ===")

        accum = {
            tag: {
                "act_delta": [], "act_entropy_delta": [], "act_entropy_interv": [],
                "attn_delta": [], "attn_entropy_delta": [], "attn_entropy_interv": [],
                "mlp_delta": [], "mlp_entropy_delta": [], "mlp_entropy_interv": [],
                "sample_id": [], "token_pos": [], "pred_step": [], "word": [], "w_hat_t": [],
                "logit_wt_interv": [],
                "act_interv": [], "attn_interv": [], "mlp_interv": [],
            }
            for tag in ("hallu", "truth")
        }

        tqdm_desc = f"multi_{head_meta['direction']}" if head_list else f"L{layer}H{head}"
        skipped = 0
        for item in tqdm(target, desc=tqdm_desc):
            sid = int(item["id"])
            pt = load_component_pt(sid, args.hs_dir)
            if pt is None or "input_ids" not in pt:
                skipped += 1
                continue

            try:
                image = get_coco_image(item, args.image_dir)
                image_tensor = process_llava_image(image, image_processor, model.config)
                oids = pt["output_ids"]
                if oids.dim() > 1:
                    oids = oids.squeeze(0)
                gen_ids = oids[1:-1]
                hallu_wmap, truth_wmap = group_tokens_by_word(item, gen_ids)
            except Exception as e:
                print(f"  [SKIP] id={sid}: {e}")
                skipped += 1
                continue

            def proc(tag: str, wmap):
                for word, occs in wmap.items():
                    for pos, _tid in occs:
                        try:
                            ctx_ids, token_id, pred_step = make_context_input_ids(pt, pos)
                            emb_last, post_attn, layer_out = run_intervened_forward(
                                model, ctx_ids, image_tensor, image.size,
                                layer, head, head_list=head_list
                            )
                            act_i, attn_i, mlp_i, act_ent_i, attn_ent_i, mlp_ent_i, logit_i = (
                                compute_metrics_from_capture(
                                    token_id, emb_last, post_attn, layer_out, model
                                )
                            )
                            act_b, attn_b, mlp_b = baselines.get(tag, sid, pos)
                            act_ent_b, attn_ent_b, mlp_ent_b = baselines.entropy(tag, sid, pos)
                        except Exception as e:
                            print(f"  [ERR] id={sid} tag={tag} word={word!r} pos={pos}: {e}")
                            continue

                        dst = accum[tag]
                        dst["act_delta"].append((act_b.astype(np.float32) - act_i).astype(np.float16))
                        dst["attn_delta"].append((attn_b.astype(np.float32) - attn_i).astype(np.float32))
                        dst["mlp_delta"].append((mlp_b.astype(np.float32) - mlp_i).astype(np.float16))

                        dst["act_entropy_interv"].append(act_ent_i)
                        dst["attn_entropy_interv"].append(np.float32(attn_ent_i))
                        dst["mlp_entropy_interv"].append(mlp_ent_i)
                        dst["act_entropy_delta"].append((act_ent_b.astype(np.float32) - act_ent_i).astype(np.float32))
                        dst["attn_entropy_delta"].append(np.float32(attn_ent_b - attn_ent_i))
                        dst["mlp_entropy_delta"].append((mlp_ent_b.astype(np.float32) - mlp_ent_i).astype(np.float32))

                        if not args.delta_only:
                            dst["act_interv"].append(act_i.astype(np.float16))
                            dst["attn_interv"].append(attn_i.astype(np.float32))
                            dst["mlp_interv"].append(mlp_i.astype(np.float16))

                        dst["sample_id"].append(sid)
                        dst["token_pos"].append(int(pos))
                        dst["pred_step"].append(int(pred_step))
                        dst["word"].append(str(word))
                        dst["w_hat_t"].append(int(token_id))
                        dst["logit_wt_interv"].append(np.float32(logit_i))

            proc("hallu", hallu_wmap)
            proc("truth", truth_wmap)

        save_arrays = {}
        for tag in ("hallu", "truth"):
            dst = accum[tag]
            if not dst["sample_id"]:
                continue
            save_arrays[f"act_delta_{tag}"] = np.stack(dst["act_delta"])
            save_arrays[f"attn_dsc_delta_{tag}"] = np.stack(dst["attn_delta"])
            save_arrays[f"mlp_dsc_delta_{tag}"] = np.stack(dst["mlp_delta"])
            save_arrays[f"act_entropy_interv_{tag}"] = np.stack(dst["act_entropy_interv"])
            save_arrays[f"attn_entropy_interv_{tag}"] = np.array(dst["attn_entropy_interv"], dtype=np.float32)
            save_arrays[f"mlp_entropy_interv_{tag}"] = np.stack(dst["mlp_entropy_interv"])
            save_arrays[f"act_entropy_delta_{tag}"] = np.stack(dst["act_entropy_delta"])
            save_arrays[f"attn_entropy_delta_{tag}"] = np.array(dst["attn_entropy_delta"], dtype=np.float32)
            save_arrays[f"mlp_entropy_delta_{tag}"] = np.stack(dst["mlp_entropy_delta"])
            save_arrays[f"sample_id_{tag}"] = np.array(dst["sample_id"], dtype=np.int32)
            save_arrays[f"token_pos_{tag}"] = np.array(dst["token_pos"], dtype=np.int32)
            save_arrays[f"pred_step_{tag}"] = np.array(dst["pred_step"], dtype=np.int32)
            save_arrays[f"word_{tag}"] = np.array(dst["word"])
            save_arrays[f"w_hat_t_{tag}"] = np.array(dst["w_hat_t"], dtype=np.int32)
            save_arrays[f"logit_wt_interv_{tag}"] = np.array(dst["logit_wt_interv"], dtype=np.float32)

            if not args.delta_only:
                save_arrays[f"act_interv_{tag}"] = np.stack(dst["act_interv"])
                save_arrays[f"attn_dsc_interv_{tag}"] = np.stack(dst["attn_interv"])
                save_arrays[f"mlp_dsc_interv_{tag}"] = np.stack(dst["mlp_interv"])

        save_arrays["skipped_samples"] = np.array(skipped, dtype=np.int32)
        save_head_npz(out_path, head_meta, save_arrays)
        print(f"  Saved -> {out_path}")
        for k, v in save_arrays.items():
            if hasattr(v, "shape"):
                print(f"    {k}: {v.shape}  {v.dtype}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nDone. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
