#!/usr/bin/env python3
"""
amber_ffn_lpi_per_token.py

AMBER 라벨 JSON의 환각/정답 토큰마다 **logit lens** 기반 LPI를 저장합니다.
토큰 위치는 `amber_head_lpi.py`와 동일: `hallu_token_indices` / `truth_token_indices`의
각 인덱스를 `gen_ids`(output_ids[1:-1]) 기준으로 그대로 사용 (단어 묶음 없음).

기본 (`--mode attn_head`, 권장 — 사용자 정의와 동일 취지):
  레이어 l, 헤드 h 에 대해
    baseline  h^{l-1} : 레이어 l 의 self-attn 직전 잔차 (component 캐시와 동일 정의)
    o_{l,h}   : 해당 query 위치에서 헤드 h 만의 attention 출력 벡터 (W_O^h @ 가중합(V))
               — `amber_dsc_attn_topk.py` 의 per-head 분해와 동일한 V/α/W_O 파이프라인
    LPI(l,h) = log p(w | lens(h^{l-1} + o_{l,h})) − log p(w | lens(h^{l-1}))
  여기서 lens = 최종 RMSNorm(γ) + lm_head 후 full-vocab log_softmax.
  all/image/text source split을 함께 저장합니다.

`--mode ffn_neuron`: 예전 FFN 뉴런 분해 (post-attn r 에 v_k 더한 lens; 레이어 인덱스는 MLP 레이어 l).

필요 파일:
  • component_state_logs: gen_attn_outputs, gen_mlp_outputs, prompt_hidden_states, …
  • attn_head 모드: attn_logs 의 gen_attentions / prompt_attentions (`--attn_dir`)
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

NUM_LAYERS = 32
N_HEADS = 32
N_KV_HEADS = 32
HEAD_DIM = 128
HIDDEN_DIM = N_HEADS * HEAD_DIM
MLP_DIM = 11008
IMG_START = 35
IMG_END = 611


def load_label_data(label_json: Path) -> List[dict]:
    with open(label_json, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("data"), list):
        return raw["data"]
    raise ValueError(f"Unsupported label_json: {type(raw)}")


def load_pt(sid: int, hs_dir: Path) -> Optional[dict]:
    slim_dir = hs_dir.parent / "component_slim_logs"
    slim_p = slim_dir / f"slim_component_GQA_Original_id{sid}.pt"
    if slim_p.exists():
        return torch.load(slim_p, map_location="cpu", weights_only=False)
    for prefix in ("component_AMBER_Original", "component_GQA_Original"):
        p = hs_dir / f"{prefix}_id{sid}.pt"
        if p.exists():
            return torch.load(p, map_location="cpu", weights_only=False)
    return None


def load_attn_pt(sid: int, attn_dir: Path) -> Optional[dict]:
    for prefix in ("attn_AMBER_Original", "attn_GQA_Original"):
        p = attn_dir / f"{prefix}_id{sid}.pt"
        if p.exists():
            return torch.load(p, map_location="cpu", weights_only=False)
    return None


def label_token_positions(indices: List, gen_ids: torch.Tensor) -> List[Tuple[int, int]]:
    """`amber_head_lpi.py` 의 _get_positions 와 동일 (None 인덱스는 스킵)."""
    n = len(gen_ids)
    out: List[Tuple[int, int]] = []
    for pos in indices:
        if pos is None:
            continue
        p = int(pos)
        if 0 <= p < n:
            out.append((p, int(gen_ids[p].item())))
    return out


class _SlimRow:
    __slots__ = ("shape", "_vec")

    def __init__(self, vec: torch.Tensor, prompt_len: int):
        self.shape = torch.Size([prompt_len, vec.shape[0]])
        self._vec = vec

    def __getitem__(self, _):
        return self._vec

    def float(self):
        return _SlimRow(self._vec.float(), self.shape[0])

    def to(self, *args, **kwargs):
        return _SlimRow(self._vec.to(*args, **kwargs), self.shape[0])


def expand_slim_pt(pt: dict) -> dict:
    prompt_len = int(pt["prompt_len"])
    phs_q = pt["phs_query"]
    ppas_q = pt.get("ppas_query")
    pt_exp = dict(pt)
    pt_exp["prompt_hidden_states"] = [_SlimRow(phs_q[l], prompt_len) for l in range(phs_q.shape[0])]
    pt_exp["prompt_post_attn_states"] = (
        [_SlimRow(ppas_q[l], prompt_len) for l in range(ppas_q.shape[0])] if ppas_q is not None else None
    )
    return pt_exp


_COMPUTE_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_COMPUTE_DTYPE = torch.float32


def _rms_norm_rows(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    s = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return (x / s) * weight


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _rms_norm_rows(x, weight, eps)


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def load_weights_attn(model_path: str) -> Tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    import sys as _sys

    _mi = Path(__file__).resolve().parents[1]
    if str(_mi) not in _sys.path:
        _sys.path.insert(0, str(_mi))
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    disable_torch_init()
    print("  Loading LLaVA (attn v_proj/o_proj/input_ln + final norm + lm_head) ...")
    _, model, _, _ = load_pretrained_model(
        model_path, None, get_model_name_from_path(model_path), device_map="cpu"
    )
    v_projs, o_projs, ln_weights = [], [], []
    for l in range(NUM_LAYERS):
        layer = model.model.layers[l]
        v_projs.append(layer.self_attn.v_proj.weight.data.clone())
        o_projs.append(layer.self_attn.o_proj.weight.data.clone())
        ln_weights.append(layer.input_layernorm.weight.data.clone())
    gamma_final = model.model.norm.weight.data.clone()
    U = model.lm_head.weight.data.clone()
    del model
    gc.collect()
    return v_projs, o_projs, ln_weights, gamma_final, U


def load_weights_ffn(model_path: str) -> Tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    import sys as _sys

    _mi = Path(__file__).resolve().parents[1]
    if str(_mi) not in _sys.path:
        _sys.path.insert(0, str(_mi))
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    disable_torch_init()
    print("  Loading LLaVA (FFN post_attn_ln + gate/up/down + norm + lm_head) ...")
    _, model, _, _ = load_pretrained_model(
        model_path, None, get_model_name_from_path(model_path), device_map="cpu"
    )
    post_attn_lns, gate_projs, up_projs, down_projs = [], [], [], []
    for l in range(NUM_LAYERS):
        layer = model.model.layers[l]
        post_attn_lns.append(layer.post_attention_layernorm.weight.data.clone())
        gate_projs.append(layer.mlp.gate_proj.weight.data.clone())
        up_projs.append(layer.mlp.up_proj.weight.data.clone())
        down_projs.append(layer.mlp.down_proj.weight.data.clone())
    gamma_final = model.model.norm.weight.data.clone()
    U = model.lm_head.weight.data.clone()
    del model
    gc.collect()
    return post_attn_lns, gate_projs, up_projs, down_projs, gamma_final, U


def _logp_w_from_hidden_batch(
    h_batch: torch.Tensor, w_id: int, gamma_final: torch.Tensor, U: torch.Tensor
) -> torch.Tensor:
    dev = h_batch.device
    gf = gamma_final.to(dev, dtype=torch.float32)
    Uf = U.to(dev, dtype=torch.float32)
    h32 = h_batch.float()
    h_n = _rms_norm_rows(h32, gf)
    logits = h_n @ Uf.T
    return F.log_softmax(logits, dim=-1)[:, w_id]


def infer_gen_component_offset(
    gmo: list,
    gem: Optional[torch.Tensor],
    gao: Optional[list] = None,
    gen_token_count: Optional[int] = None,
) -> int:
    """Return offset from generated-token query index to component-state index.

    Current component_state logs include the prefill prompt-last state as
    gen_attn_outputs/gen_mlp_outputs[*][0], while gen_embeddings and
    attn_logs/gen_attentions start at generated token 0.
    """
    component_steps = []
    if gmo:
        component_steps.append(int(gmo[0].shape[0]))
    if gao:
        component_steps.append(int(gao[0].shape[0]))
    if not component_steps:
        return 0

    if gem is not None:
        ref_steps = int(gem.shape[0])
    elif gen_token_count is not None:
        ref_steps = int(gen_token_count)
    else:
        return 0

    if min(component_steps) == ref_steps + 1:
        return 1
    return 0


def get_h_prev_decode(
    l: int,
    step: int,
    gmo: list,
    gem: Optional[torch.Tensor],
    phs: list,
    gen_component_offset: int = 0,
) -> torch.Tensor:
    """h^{l-1} at decode step (입력 레이어 l 직전 잔차)."""
    component_step = step + int(gen_component_offset)
    if l > 0:
        return gmo[l - 1][component_step].float()
    if gem is not None:
        return gem[step].float()
    if step > 0:
        return gmo[NUM_LAYERS - 1][component_step - 1].float()
    return phs[NUM_LAYERS][-1].float()


def get_h_prev_prefill(l: int, query_pos: int, phs: list) -> torch.Tensor:
    return phs[l][query_pos].float()


def _apply_o_proj_per_head(pre_o: torch.Tensor, o_proj: torch.Tensor) -> torch.Tensor:
    """Apply W_O per head. pre_o: (H, d_head) -> (H, D)."""
    Wo = o_proj.to(pre_o.device, dtype=torch.float32)
    pre_o = pre_o.to(dtype=torch.float32)
    O_r = Wo.T.reshape(N_HEADS, HEAD_DIM, HIDDEN_DIM)
    return torch.einsum("hd,hdD->hD", pre_o, O_r)


def _source_split_pre_o(
    attn_w: torch.Tensor,
    V_perm: torch.Tensor,
    img_start: int,
    img_end: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weighted value sums for all/image/text sources, each (H, d_head)."""
    T = int(attn_w.shape[-1])
    pre_all = torch.einsum("ht,htd->hd", attn_w, V_perm)

    img_mask = torch.zeros(T, dtype=attn_w.dtype, device=attn_w.device)
    lo = max(0, min(int(img_start), T))
    hi = max(lo, min(int(img_end), T))
    img_mask[lo:hi] = 1.0
    pre_img = torch.einsum("ht,htd->hd", attn_w * img_mask.unsqueeze(0), V_perm)
    pre_text = pre_all - pre_img
    return pre_all, pre_img, pre_text


def head_output_vectors_decode(
    l: int,
    step: int,
    prompt_len: int,
    phs: list,
    gmo: list,
    gem: Optional[torch.Tensor],
    ga_layer: torch.Tensor,
    v_proj: torch.Tensor,
    o_proj: torch.Tensor,
    ln_w: torch.Tensor,
    dev: torch.device,
    dt: torch.dtype,
    gen_component_offset: int = 0,
    img_start: int = IMG_START,
    img_end: int = IMG_END,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (O_all, O_img, O_text), each (N_HEADS, D).
    ga_layer: (N_HEADS, T_total) decode step 의 평균된 attention 가중치.
    """
    total_len = prompt_len + step + 1
    H_ctx = torch.zeros(total_len, HIDDEN_DIM, dtype=dt, device=dev)
    H_ctx[:prompt_len] = phs[l].to(dev, dt)
    if l > 0:
        kv_start = int(gen_component_offset)
        kv_end = kv_start + step + 1
        H_ctx[prompt_len : prompt_len + step + 1] = gmo[l - 1][kv_start:kv_end].to(dev, dt)
    elif gem is not None:
        H_ctx[prompt_len : prompt_len + step + 1] = gem[: step + 1].to(dev, dt)
    else:
        kv_start = int(gen_component_offset)
        kv_end = kv_start + step + 1
        H_ctx[prompt_len : prompt_len + step + 1] = gmo[NUM_LAYERS - 1][kv_start:kv_end].to(dev, dt)

    H_norm = _rms_norm(H_ctx, ln_w.to(dev, dt))
    V = (H_norm @ v_proj.to(dev, dt).T).reshape(total_len, N_KV_HEADS, HEAD_DIM)
    if N_HEADS // N_KV_HEADS > 1:
        V = V.repeat_interleave(N_HEADS // N_KV_HEADS, dim=1)

    attn_w = ga_layer.to(dev, dt)
    if attn_w.dim() == 3:
        attn_w = attn_w[:, -1, :]
    V_perm = V.permute(1, 0, 2)
    pre_all, pre_img, pre_text = _source_split_pre_o(attn_w, V_perm, img_start, img_end)
    return (
        _apply_o_proj_per_head(pre_all, o_proj),
        _apply_o_proj_per_head(pre_img, o_proj),
        _apply_o_proj_per_head(pre_text, o_proj),
    )


def head_output_vectors_prefill(
    l: int,
    query_pos: int,
    phs: list,
    pa_layer: torch.Tensor,
    v_proj: torch.Tensor,
    o_proj: torch.Tensor,
    ln_w: torch.Tensor,
    dev: torch.device,
    dt: torch.dtype,
    img_start: int = IMG_START,
    img_end: int = IMG_END,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (O_all, O_img, O_text), each (N_HEADS, D), for prefill query."""
    prompt_len = int(phs[0].shape[0])
    H_norm = _rms_norm(phs[l].to(dev, dt), ln_w.to(dev, dt))
    V = (H_norm @ v_proj.to(dev, dt).T).reshape(prompt_len, N_KV_HEADS, HEAD_DIM)
    if N_HEADS // N_KV_HEADS > 1:
        V = V.repeat_interleave(N_HEADS // N_KV_HEADS, dim=1)
    attn_w = pa_layer.to(dev, dt)
    if attn_w.dim() == 3:
        attn_w = attn_w[:, -1, :]
    V_perm = V.permute(1, 0, 2)
    pre_all, pre_img, pre_text = _source_split_pre_o(attn_w, V_perm, img_start, img_end)
    return (
        _apply_o_proj_per_head(pre_all, o_proj),
        _apply_o_proj_per_head(pre_img, o_proj),
        _apply_o_proj_per_head(pre_text, o_proj),
    )


def compute_attn_head_lpi_lens(
    h_prev: torch.Tensor,
    O_heads: torch.Tensor,
    w_id: int,
    gamma_final: torch.Tensor,
    U: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    h_prev: (D,), O_heads: (H, D)
    Returns lpi (H,), logp0 (H,) — logp0 동일 스칼라 반복.
    """
    dev = _COMPUTE_DEVICE
    h0 = h_prev.to(dev, dtype=torch.float32)
    logp0 = _logp_w_from_hidden_batch(h0.unsqueeze(0), w_id, gamma_final, U)[0]
    H = O_heads.to(dev, dtype=torch.float32)
    logp = _logp_w_from_hidden_batch(h0.unsqueeze(0) + H, w_id, gamma_final, U)
    return logp - logp0, logp0.expand(N_HEADS).contiguous()


def compute_attn_head_lpi_split_lens(
    h_prev: torch.Tensor,
    O_all: torch.Tensor,
    O_img: torch.Tensor,
    O_text: torch.Tensor,
    w_id: int,
    gamma_final: torch.Tensor,
    U: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute all/image/text head LPI with one shared base log-prob."""
    dev = _COMPUTE_DEVICE
    h0 = h_prev.to(dev, dtype=torch.float32)
    logp0 = _logp_w_from_hidden_batch(h0.unsqueeze(0), w_id, gamma_final, U)[0]
    O = torch.cat([O_all, O_img, O_text], dim=0).to(dev, dtype=torch.float32)
    logp = _logp_w_from_hidden_batch(h0.unsqueeze(0) + O, w_id, gamma_final, U)
    lp_all, lp_img, lp_text = logp.split(N_HEADS, dim=0)
    base = logp0.expand(N_HEADS).contiguous()
    return lp_all - logp0, lp_img - logp0, lp_text - logp0, base


def get_post_attn_r_list(
    token_pos: int,
    ppas: Optional[list],
    gao: list,
    phs: list,
    gen_component_offset: int = 0,
) -> List[torch.Tensor]:
    if token_pos == 0:
        if ppas is None:
            raise ValueError("prompt_post_attn_states required for token_pos==0")
        prompt_len = int(phs[0].shape[0])
        q = prompt_len - 1
        return [ppas[l][q] for l in range(NUM_LAYERS)]
    step = token_pos - 1 + int(gen_component_offset)
    return [gao[l][step] for l in range(NUM_LAYERS)]


def _ffn_act_and_neuron_matrix(
    r: torch.Tensor,
    l: int,
    post_attn_lns: List[torch.Tensor],
    gate_projs: List[torch.Tensor],
    up_projs: List[torch.Tensor],
    down_projs: List[torch.Tensor],
    dt: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = r.device
    r = r.to(dev, dtype=dt)
    w = post_attn_lns[l].to(dev, dtype=dt)
    h_norm = _rms_norm_rows(r, w)
    z_gate = gate_projs[l].to(dev, dtype=dt) @ h_norm
    z_up = up_projs[l].to(dev, dtype=dt) @ h_norm
    act = (_silu(z_gate) * z_up).float()
    Wd = down_projs[l].to(dev, dtype=torch.float32)
    V = (Wd * act.unsqueeze(0)).T.contiguous()
    return act, V


def compute_ffn_neuron_lpi_lens(
    r: torch.Tensor,
    l: int,
    w_id: int,
    post_attn_lns: List[torch.Tensor],
    gate_projs: List[torch.Tensor],
    up_projs: List[torch.Tensor],
    down_projs: List[torch.Tensor],
    gamma_final: torch.Tensor,
    U: torch.Tensor,
    chunk: int,
    dt: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = r.device
    _, V = _ffn_act_and_neuron_matrix(r, l, post_attn_lns, gate_projs, up_projs, down_projs, dt)
    r_f = r.float().to(dev)
    logp0 = _logp_w_from_hidden_batch(r_f.unsqueeze(0), w_id, gamma_final, U)[0]
    M = V.shape[0]
    out = torch.empty(M, device=dev, dtype=torch.float32)
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        h_b = r_f.unsqueeze(0) + V[s:e]
        logp = _logp_w_from_hidden_batch(h_b, w_id, gamma_final, U)
        out[s:e] = logp - logp0
    return out, logp0.expand(M).contiguous()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=("attn_head", "ffn_neuron"), default="attn_head")
    p.add_argument("--n_samples", type=int, default=-1)
    p.add_argument("--sample_id", type=int, default=-1)
    p.add_argument("--chunk", type=int, default=1024, help="ffn_neuron: 뉴런 청크")
    p.add_argument("--layer_lo", type=int, default=0)
    p.add_argument("--layer_hi", type=int, default=31, help="inclusive")
    p.add_argument("--img_start", type=int, default=IMG_START, help="attn_head source split: image token start index")
    p.add_argument("--img_end", type=int, default=IMG_END, help="attn_head source split: image token end index (exclusive)")
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/dataset/jiwon/code/mi/chair_increment/neuron_lpi_new"),
        help="NPZ 저장 디렉터리 (기본: /dataset/data2 → lpi_per_token.npz)",
    )
    p.add_argument("--output_npz", type=Path, default=None)
    p.add_argument(
        "--hs_dir",
        type=Path,
        default=Path("/dataset/data/chair_500_llava13b/Generative_Task/component_state_logs"),
    )
    p.add_argument(
        "--attn_dir",
        type=Path,
        default=Path("/dataset/data/chair_500_llava13b/Generative_Task/attn_logs"),
        help="attn_head 모드 필수",
    )
    p.add_argument(
        "--label_json",
        type=Path,
        default=Path("/dataset/data/chair_500_llava13b/Generative_Task/responses_llava13b_token_labels.json"),
    )
    p.add_argument(
        "--model_path",
        type=str,
        default="/dataset/daeun/dani/LVLM/llava-v1.5-13b",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lo = max(0, args.layer_lo)
    hi = min(NUM_LAYERS - 1, args.layer_hi)
    if lo > hi:
        raise ValueError(f"layer_lo ({lo}) > layer_hi ({hi})")

    attn_mode = args.mode == "attn_head"
    if attn_mode:
        v_projs, o_projs, ln_weights, gamma_final, U = load_weights_attn(args.model_path)
    else:
        post_attn_lns, gate_projs, up_projs, down_projs, gamma_final, U = load_weights_ffn(args.model_path)

    dev = _COMPUTE_DEVICE
    dt = _COMPUTE_DTYPE
    if dev.type == "cuda":
        gamma_final = gamma_final.to(dev, dtype=torch.float32)
        U = U.to(dev, dtype=torch.float32)
        if attn_mode:
            v_projs = [w.to(dev, dtype=dt) for w in v_projs]
            o_projs = [w.to(dev, dtype=dt) for w in o_projs]
            ln_weights = [w.to(dev, dtype=dt) for w in ln_weights]
        else:
            dth = torch.float16
            post_attn_lns = [w.to(dev, dtype=dth) for w in post_attn_lns]
            gate_projs = [w.to(dev, dtype=dth) for w in gate_projs]
            up_projs = [w.to(dev, dtype=dth) for w in up_projs]
            down_projs = [w.to(dev, dtype=torch.float32) for w in down_projs]

    print("=== Labels ===")
    all_items = load_label_data(args.label_json)
    hallu_items = [it for it in all_items if it.get("is_hallucinated")]
    truth_items = [it for it in all_items if not it.get("is_hallucinated")]
    print(f"  mode={args.mode} | layers {lo}..{hi}")
    print(f"  samples total={len(all_items)} hallu={len(hallu_items)} truth={len(truth_items)}")

    if args.sample_id != -1:
        target = [it for it in all_items if it["id"] == args.sample_id]
        if not target:
            raise ValueError(f"sample_id={args.sample_id} not found")
    elif args.n_samples == -1:
        target = all_items
    else:
        target = hallu_items[: args.n_samples]

    out_dim = N_HEADS if attn_mode else MLP_DIM
    raw_lpi_h, raw_lpi_t = [], []
    raw_lpi_img_h, raw_lpi_img_t = [], []
    raw_lpi_text_h, raw_lpi_text_t = [], []
    raw_logp0_h, raw_logp0_t = [], []
    raw_sid_h, raw_sid_t = [], []
    raw_pos_h, raw_pos_t = [], []
    raw_w_h, raw_w_t = [], []
    skipped = 0

    for item in tqdm(target, desc="LPI"):
        sid = int(item["id"])
        pt = load_pt(sid, args.hs_dir)
        if pt is None:
            print(f"  [SKIP] missing component pt id={sid}")
            skipped += 1
            continue

        attn_pt = None
        if attn_mode:
            attn_pt = load_attn_pt(sid, args.attn_dir)
            if attn_pt is None:
                print(f"  [SKIP] missing attn pt id={sid}")
                skipped += 1
                continue

        if "phs_query" in pt:
            pt = expand_slim_pt(pt)

        gao = pt["gen_attn_outputs"]
        gmo = pt["gen_mlp_outputs"]
        phs = pt["prompt_hidden_states"]
        ppas = pt.get("prompt_post_attn_states")
        gem = pt.get("gen_embeddings")

        oids = pt["output_ids"]
        if isinstance(oids, torch.Tensor) and oids.dim() > 1:
            oids = oids.squeeze(0)
        gen_ids = oids[1:-1]
        gen_component_offset = infer_gen_component_offset(
            gmo,
            gem,
            gao,
            gen_token_count=len(gen_ids),
        )

        prompt_len = int(phs[0].shape[0])
        hallu_positions = label_token_positions(item.get("hallu_token_indices", []), gen_ids)
        truth_positions = label_token_positions(item.get("truth_token_indices", []), gen_ids)

        def _one_token(pos: int, w_hat: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
            lpi_layers = np.zeros((NUM_LAYERS, out_dim), dtype=np.float32)
            logp0_layers = np.zeros((NUM_LAYERS,), dtype=np.float32)
            lpi_img_layers = np.zeros((NUM_LAYERS, out_dim), dtype=np.float32) if attn_mode else None
            lpi_text_layers = np.zeros((NUM_LAYERS, out_dim), dtype=np.float32) if attn_mode else None

            if attn_mode:
                assert attn_pt is not None
                if pos == 0:
                    if ppas is None:
                        raise ValueError("prompt_post_attn_states required for token_pos==0")
                    pa = attn_pt["prompt_attentions"]
                    query_pos = prompt_len - 1
                    for l in range(lo, hi + 1):
                        h_prev = get_h_prev_prefill(l, query_pos, phs)
                        ga_l = pa[l][:, query_pos, :]
                        O_all, O_img, O_text = head_output_vectors_prefill(
                            l,
                            query_pos,
                            phs,
                            ga_l,
                            v_projs[l],
                            o_projs[l],
                            ln_weights[l],
                            dev,
                            dt,
                            args.img_start,
                            args.img_end,
                        )
                        lpi_all_h, lpi_img_h, lpi_text_h, logp0_h = compute_attn_head_lpi_split_lens(
                            h_prev, O_all, O_img, O_text, w_hat, gamma_final, U
                        )
                        lpi_layers[l] = lpi_all_h.detach().cpu().numpy()
                        assert lpi_img_layers is not None and lpi_text_layers is not None
                        lpi_img_layers[l] = lpi_img_h.detach().cpu().numpy()
                        lpi_text_layers[l] = lpi_text_h.detach().cpu().numpy()
                        logp0_layers[l] = float(logp0_h[0].cpu())
                else:
                    step = pos - 1
                    ga = attn_pt["gen_attentions"]
                    for l in range(lo, hi + 1):
                        h_prev = get_h_prev_decode(l, step, gmo, gem, phs, gen_component_offset)
                        ga_step = ga[step][l]
                        O_all, O_img, O_text = head_output_vectors_decode(
                            l,
                            step,
                            prompt_len,
                            phs,
                            gmo,
                            gem,
                            ga_step,
                            v_projs[l],
                            o_projs[l],
                            ln_weights[l],
                            dev,
                            dt,
                            gen_component_offset,
                            args.img_start,
                            args.img_end,
                        )
                        lpi_all_h, lpi_img_h, lpi_text_h, logp0_h = compute_attn_head_lpi_split_lens(
                            h_prev, O_all, O_img, O_text, w_hat, gamma_final, U
                        )
                        lpi_layers[l] = lpi_all_h.detach().cpu().numpy()
                        assert lpi_img_layers is not None and lpi_text_layers is not None
                        lpi_img_layers[l] = lpi_img_h.detach().cpu().numpy()
                        lpi_text_layers[l] = lpi_text_h.detach().cpu().numpy()
                        logp0_layers[l] = float(logp0_h[0].cpu())
            else:
                r_list = get_post_attn_r_list(pos, ppas, gao, phs, gen_component_offset)
                dth = torch.float16 if dev.type == "cuda" else torch.float32
                for l in range(lo, hi + 1):
                    r = r_list[l].to(dev)
                    lpi_k, logp0_k = compute_ffn_neuron_lpi_lens(
                        r,
                        l,
                        w_hat,
                        post_attn_lns,
                        gate_projs,
                        up_projs,
                        down_projs,
                        gamma_final,
                        U,
                        args.chunk,
                        dth,
                    )
                    lpi_layers[l] = lpi_k.detach().cpu().numpy()
                    logp0_layers[l] = float(logp0_k[0].detach().cpu())

            return (
                lpi_layers.astype(np.float16),
                logp0_layers.astype(np.float32),
                lpi_img_layers.astype(np.float16) if lpi_img_layers is not None else None,
                lpi_text_layers.astype(np.float16) if lpi_text_layers is not None else None,
            )

        def _proc(
            positions: List[Tuple[int, int]],
            raw_lpi,
            raw_logp0,
            raw_sid,
            raw_pos,
            raw_w,
            raw_lpi_img=None,
            raw_lpi_text=None,
        ):
            for pos, tid in positions:
                try:
                    lpi_np, logp0_np, lpi_img_np, lpi_text_np = _one_token(pos, tid)
                except Exception as e:
                    print(f"  [ERR] id={sid} pos={pos} tid={tid}: {e}")
                    continue
                raw_lpi.append(lpi_np)
                if attn_mode:
                    assert raw_lpi_img is not None and raw_lpi_text is not None
                    assert lpi_img_np is not None and lpi_text_np is not None
                    raw_lpi_img.append(lpi_img_np)
                    raw_lpi_text.append(lpi_text_np)
                raw_logp0.append(logp0_np)
                raw_sid.append(sid)
                raw_pos.append(pos)
                raw_w.append(tid)

        _proc(
            hallu_positions,
            raw_lpi_h,
            raw_logp0_h,
            raw_sid_h,
            raw_pos_h,
            raw_w_h,
            raw_lpi_img_h,
            raw_lpi_text_h,
        )
        _proc(
            truth_positions,
            raw_lpi_t,
            raw_logp0_t,
            raw_sid_t,
            raw_pos_t,
            raw_w_t,
            raw_lpi_img_t,
            raw_lpi_text_t,
        )

    n_proc = len(target) - skipped
    print(f"\n  Processed items: {n_proc}, skipped: {skipped}")
    print(f"  hallu tokens: {len(raw_lpi_h)}, truth tokens: {len(raw_lpi_t)}")

    if not raw_lpi_h and not raw_lpi_t:
        print("No rows to save.")
        return

    npz_path = args.output_npz or (args.output_dir / "lpi_per_token.npz")
    save_kw: dict = {
        "layer_lo": np.int32(lo),
        "layer_hi": np.int32(hi),
        "mode": np.bytes_(args.mode.encode("utf-8")),
        "out_dim": np.int32(out_dim),
        "has_source_split": np.bool_(attn_mode),
        "img_start": np.int32(args.img_start),
        "img_end": np.int32(args.img_end),
    }
    for tag, raw_lpi, raw_lpi_img, raw_lpi_text, raw_logp0, raw_sid, raw_pos, raw_w in [
        ("hallu", raw_lpi_h, raw_lpi_img_h, raw_lpi_text_h, raw_logp0_h, raw_sid_h, raw_pos_h, raw_w_h),
        ("truth", raw_lpi_t, raw_lpi_img_t, raw_lpi_text_t, raw_logp0_t, raw_sid_t, raw_pos_t, raw_w_t),
    ]:
        if not raw_lpi:
            continue
        lpi_all = np.stack(raw_lpi, axis=0)
        save_kw[f"lpi_{tag}"] = lpi_all
        if attn_mode:
            save_kw[f"lpi_all_{tag}"] = lpi_all
            save_kw[f"lpi_img_{tag}"] = np.stack(raw_lpi_img, axis=0)
            save_kw[f"lpi_text_{tag}"] = np.stack(raw_lpi_text, axis=0)
        save_kw[f"logp0_{tag}"] = np.stack(raw_logp0, axis=0)
        save_kw[f"sample_id_{tag}"] = np.array(raw_sid, dtype=np.int32)
        save_kw[f"token_pos_{tag}"] = np.array(raw_pos, dtype=np.int32)
        save_kw[f"target_token_id_{tag}"] = np.array(raw_w, dtype=np.int32)

    np.savez_compressed(npz_path, **save_kw)
    print(f"\nSaved → {npz_path}")
    for k, v in save_kw.items():
        if hasattr(v, "shape"):
            print(f"  {k}: {v.shape}  ({v.nbytes / 1e6:.1f} MB)")
    print("Done.")


if __name__ == "__main__":
    main()
