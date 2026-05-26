#!/usr/bin/env python3
"""
attention_ko.py
===============
AMBER 생성 task에서 window 기반 attention knockout 실험.

각 labeled token (hallu/trust)이 생성되는 시점에서:
  • 직전 토큰까지를 context로 prefill (KV cache 사용)
  • baseline 확률 획득
  • --layers 로 지정된 레이어 window 에 forward_pre_hook 등록:
      image/text 타깃 → attention_mask의 해당 K 위치에 -inf 추가 (attention knockout)
      all 타깃       → attention 또는 MLP 출력을 0으로 치환 (zero ablation)
  • prob_diff = p_baseline - p_ablated

run.sh 에서 center layer를 이동시키며 반복 호출하는 방식으로 사용:
  HALF=2  →  window=5  →  각 호출: --layers (c-2)-(c+2)  --center c

개별 호출 결과는 center_{c}_{ablation_type}_{ablation_target}.npz 로 저장되고,
전체 실험 후 --mode plot 으로 center layer별 집계 시각화.

Usage:
  python ablation/attention_ko.py \\
    --centers 13-17 --half 2 --ablation_type attn \\
    --ablation_target image text \\
    --output_dir ./ablation/output_attention_ko

  python ablation/attention_ko.py \\
    --mode plot --output_dir ./ablation/output_attention_ko \\
    --ablation_type attn --ablation_target image --centers 0-31
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


# ── Paths ─────────────────────────────────────────────────────────────────────

LABEL_JSON  = Path("/dataset/data/chair_500_new/Generative_Task/AMBER_Original_v2_token_labels_fixed.json")
QUERY_FILE  = Path("/dataset/jiwon/code/mi/eval/amber/data/query/selection_500_query.json")
IMAGE_DIR   = Path("/dataset/daeun/dani/Dataset/coco2014/val2014")
MODEL_PATH  = "liuhaotian/llava-v1.5-7b"

SPACE = "▁"   # sentencepiece word-start marker


# ── LLaVA path ────────────────────────────────────────────────────────────────

def _setup_llava_path() -> None:
    mi_root = Path(__file__).resolve().parents[1]
    if str(mi_root) not in sys.path:
        sys.path.insert(0, str(mi_root))


# ── Layer spec parser ─────────────────────────────────────────────────────────

def parse_layer_spec(spec: str) -> List[int]:
    """'0-31' → [0..31], '0,5,10' → [0,5,10], '0-5,10' → [0..5,10]"""
    indices: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            indices.extend(range(int(lo), int(hi) + 1))
        else:
            indices.append(int(part))
    return sorted(set(indices))


# ── Hooks ─────────────────────────────────────────────────────────────────────

def make_attn_zero_hook(positions: List[int]):
    """self_attn 출력 (B, T, D) 중 지정 positions를 0으로 치환."""
    pos_t = torch.tensor(positions, dtype=torch.long)

    def hook(module, input, output):
        out = list(output)
        a = out[0].clone()
        a[:, pos_t.to(a.device), :] = 0.0
        out[0] = a
        return tuple(out)

    return hook


def make_mlp_zero_hook(positions: List[int]):
    """mlp 출력 (B, T, D) 중 지정 positions를 0으로 치환."""
    pos_t = torch.tensor(positions, dtype=torch.long)

    def hook(module, input, output):
        out = output.clone()
        out[:, pos_t.to(out.device), :] = 0.0
        return out

    return hook


@contextlib.contextmanager
def zero_ablation_context(model, layers: List[int], ablation_type: str, positions: List[int]):
    """지정 레이어에 zero-ablation hook 등록 후 컨텍스트 종료 시 제거."""
    handles = []
    try:
        for l in layers:
            layer = model.model.layers[l]
            if ablation_type in ("full", "attn"):
                handles.append(layer.self_attn.register_forward_hook(
                    make_attn_zero_hook(positions)))
            if ablation_type in ("full", "mlp"):
                handles.append(layer.mlp.register_forward_hook(
                    make_mlp_zero_hook(positions)))
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def attn_ko_context(model, layers: List[int], ko_positions: List[int]):
    """지정 레이어의 self_attn에 forward_pre_hook을 걸어 ko_positions key 위치를 -inf로 차단.

    attention_mask (B, H, q_len, kv_len) 에서 [:, :, :, ko_positions] = -inf 를 더해
    해당 K 토큰으로의 attention을 완전히 차단한다 (KV 캐시 자체는 수정하지 않음).
    """
    if not ko_positions:
        yield
        return

    pos_t = torch.tensor(ko_positions, dtype=torch.long)
    handles = []

    def make_hook():
        def hook(module, args, kwargs):
            attn_mask = kwargs.get("attention_mask", None)
            if attn_mask is None or attn_mask.dim() != 4:
                return args, kwargs
            dtype = attn_mask.dtype
            neg_inf = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
            valid_pos = pos_t[pos_t < attn_mask.shape[-1]].to(attn_mask.device)
            if valid_pos.numel() == 0:
                return args, kwargs
            attn_mask = attn_mask.clone()
            attn_mask[:, :, :, valid_pos] = neg_inf
            kwargs["attention_mask"] = attn_mask
            return args, kwargs
        return hook

    try:
        for l in layers:
            handles.append(
                model.model.layers[l].self_attn.register_forward_pre_hook(
                    make_hook(), with_kwargs=True
                )
            )
        yield
    finally:
        for h in handles:
            h.remove()


# ── Label data ────────────────────────────────────────────────────────────────

def load_label_data(label_json: Path) -> List[dict]:
    with open(label_json) as f:
        return json.load(f)["data"]


def get_labeled_tokens(item: dict) -> List[Tuple[int, str]]:
    """
    word-start 토큰만 반환: [(pos, kind), ...]
    kind = 'hallu' | 'trust'
    """
    all_texts = item.get("all_token_texts", [])
    result: List[Tuple[int, str]] = []

    for kind, indices in [
        ("hallu", item.get("hallu_token_indices", [])),
        ("trust", item.get("truth_token_indices", [])),
    ]:
        idx_set = set(indices)
        i, n = 0, len(all_texts)
        while i < n:
            if i not in idx_set:
                i += 1
                continue
            j = i
            while (j + 1 < n
                   and (j + 1) in idx_set
                   and not all_texts[j + 1].startswith(SPACE)):
                j += 1
            result.append((i, kind))
            i = j + 1

    return result


# ── Main per-sample function ──────────────────────────────────────────────────

def process_sample(
    item: dict,
    query: dict,
    model,
    tokenizer,
    image_processor,
    image_dir: str,
    ablation_layers: List[int],
    ablation_types: List[str],
    image_token_index: int,
    center_layer: int,
    ablation_targets: List[str] = None,
    conv_mode: str = "vicuna_v1",
) -> Dict[str, Dict[str, List[dict]]]:
    """
    한 AMBER 샘플에 대해 각 labeled token에서 window ablation 실행.
    KV advance와 baseline은 1회 공유하고, (ablation_type, ablation_target) 조합별로 forward pass 실행.

    ablation_targets 항목:
      "all"   - 현재 토큰의 attention/mlp 출력을 0으로 치환 (zero ablation)
      "image" - attention_mask의 이미지 K 위치를 -inf로 차단 (attention knockout)
      "text"  - attention_mask의 텍스트 K 위치를 -inf로 차단 (attention knockout)

    ablation_type × ablation_target 조합:
      all   × attn/mlp/full : zero_ablation_context (출력 zeroing)
      image × attn          : attn_ko_context (이미지 K 차단)
      image × mlp           : zero_ablation_context mlp (현재 토큰 MLP zeroing)
      image × full          : attn_ko_context + mlp zeroing
      text  × attn/mlp/full : image와 동일, 대상만 텍스트 위치

    Returns: Dict[atype, Dict[target, List[dict]]]
        각 record 키: sid, pos, kind, center_layer, prob_diff, logprob_diff,
                       base_prob, abl_prob, token_id
    """
    if ablation_targets is None:
        ablation_targets = ["all"]
    from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    sid = item["id"]
    labeled = get_labeled_tokens(item)
    if not labeled:
        return {}

    # gen_token_ids from stored token texts
    all_texts = item.get("all_token_texts", [])
    gen_token_ids = tokenizer.convert_tokens_to_ids(all_texts)
    if len(gen_token_ids) != len(all_texts):
        return {}

    # Build prompt
    query_text = query["query"]
    if model.config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + query_text
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + query_text

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = (
        tokenizer_image_token(prompt, tokenizer, image_token_index, return_tensors="pt")
        .unsqueeze(0).cuda()
    )

    # Image token range in the expanded KV cache (LLaVA-1.5: 576 patches)
    _img_locs = (input_ids[0] == image_token_index).nonzero(as_tuple=True)[0]
    if len(_img_locs) > 0:
        img_start = int(_img_locs[0].item())
        img_end   = img_start + 575  # inclusive
    else:
        img_start = img_end = 0

    # Load image
    image_file = os.path.join(image_dir, query["image"])
    if not os.path.exists(image_file):
        print(f"  [WARN] sid={sid}: image not found: {image_file}")
        return {}

    image = Image.open(image_file).convert("RGB")
    image_tensor = process_images([image], image_processor, model.config)[0]
    img_t = image_tensor.unsqueeze(0).half().cuda()

    # ── Initial prefill of input_ids ─────────────────────────────────────────
    try:
        with torch.inference_mode():
            out0 = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                images=img_t,
                image_sizes=[image.size],
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
    except Exception as e:
        print(f"  [ERR] sid={sid}: prefill failed: {e}")
        return []

    # pos=0 용 baseline logit: 초기 prefill의 마지막 위치 logit
    base_logit_cache: Dict[int, torch.Tensor] = {
        0: out0.logits[0, -1, :].float().cpu()
    }
    past_kv = out0.past_key_values
    del out0
    torch.cuda.empty_cache()

    device = input_ids.device
    results: Dict[str, Dict[str, List[dict]]] = {
        atype: {tgt: [] for tgt in ablation_targets}
        for atype in ablation_types
    }

    # Sort labeled positions ascending so we can advance KV incrementally
    labeled_sorted = sorted(labeled, key=lambda x: x[0])
    current_pos = 0  # how many gen tokens have been fed into past_kv so far

    for pos, kind in labeled_sorted:
        # ── Advance KV from current_pos to pos ────────────────────────────────
        # advance step의 logit = 다음 pos의 baseline → 캐시에 저장
        for step in range(current_pos, pos):
            T_kv = past_kv[0][0].shape[2]
            tok = torch.tensor([[gen_token_ids[step]]], device=device, dtype=torch.long)
            attn_buf = torch.ones(1, T_kv + 1, device=device, dtype=torch.long)
            mi = model.prepare_inputs_for_generation(
                input_ids=tok,
                past_key_values=past_kv,
                attention_mask=attn_buf,
                use_cache=True,
                images=img_t,
                image_sizes=[image.size],
            )
            with torch.inference_mode():
                step_out = model(**mi, return_dict=True)
            past_kv = step_out.past_key_values
            # step 처리 결과 logit → step+1 위치의 baseline
            base_logit_cache[step + 1] = step_out.logits[0, -1, :].float().cpu()

        current_pos = pos

        # ── Truncate KV (remove last token's entry) ───────────────────────────
        T_kv = past_kv[0][0].shape[2]   # = T_exp + pos
        past_kv_trunc = tuple(
            (k[:, :, :-1, :], v[:, :, :-1, :]) for k, v in past_kv
        )

        # Last context token before generating gen_ids[pos]
        if pos > 0:
            last_tok = torch.tensor([[gen_token_ids[pos - 1]]], device=device, dtype=torch.long)
        else:
            last_tok = input_ids[:, -1:]

        attn_for_rerun = torch.ones(1, T_kv, device=device, dtype=torch.long)
        fi = model.prepare_inputs_for_generation(
            input_ids=last_tok,
            past_key_values=past_kv_trunc,
            attention_mask=attn_for_rerun,
            use_cache=True,
            images=img_t,
            image_sizes=[image.size],
        )

        target_id = gen_token_ids[pos]

        # ── Baseline: advance 단계에서 캐시된 logit 재사용 (re-run 없음) ──────
        base_logit = base_logit_cache[pos].to(device)
        base_prob_dist = F.softmax(base_logit, dim=-1)
        base_prob = float(base_prob_dist[target_id].item())
        base_lp   = math.log(base_prob + 1e-12)

        # ── target별 KO 위치 계산 ─────────────────────────────────────────────
        T_kv = past_kv_trunc[0][0].shape[2]
        ko_positions_by_target: Dict[str, Optional[List[int]]] = {}
        for tgt in ablation_targets:
            if tgt == "image":
                ko_positions_by_target[tgt] = list(range(img_start, min(img_end + 1, T_kv)))
            elif tgt == "text":
                ko_positions_by_target[tgt] = (list(range(0, min(img_start, T_kv))) +
                                                list(range(min(img_end + 1, T_kv), T_kv)))
            else:  # "all"
                ko_positions_by_target[tgt] = None

        # ── Window ablation: (type, target) 조합별 순차 실행 ─────────────────────
        for atype in ablation_types:
            for tgt in ablation_targets:
                try:
                    ko_pos = ko_positions_by_target[tgt]
                    with contextlib.ExitStack() as stack:
                        if tgt == "all":
                            stack.enter_context(
                                zero_ablation_context(model, ablation_layers, atype, [0])
                            )
                        else:
                            # image/text: attention knockout via -inf mask
                            if atype in ("attn", "full"):
                                stack.enter_context(
                                    attn_ko_context(model, ablation_layers, ko_pos)
                                )
                            if atype in ("mlp", "full"):
                                stack.enter_context(
                                    zero_ablation_context(model, ablation_layers, "mlp", [0])
                                )

                        with torch.inference_mode():
                            abl_out = model(**fi, return_dict=True)
                    abl_logit = abl_out.logits[0, -1, :].float()
                    abl_prob_dist = F.softmax(abl_logit, dim=-1)
                    abl_prob = float(abl_prob_dist[target_id].item())
                    abl_lp   = math.log(abl_prob + 1e-12)

                    results[atype][tgt].append({
                        "sid":          sid,
                        "pos":          pos,
                        "kind":         kind,
                        "center_layer": center_layer,
                        "prob_diff":    base_prob - abl_prob,
                        "logprob_diff": base_lp   - abl_lp,
                        "base_prob":    base_prob,
                        "abl_prob":     abl_prob,
                        "base_logit":   float(base_logit[target_id].item()),
                        "abl_logit":    float(abl_logit[target_id].item()),
                        "token_id":     target_id,
                    })
                except Exception as e:
                    print(f"  [ERR] sid={sid} pos={pos} center={center_layer} "
                          f"type={atype} target={tgt}: ablation failed: {e}")

    return results


# ── Visualization ─────────────────────────────────────────────────────────────

def aggregate_and_plot(
    output_dir: Path,
    ablation_type: str,
    centers: List[int],
    ablation_target: str = "all",
) -> None:
    """
    output_dir 내 center_{c}_{ablation_type}_{ablation_target}.npz 파일들을 읽어
    center layer별 hallu/trust prob_diff, logprob_diff를 시각화.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available, skipping visualization.")
        return

    from collections import defaultdict

    agg: Dict[str, Dict[int, List[float]]] = {
        "hallu": defaultdict(list),
        "trust": defaultdict(list),
    }
    agg_lp: Dict[str, Dict[int, List[float]]] = {
        "hallu": defaultdict(list),
        "trust": defaultdict(list),
    }

    loaded_centers = []
    for c in centers:
        npz_path = output_dir / f"center_{c}_{ablation_type}_{ablation_target}.npz"
        if not npz_path.exists():
            print(f"  [WARN] not found: {npz_path}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        kinds        = d["kind"]
        prob_diffs   = d["prob_diff"]
        logprob_diffs= d["logprob_diff"]
        for k, pd, lpd in zip(kinds, prob_diffs, logprob_diffs):
            if k in agg:
                agg[k][c].append(float(pd))
                agg_lp[k][c].append(float(lpd))
        loaded_centers.append(c)

    if not loaded_centers:
        print("[WARN] No npz files found, skipping plot.")
        return

    def center_stats(d: Dict[str, Dict[int, List[float]]], kind: str):
        means, sems = [], []
        for c in loaded_centers:
            vals = d[kind].get(c, [])
            if vals:
                arr = np.array(vals, dtype=np.float32)
                means.append(float(arr.mean()))
                sems.append(float(arr.std() / math.sqrt(len(arr))))
            else:
                means.append(float("nan"))
                sems.append(0.0)
        return np.array(means), np.array(sems)

    COLOR = {"hallu": "#d62728", "trust": "#1f77b4"}
    LABEL = {"hallu": "Hallucination tokens", "trust": "Truth tokens"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Zero-ablation (window): {ablation_type} / target={ablation_target}  |  AMBER generative task", fontsize=13)

    for ax, (data, ylabel, title) in zip(
        axes,
        [
            (agg,    "prob_diff (baseline − ablated)",     "Probability difference"),
            (agg_lp, "logprob_diff (baseline − ablated)",  "Log-probability difference"),
        ],
    ):
        for kind in ("hallu", "trust"):
            m, s = center_stats(data, kind)
            ax.plot(loaded_centers, m, color=COLOR[kind], label=LABEL[kind], linewidth=1.8)
            ax.fill_between(loaded_centers, m - s, m + s, color=COLOR[kind], alpha=0.18)

        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Center Layer")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.set_xticks(loaded_centers[::4])
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / f"zero_ablation_amber_{ablation_type}_{ablation_target}_aggregated.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Aggregated plot saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Window zero-ablation on AMBER generative task",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", default="run", choices=["run", "plot"],
                   help="run: ablation 실행 / plot: 저장된 npz 집계 후 시각화")
    p.add_argument("--model_path",    default=MODEL_PATH)
    p.add_argument("--query_file",    default=str(QUERY_FILE))
    p.add_argument("--image_dir",     default=str(IMAGE_DIR))
    p.add_argument("--label_json",    default=str(LABEL_JSON))
    p.add_argument("--output_dir",    default="./ablation/output_zero_ablation_amber")
    p.add_argument("--half",          type=int, default=2,
                   help="window 반경. window = half*2+1. 기본 2 → window=5")
    p.add_argument("--centers",       default="0-31",
                   help="순회할 center layer 범위 (run/plot 공통). 예: '0-31', '10-20'")
    p.add_argument("--ablation_type", default=["attn", "mlp", "full"],
                   nargs="+", choices=["full", "attn", "mlp"],
                   help="ablation 타입 (복수 가능): attn mlp full")
    p.add_argument("--ablation_target", default=["all"], nargs="+",
                   choices=["all", "image", "text"],
                   help="attention ablation 대상 토큰 (복수 가능): all=전체(기존), image=이미지 K/V 마스킹, text=텍스트 K/V 마스킹")
    p.add_argument("--conv_mode",     default="vicuna_v1")
    p.add_argument("--max_samples",   type=int, default=None,
                   help="처리할 최대 샘플 수 (None=전체)")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Plot-only mode ────────────────────────────────────────────────────────
    if args.mode == "plot":
        centers = parse_layer_spec(args.centers)
        for atype in args.ablation_type:
            for tgt in args.ablation_target:
                aggregate_and_plot(out_dir, atype, centers, tgt)
        return

    # ── Run mode: 모델 1회 로드 후 모든 center 순회 ───────────────────────────
    _setup_llava_path()

    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path
    from llava.utils import disable_torch_init

    MAX_LAYER = 31
    all_centers = parse_layer_spec(args.centers)
    ablation_types   = args.ablation_type
    ablation_targets = args.ablation_target

    def npz_path_for(c: int, atype: str, tgt: str) -> Path:
        return out_dir / f"center_{c}_{atype}_{tgt}.npz"

    # (atype, tgt) 쌍 중 하나라도 남은 center만 추림
    pending = [
        c for c in all_centers
        if any(
            not npz_path_for(c, t, tgt).exists()
            for t in ablation_types
            for tgt in ablation_targets
        )
    ]
    if not pending:
        print("All centers already done. Use --mode plot to visualize.")
        return

    print(f"Ablation types  : {ablation_types}")
    print(f"Ablation targets: {ablation_targets}")
    print(f"Window (half)  : {args.half}  →  window={args.half*2+1}")
    print(f"Centers todo   : {pending}")

    # Load label data and queries (공통)
    label_data = load_label_data(Path(args.label_json))
    with open(args.query_file, encoding="utf-8") as f:
        raw_queries = json.load(f)
    queries_by_id = {q["id"]: q for q in raw_queries}

    if args.max_samples is not None:
        label_data = label_data[: args.max_samples]
    print(f"Samples: {len(label_data)}")

    # Load model once
    disable_torch_init()
    model_name = get_model_name_from_path(os.path.expanduser(args.model_path))
    print(f"Loading model: {model_name} ...")
    tokenizer, model, image_processor, _ = load_pretrained_model(
        os.path.expanduser(args.model_path), None, model_name
    )
    model.eval()
    n_layers = len(model.model.layers)
    print(f"  n_layers={n_layers}")

    # Center loop (모델 재로드 없음)
    for center in pending:
        lo = max(0, center - args.half)
        hi = min(MAX_LAYER, center + args.half)
        ablation_layers = list(range(lo, hi + 1))
        valid_layers = [l for l in ablation_layers if l < n_layers]

        # 이 center에서 아직 완료 안 된 (atype, tgt) 쌍만 추림
        pending_types = [t for t in ablation_types
                         if any(not npz_path_for(center, t, tgt).exists()
                                for tgt in ablation_targets)]
        pending_tgts  = [tgt for tgt in ablation_targets
                         if any(not npz_path_for(center, t, tgt).exists()
                                for t in ablation_types)]

        print(f"\n=== center={center}  window=[{lo},{hi}]  "
              f"types={pending_types}  targets={pending_tgts} ===")

        # Dict[atype][target] → List[dict] 누적
        combo_results: Dict[str, Dict[str, List[dict]]] = {
            t: {tgt: [] for tgt in pending_tgts} for t in pending_types
        }
        for item in tqdm(label_data, desc=f"c={center}", leave=False):
            sid = item["id"]
            query = queries_by_id.get(sid)
            if query is None:
                continue

            sample_results = process_sample(
                item=item,
                query=query,
                model=model,
                tokenizer=tokenizer,
                image_processor=image_processor,
                image_dir=args.image_dir,
                ablation_layers=valid_layers,
                ablation_types=pending_types,
                image_token_index=IMAGE_TOKEN_INDEX,
                center_layer=center,
                ablation_targets=pending_tgts,
                conv_mode=args.conv_mode,
            )
            for t, tgt_dict in sample_results.items():
                for tgt, recs in tgt_dict.items():
                    combo_results[t][tgt].extend(recs)
            torch.cuda.empty_cache()

        for atype, tgt_dict in combo_results.items():
            for tgt, all_results in tgt_dict.items():
                npz_path = npz_path_for(center, atype, tgt)
                if all_results:
                    np.savez(
                        npz_path,
                        sid          = np.array([r["sid"]          for r in all_results], dtype=np.int32),
                        pos          = np.array([r["pos"]           for r in all_results], dtype=np.int32),
                        kind         = np.array([r["kind"]          for r in all_results]),
                        center_layer = np.array([r["center_layer"]  for r in all_results], dtype=np.int32),
                        prob_diff    = np.array([r["prob_diff"]     for r in all_results], dtype=np.float32),
                        logprob_diff = np.array([r["logprob_diff"]  for r in all_results], dtype=np.float32),
                        base_prob    = np.array([r["base_prob"]     for r in all_results], dtype=np.float32),
                        abl_prob     = np.array([r["abl_prob"]      for r in all_results], dtype=np.float32),
                        base_logit   = np.array([r["base_logit"]    for r in all_results], dtype=np.float32),
                        abl_logit    = np.array([r["abl_logit"]     for r in all_results], dtype=np.float32),
                        token_id     = np.array([r["token_id"]      for r in all_results], dtype=np.int32),
                    )
                    print(f"  Saved {len(all_results)} records [{atype}/{tgt}] → {npz_path}")
                else:
                    print(f"  [WARN] No results for center={center} type={atype} target={tgt}")


if __name__ == "__main__":
    main()
