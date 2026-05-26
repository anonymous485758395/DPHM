#!/usr/bin/env python3
"""
amber_module_lpi.py

레이어별 attention / MLP / 합산 전후의 raw logit / prob / log_prob 저장.

저장 키 (shape: N_tokens x NUM_LAYERS):
  logit_pre / logit_mid / logit_post   : target token raw logit (softmax 전)
  prob_pre  / prob_mid  / prob_post    : target token softmax 확률
  lp_pre    / lp_mid    / lp_post      : target token log softmax (log prob)

차이는 후처리에서 계산:
  attn diff     = *_mid  - *_pre
  mlp  diff     = *_post - *_mid
  attn+mlp diff = *_post - *_pre

Usage
-----
  python amber_module_lpi.py
  python amber_module_lpi.py --n_samples 50 --output_npz ./logit_module.npz
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from amber_head_lpi import (
    NUM_LAYERS,
    load_label_data,
    load_pt,
    load_weights,
)

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DTYPE  = torch.float32


def _raw_logit(states: torch.Tensor, gamma: torch.Tensor, u_yt: torch.Tensor) -> torch.Tensor:
    """states: (N, D) -> raw logit at y_t: (N,). 전체 vocab projection 없이 단일 벡터 내적."""
    rms = states.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-12)
    return ((states / rms) * gamma) @ u_yt


def _prob_logprob(
    states: torch.Tensor,
    gamma: torch.Tensor,
    U: torch.Tensor,
    y_t: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """states: (N, D) -> (prob, log_prob) at y_t: each (N,). 전체 vocab softmax 사용."""
    rms    = states.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-12)
    normed = (states / rms) * gamma          # (N, D)
    logits = normed @ U.T                    # (N, V)
    log_p  = torch.nn.functional.log_softmax(logits, dim=-1)[:, y_t]
    prob   = log_p.exp()
    return prob, log_p


def compute_logits_for_sample(
    pt_data: dict,
    token_positions: List[Tuple[int, int]],
    gamma_final: torch.Tensor,
    U: torch.Tensor,
) -> Tuple[np.ndarray, ...]:
    """Per-token, per-layer logit / prob / log_prob.
    Returns (logit_pre, logit_mid, logit_post,
             prob_pre,  prob_mid,  prob_post,
             lp_pre,    lp_mid,    lp_post)  each (N, L).
    """
    phs  = pt_data["prompt_hidden_states"]
    gmo  = pt_data["gen_mlp_outputs"]
    gem  = pt_data.get("gen_embeddings")
    ppas = pt_data["prompt_post_attn_states"]
    gao  = pt_data["gen_attn_outputs"]

    prompt_len = int(phs[0].shape[0])
    N = len(token_positions)
    logit_pre  = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    logit_mid  = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    logit_post = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    prob_pre   = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    prob_mid   = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    prob_post  = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    lp_pre     = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    lp_mid     = np.zeros((N, NUM_LAYERS), dtype=np.float32)
    lp_post    = np.zeros((N, NUM_LAYERS), dtype=np.float32)

    gen_component_offset = 0
    if gem is not None and gao and gmo:
        gem_steps = int(gem.shape[0])
        component_steps = min(int(gao[0].shape[0]), int(gmo[0].shape[0]))
        # Current component_state logs include the prefill prompt-last state as
        # gen_*[0], while gen_embeddings starts at the first generated token.
        if component_steps == gem_steps + 1:
            gen_component_offset = 1

    for ti, (pos, y_t) in enumerate(token_positions):
        u_yt = U[y_t].to(_DEVICE, _DTYPE)  # (D,)

        h_pres, h_mids, h_posts = [], [], []
        if pos == 0:
            q = prompt_len - 1
            for l in range(NUM_LAYERS):
                h_pres.append(phs[l][q].to(_DTYPE))
                h_mids.append(ppas[l][q].to(_DTYPE))
                h_posts.append(phs[l + 1][q].to(_DTYPE))
        else:
            # gen_ids[pos]를 예측하는 시점 = gen_ids[pos-1]이 query인 decode step
            embed_step = pos - 1
            component_step = (pos - 1) + gen_component_offset
            if gem is not None and not (0 <= embed_step < int(gem.shape[0])):
                raise IndexError(f"gen_embeddings step out of range: pos={pos}, step={embed_step}")
            if not (0 <= component_step < int(gao[0].shape[0])) or not (0 <= component_step < int(gmo[0].shape[0])):
                raise IndexError(
                    f"gen component step out of range: pos={pos}, step={component_step}, "
                    f"gao_steps={int(gao[0].shape[0])}, gmo_steps={int(gmo[0].shape[0])}"
                )
            for l in range(NUM_LAYERS):
                if l > 0:
                    h_pre = gmo[l - 1][component_step].to(_DTYPE)
                elif gem is not None:
                    h_pre = gem[embed_step].to(_DTYPE)
                else:
                    h_pre = phs[NUM_LAYERS][-1].to(_DTYPE)
                h_pres.append(h_pre)
                h_mids.append(gao[l][component_step].to(_DTYPE))
                h_posts.append(gmo[l][component_step].to(_DTYPE))

        pre_t  = torch.stack(h_pres).to(_DEVICE)   # (L, D)
        mid_t  = torch.stack(h_mids).to(_DEVICE)
        post_t = torch.stack(h_posts).to(_DEVICE)

        logit_pre[ti]  = _raw_logit(pre_t,  gamma_final, u_yt).cpu().numpy()
        logit_mid[ti]  = _raw_logit(mid_t,  gamma_final, u_yt).cpu().numpy()
        logit_post[ti] = _raw_logit(post_t, gamma_final, u_yt).cpu().numpy()

        p, lp = _prob_logprob(pre_t,  gamma_final, U, int(y_t))
        prob_pre[ti]  = p.cpu().numpy();  lp_pre[ti]  = lp.cpu().numpy()
        p, lp = _prob_logprob(mid_t,  gamma_final, U, int(y_t))
        prob_mid[ti]  = p.cpu().numpy();  lp_mid[ti]  = lp.cpu().numpy()
        p, lp = _prob_logprob(post_t, gamma_final, U, int(y_t))
        prob_post[ti] = p.cpu().numpy();  lp_post[ti] = lp.cpu().numpy()

    return (logit_pre, logit_mid, logit_post,
            prob_pre,  prob_mid,  prob_post,
            lp_pre,    lp_mid,    lp_post)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n_samples",  type=int,  default=-1)
    p.add_argument("--sample_id",  type=int,  default=-1)
    p.add_argument("--output_dir", type=Path, default=Path("/dataset/data/chair_500_llava13b/Generative_Task/module_lpi"))
    p.add_argument("--output_npz", type=Path, default=None)
    p.add_argument("--hs_dir",     type=Path, default=Path("/dataset/data/chair_500_llava13b/Generative_Task/component_state_logs"))
    p.add_argument("--label_json", type=Path, default=Path("/dataset/data/chair_500_llava13b/Generative_Task/responses_llava13b_token_labels.json"))
    p.add_argument("--model_path", type=str,  default="liuhaotian/llava-v1.5-13b")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Loading model weights (gamma, U only) ===")
    _, _, _, gamma_final, U = load_weights(args.model_path)
    gamma_final = gamma_final.to(_DEVICE, _DTYPE)
    U           = U.to(_DEVICE, _DTYPE)

    print("=== Loading label data ===")
    all_items = load_label_data(args.label_json)

    if args.sample_id != -1:
        target = [it for it in all_items if it.get("id", it.get("image_id")) == args.sample_id]
        if not target:
            raise ValueError(f"sample_id={args.sample_id} not found")
    elif args.n_samples == -1:
        target = all_items
    else:
        hallu_items = [it for it in all_items if it.get("is_hallucinated")]
        target = hallu_items[: args.n_samples]

    raw: dict = {
        "hallu": {"pre": [], "mid": [], "post": [],
                  "prob_pre": [], "prob_mid": [], "prob_post": [],
                  "lp_pre": [], "lp_mid": [], "lp_post": [],
                  "sid": [], "pos": [], "y": []},
        "truth": {"pre": [], "mid": [], "post": [],
                  "prob_pre": [], "prob_mid": [], "prob_post": [],
                  "lp_pre": [], "lp_mid": [], "lp_post": [],
                  "sid": [], "pos": [], "y": []},
    }
    skipped = 0

    for item in tqdm(target, desc="module logit"):
        sid  = item.get("id", item.get("image_id"))
        pt   = load_pt(sid, args.hs_dir)
        if pt is None:
            skipped += 1
            continue
        for key in ("prompt_post_attn_states", "gen_attn_outputs"):
            if key not in pt:
                print(f"  [SKIP] id={sid}: missing {key}")
                skipped += 1
                pt = None
                break
        if pt is None:
            continue

        oids = pt["output_ids"]
        if isinstance(oids, torch.Tensor) and oids.dim() > 1:
            oids = oids.squeeze(0)
        gen_ids = oids[1:-1]

        def _positions(indices):
            return [(int(p), int(gen_ids[p].item())) for p in indices if 0 <= p < len(gen_ids)]

        for tag, key in [("hallu", "hallu_token_indices"), ("truth", "truth_token_indices")]:
            positions = _positions(item.get(key, []))
            if not positions:
                continue
            try:
                (lp, lm, lo,
                 pp, pm, po,
                 llp, llm, llo) = compute_logits_for_sample(pt, positions, gamma_final, U)
            except Exception as e:
                print(f"  [ERROR] id={sid} tag={tag}: {e}")
                continue
            r = raw[tag]
            for ti, (pos, y_t) in enumerate(positions):
                r["pre"].append(lp[ti]);  r["mid"].append(lm[ti]);  r["post"].append(lo[ti])
                r["prob_pre"].append(pp[ti]); r["prob_mid"].append(pm[ti]); r["prob_post"].append(po[ti])
                r["lp_pre"].append(llp[ti]); r["lp_mid"].append(llm[ti]); r["lp_post"].append(llo[ti])
                r["sid"].append(sid); r["pos"].append(pos); r["y"].append(y_t)

    def _stack(lst):
        return np.stack(lst).astype(np.float32) if lst else np.zeros((0, NUM_LAYERS), np.float32)

    out_npz = args.output_npz or (args.output_dir / "logit_module.npz")
    np.savez_compressed(
        out_npz,
        logit_pre_hallu  = _stack(raw["hallu"]["pre"]),
        logit_mid_hallu  = _stack(raw["hallu"]["mid"]),
        logit_post_hallu = _stack(raw["hallu"]["post"]),
        prob_pre_hallu   = _stack(raw["hallu"]["prob_pre"]),
        prob_mid_hallu   = _stack(raw["hallu"]["prob_mid"]),
        prob_post_hallu  = _stack(raw["hallu"]["prob_post"]),
        lp_pre_hallu     = _stack(raw["hallu"]["lp_pre"]),
        lp_mid_hallu     = _stack(raw["hallu"]["lp_mid"]),
        lp_post_hallu    = _stack(raw["hallu"]["lp_post"]),
        sample_id_hallu  = np.array(raw["hallu"]["sid"], dtype=np.int32),
        token_pos_hallu  = np.array(raw["hallu"]["pos"], dtype=np.int32),
        token_id_hallu   = np.array(raw["hallu"]["y"],   dtype=np.int32),
        logit_pre_truth  = _stack(raw["truth"]["pre"]),
        logit_mid_truth  = _stack(raw["truth"]["mid"]),
        logit_post_truth = _stack(raw["truth"]["post"]),
        prob_pre_truth   = _stack(raw["truth"]["prob_pre"]),
        prob_mid_truth   = _stack(raw["truth"]["prob_mid"]),
        prob_post_truth  = _stack(raw["truth"]["prob_post"]),
        lp_pre_truth     = _stack(raw["truth"]["lp_pre"]),
        lp_mid_truth     = _stack(raw["truth"]["lp_mid"]),
        lp_post_truth    = _stack(raw["truth"]["lp_post"]),
        sample_id_truth  = np.array(raw["truth"]["sid"], dtype=np.int32),
        token_pos_truth  = np.array(raw["truth"]["pos"], dtype=np.int32),
        token_id_truth   = np.array(raw["truth"]["y"],   dtype=np.int32),
        num_layers       = np.int32(NUM_LAYERS),
    )
    print(f"Saved -> {out_npz}")
    print(f"  hallu tokens: {len(raw['hallu']['sid'])}, truth tokens: {len(raw['truth']['sid'])}")
    print(f"  skipped samples: {skipped}")

    del U, gamma_final
    gc.collect()


if __name__ == "__main__":
    main()
