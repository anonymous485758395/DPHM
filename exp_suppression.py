#!/usr/bin/env python3
"""
Single-pass AMBER/POPE inference with **attention head** intervention + **FFN neuron zero** ablation.

`sleep.bash` 는 `inference_ffn_neuron_ablation_rand500.py` 와 `inference_head_ablation.py` 를 **별도 프로세스**로
순차 실행한다. 이 파일은 두 intervention 을 **같은 생성 루프**에서 동시에 켠다
(prefill 무패치 → 마지막 프롬프트 토큰 재실행 + 디코드 구간에서만 둘 다 활성; `inference_head_ablation` / FFN 스크립트와 동일한 훅 스테이지).

필요 입력:
  • 헤드: `--head_spec` (예: ``L24H24,L30H12``) + `--action_type` / `--enhance_scale_value` 등 head 쪽과 동일
  • 뉴런: `inference_ffn_neuron_ablation_rand500.py` 가 저장한 **neuron subset JSON** (`pairs` 필드)

예:
  python3 inference_head_ffn_combined_rand500.py \\
    --benchmark amber \\
    --query_file .../query_generative_rand500.json \\
    --image_dir .../image \\
    --model_path .../llava-v1.5-7b \\
    --output_dir .../combined_out \\
    --neuron_subset_json .../neuron_subsets_cache/*_pLK.json \\
    --head_spec "L24H24,L30H12" \\
    --action_type enhance_scale --enhance_scale_value 2.0 \\
    --output_filename amber_combined_test.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
from PIL import Image
from tqdm import tqdm

# 동일 디렉터리 모듈 (실행: cd .../mycode_increment && python3 inference_head_ffn_combined_rand500.py)
from inference_ffn_neuron_ablation_rand500 import (
    FFNNeuronZeroPatches,
    _greedy_decode_with_past,
    load_neuron_set,
    pairs_to_by_layer,
)
from inference_head_ablation import (
    MultiMeanReplaceHead,
    _ends_with_repeat_pattern,
    _setup_llava_path,
    load_queries,
    parse_head_spec,
)


def load_queries_combined(benchmark: str, query_file: str) -> list:
    if benchmark == "mme":
        from mme_benchmark import load_queries_mme, MME_DEFAULT_ROOT
        return load_queries_mme(query_file or MME_DEFAULT_ROOT)
    return load_queries(benchmark, query_file)


def run_inference_head_ffn_combined(
    *,
    queries: List[dict],
    image_dir: str,
    model_path: str,
    head_list: Optional[List[Tuple[int, int]]],
    head_label: str,
    ablate_by_layer: Dict[int, Set[int]],
    benchmark: str,
    conv_mode: str = "vicuna_v1",
    max_new_tokens_gen: int = 1024,
    max_new_tokens_disc: int = 16,
    print_each_response: bool = False,
    token_repeat_n: int = 20,
    max_repeat_responses: int = 25,
    action_type: str = "enhance_scale",
    enhance_scale_value: float = 2.0,
    exclude_targets: bool = False,
    neuron_only: bool = False,
) -> Tuple[List[dict], bool]:
    _setup_llava_path()

    from llava.constants import (
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from llava.conversation import conv_templates
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from llava.utils import disable_torch_init

    disable_torch_init()
    model_path_exp = os.path.expanduser(model_path)
    model_name = get_model_name_from_path(model_path_exp)
    print(f"Loading model: {model_name} from {model_path_exp} ...")
    tokenizer, model, image_processor, _ = load_pretrained_model(model_path_exp, None, model_name)

    n_neuron = sum(len(s) for s in ablate_by_layer.values())
    _neuron_mode = "mean_replace_excl" if (action_type == "mean_replace" and exclude_targets) else "zero"
    if neuron_only:
        print(f"  Neuron-only: FFN {_neuron_mode} ({n_neuron} neuron dims across {len(ablate_by_layer)} layer(s))")
    else:
        _intr = ""
        if action_type == "enhance_scale":
            _intr = f" | α={enhance_scale_value}"
        if exclude_targets:
            _intr += " | exclude_targets=ON"
        nh = len(head_list) if head_list is not None else 0
        print(
            f"  Combined: heads={head_label!r} ({nh} head(s)){_intr} "
            f"+ FFN {_neuron_mode} ({n_neuron} neuron dims across {len(ablate_by_layer)} layer(s))"
        )

    yes_no_re = re.compile(r"\b(yes|no)\b", re.IGNORECASE)

    def extract_yes_no(text: str) -> str:
        m = yes_no_re.search(text.strip())
        return m.group(0).capitalize() if m else "No"

    results: List[dict] = []
    _repeat_count = 0
    _desc = head_label if len(head_label) <= 36 else head_label[:33] + "..."

    for item in tqdm(queries, desc=f"Infer[head+ffn:{_desc}]"):
        sid = item["id"]
        image_file = item["image"]
        query = item.get("query", "")
        category = item.get("category")
        gt_label = item.get("label")

        from mme_benchmark import generation_settings_for_benchmark, resolve_mme_image_path

        add_suffix, do_extract_yn, max_new_tokens = generation_settings_for_benchmark(
            benchmark, sid, max_new_tokens_gen, max_new_tokens_disc,
        )
        if add_suffix:
            query = query.rstrip(".?!") + "\nAnswer the question using a single word: Yes or No.\n"

        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + query
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + query

        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = (
            tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
            .unsqueeze(0)
            .cuda()
        )
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)

        if benchmark == "mme":
            image_path = str(resolve_mme_image_path(image_dir, category or "", image_file))
        else:
            image_path = os.path.join(image_dir, image_file)
        image = Image.open(image_path).convert("RGB")
        image_tensor = process_images([image], image_processor, model.config)[0]

        try:
            with torch.inference_mode():
                prefill_out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    images=image_tensor.unsqueeze(0).half().cuda(),
                    image_sizes=[image.size],
                    use_cache=True,
                    output_hidden_states=False,
                    return_dict=True,
                )
        except Exception as e:
            print(f"  [ERR] id={sid}: prefill failed: {e}")
            continue

        past_kv = prefill_out.past_key_values
        del prefill_out
        torch.cuda.empty_cache()

        if neuron_only:
            head_ctx = contextlib.nullcontext()
        else:
            head_ctx = MultiMeanReplaceHead(
                model,
                head_list,
                action_type=action_type,
                enhance_scale_value=enhance_scale_value,
                exclude_targets=exclude_targets,
            )
        ffn_ctx = FFNNeuronZeroPatches(model, ablate_by_layer, action_type=action_type, exclude_targets=exclude_targets, enhance_scale_value=enhance_scale_value)
        try:
            with head_ctx:
                with ffn_ctx:
                    _T_exp = past_kv[0][0].shape[2]
                    _trunc_kv = tuple((k[:, :, :-1, :], v[:, :, :-1, :]) for k, v in past_kv)
                    _attn_first = torch.ones(
                        1, _T_exp, device=input_ids.device, dtype=attention_mask.dtype
                    )
                    _fi = model.prepare_inputs_for_generation(
                        input_ids=input_ids[:, -1:],
                        past_key_values=_trunc_kv,
                        attention_mask=_attn_first,
                        use_cache=True,
                        images=image_tensor.unsqueeze(0).half().cuda(),
                        image_sizes=[image.size],
                    )
                    with torch.inference_mode():
                        _first_logits = model(**_fi, return_dict=True).logits

                    output_ids = _greedy_decode_with_past(
                        model,
                        tokenizer,
                        input_ids,
                        attention_mask,
                        image_tensor,
                        image,
                        past_kv,
                        _first_logits,
                        max_new_tokens,
                        add_suffix,
                        token_repeat_n,
                    )
        except Exception as e:
            print(f"  [ERR] id={sid}: generation failed: {e}")
            continue
        finally:
            torch.cuda.empty_cache()

        decode_ids = output_ids[:, input_ids.shape[1] :]
        raw = tokenizer.batch_decode(decode_ids, skip_special_tokens=True)[0].strip()
        response = extract_yes_no(raw) if do_extract_yn else raw

        record: dict = {"id": sid, "response": response}
        if category is not None:
            record["category"] = category
        if gt_label is not None:
            record["label"] = gt_label
        if benchmark == "mme":
            record["mme_image_name"] = item.get("mme_image_name")
            record["mme_question"] = item.get("mme_question")
            record["mme_gt"] = item.get("mme_gt", item.get("label"))
        results.append(record)

        if print_each_response:
            print(f"[sample] id={sid}  response={response.replace(chr(10), ' ')!r}", flush=True)

        if token_repeat_n > 0 and max_repeat_responses > 0 and not add_suffix:
            gen_ids = output_ids[0, input_ids.shape[1] :].tolist()
            if _ends_with_repeat_pattern(gen_ids, token_repeat_n):
                _repeat_count += 1
                print(
                    f"  [repeat] id={sid} — repeat x{token_repeat_n} "
                    f"({_repeat_count}/{max_repeat_responses})",
                    flush=True,
                )
                if _repeat_count >= max_repeat_responses:
                    print(f"  [repeat] {max_repeat_responses} repeats → early stop.", flush=True)
                    return results, True

    return results, False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Combined head intervention + FFN neuron zero ablation (single inference pass)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--benchmark", required=True, choices=["amber", "pope", "mme"])
    p.add_argument("--query_file", type=str, default="")
    p.add_argument("--image_dir", type=str, default="")
    p.add_argument("--mme_results_dir", type=str, default="")
    p.add_argument("--model_path", type=str, default="/dataset/daeun/dani/LVLM/llava-v1.5-7b")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--output_filename", type=str, required=True, help="e.g. amber_combined_x.json")
    p.add_argument("--conv_mode", type=str, default="vicuna_v1")

    p.add_argument(
        "--neuron_subset_json",
        type=Path,
        required=True,
        help="neuron_subsets_cache/*.json from inference_ffn_neuron_ablation_rand500 (must contain pairs)",
    )
    p.add_argument("--head_spec", type=str, default=None, help='e.g. "L24H24,L30H12" (--neuron_only 시 생략 가능)')
    p.add_argument("--neuron_only", action="store_true", help="head 개입 없이 FFN neuron ablation만 수행")

    p.add_argument(
        "--action_type",
        type=str,
        default="enhance_scale",
        choices=["mean_replace", "same_unify", "enhance_scale", "zero_ablation"],
    )
    p.add_argument("--enhance_scale_value", type=float, default=2.0)
    p.add_argument("--exclude_targets", action="store_true")

    p.add_argument("--max_new_tokens_gen", type=int, default=1024)
    p.add_argument("--max_new_tokens_disc", type=int, default=16)
    p.add_argument("--print_each_response", action="store_true")
    p.add_argument("--token_repeat_n", type=int, default=20)
    p.add_argument("--max_repeat_responses", type=int, default=500)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.neuron_subset_json is None:
        raise SystemExit("--neuron_subset_json is required")
    if not args.neuron_subset_json.is_file():
        raise SystemExit(f"neuron_subset_json not found: {args.neuron_subset_json}")

    pairs, neuron_meta = load_neuron_set(args.neuron_subset_json)
    if not pairs:
        raise SystemExit("neuron subset has empty pairs")
    ablate_by = pairs_to_by_layer(pairs)

    if args.neuron_only:
        head_list = None
        head_label = "neuron_only"
    else:
        if not args.head_spec:
            raise SystemExit("--head_spec 이 필요합니다 (--neuron_only 없이 실행 시)")
        head_list = parse_head_spec(args.head_spec)
        if not head_list:
            raise SystemExit("head_spec parsed to empty head_list")
        head_label = args.head_spec.replace(",", "_")
    if args.benchmark == "mme":
        from mme_benchmark import MME_DEFAULT_ROOT

        mme_root = args.query_file or args.image_dir or MME_DEFAULT_ROOT
        args.image_dir = mme_root
        queries = load_queries_combined(args.benchmark, mme_root)
    else:
        if not args.query_file or not args.image_dir:
            raise SystemExit("--query_file and --image_dir are required for amber/pope")
        queries = load_queries_combined(args.benchmark, args.query_file)
    if not queries:
        raise SystemExit(f"No queries loaded (benchmark={args.benchmark})")
    print(f"Loaded {len(queries)} queries (benchmark={args.benchmark})")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / args.output_filename

    if out_path.exists():
        print(f"[SKIP] exists: {out_path}")
        return

    n_ablated = sum(len(s) for s in ablate_by.values())
    config = {
        "benchmark": args.benchmark,
        "model_path": args.model_path,
        "intervention": "neuron_only" if args.neuron_only else "head_ffn_combined",
        "neuron_subset_json": str(args.neuron_subset_json.resolve()),
        "neuron_meta": neuron_meta,
        "ablate_by_layer": {str(k): sorted(v) for k, v in sorted(ablate_by.items())},
        "n_ablated": n_ablated,
        "token_repeat_n": args.token_repeat_n,
        "max_repeat_responses": args.max_repeat_responses,
    }
    if not args.neuron_only:
        config.update({
            "head_spec": args.head_spec,
            "head_list": [[int(l), int(h)] for l, h in head_list],
            "action_type": args.action_type,
            "enhance_scale_value": args.enhance_scale_value,
            "exclude_targets": args.exclude_targets,
        })

    results, early_stop = run_inference_head_ffn_combined(
        queries=queries,
        image_dir=args.image_dir,
        model_path=args.model_path,
        head_list=head_list,
        head_label=head_label,
        ablate_by_layer=ablate_by,
        benchmark=args.benchmark,
        conv_mode=args.conv_mode,
        max_new_tokens_gen=args.max_new_tokens_gen,
        max_new_tokens_disc=args.max_new_tokens_disc,
        print_each_response=args.print_each_response,
        token_repeat_n=args.token_repeat_n,
        max_repeat_responses=args.max_repeat_responses,
        action_type=args.action_type,
        enhance_scale_value=args.enhance_scale_value,
        exclude_targets=args.exclude_targets,
        neuron_only=args.neuron_only,
    )

    if early_stop:
        print("[early stop] not saving JSON")
        return

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"config": config, "data": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(results)} samples → {out_path}")

    if args.benchmark == "mme":
        from mme_benchmark import write_mme_your_results

        mme_out = args.mme_results_dir or str(args.output_dir / "mme_Your_Results")
        write_mme_your_results(results, mme_out)
        print(f"Run eval: python3 .../MME_Benchmark/eval_tool/calculation.py --results_dir {mme_out}")


if __name__ == "__main__":
    main()
