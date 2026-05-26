#!/usr/bin/env python3
"""Generate model-generalization LPI/BC-Score figures for the paper."""

from __future__ import annotations

import gc
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("/dataset/only_for_paper/figure")

MODELS = [
    {
        "key": "qwen2vl7b",
        "name": "Qwen2-VL-7B",
        "module": Path("/dataset/data/chair_500_qwen2/Generative_Task/qwen_module_lpi/qwen_logit_module.npz"),
        "head": Path("/dataset/data/chair_500_qwen2/Generative_Task/head_lpi/qwen_lpi_per_token_attn_head.npz"),
        "neuron": Path("/dataset/data/chair_500_qwen2/Generative_Task/neuron_lpi/qwen_lpi_per_token_ffn_neuron.npz"),
        "ablate": Path("/dataset/only_for_paper/ffn_neuron_lpi/qwen2/lpi_per_token_ffn_neuron_true_head_ablate_top70_positive.npz"),
    },
    {
        "key": "internvl7b",
        "name": "InternVL-7B",
        "module": Path("/dataset/data/chair_500_internvl_chat/Generative_Task/module_lpi/internvl_chat_logit_module.npz"),
        "head": Path("/dataset/data/chair_500_internvl_chat/Generative_Task/head_lpi/internvl_chat_lpi_per_token_attn_head.npz"),
        "neuron": Path("/dataset/data/chair_500_internvl_chat/Generative_Task/neuron_lpi/internvl_chat_lpi_per_token_ffn_neuron.npz"),
        "ablate": Path("/dataset/only_for_paper/ffn_neuron_lpi/internvl/lpi_per_token_ffn_neuron_true_head_ablate_top70_positive.npz"),
    },
    {
        "key": "llava15_13b",
        "name": "LLaVA-1.5-13B",
        "module": Path("/dataset/data/chair_500_llava13b/Generative_Task/module_lpi/logit_module.npz"),
        "head": Path("/dataset/data/chair_500_llava13b/Generative_Task/head_lpi/lpi_per_token.npz"),
        "neuron": Path("/dataset/data/chair_500_llava13b/Generative_Task/neuron_lpi/lpi_per_token.npz"),
        "ablate": Path("/dataset/only_for_paper/ffn_neuron_lpi/llava13b/lpi_per_token_ffn_neuron_true_head_ablate_top70_positive.npz"),
    },
]

ORANGE = "#F08D39"
BLUE = "#3852B4"
GREEN = "#59A14F"
RED = "#D62728"
DARK = "#333333"
GRID = "#D8DDE3"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sem(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    n = np.maximum(1, np.sum(~np.isnan(arr), axis=axis))
    return np.nanstd(arr, axis=axis) / np.sqrt(n)


def rankdata_average(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return ranks


def corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std()))


def load_module(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    n_layers = int(z["num_layers"]) if "num_layers" in z.files else z["lp_pre_hallu"].shape[1]
    out: dict[str, np.ndarray] = {"layers": np.arange(n_layers)}
    for kind in ("hallu", "truth"):
        attn = z[f"lp_mid_{kind}"].astype(np.float64) - z[f"lp_pre_{kind}"].astype(np.float64)
        mlp = z[f"lp_post_{kind}"].astype(np.float64) - z[f"lp_mid_{kind}"].astype(np.float64)
        out[f"attn_{kind}_mean"] = np.nanmean(attn, axis=0)
        out[f"attn_{kind}_sem"] = sem(attn, axis=0)
        out[f"mlp_{kind}_mean"] = np.nanmean(mlp, axis=0)
        out[f"mlp_{kind}_sem"] = sem(mlp, axis=0)
    out["attn_bc"] = out["attn_hallu_mean"] - out["attn_truth_mean"]
    out["mlp_bc"] = out["mlp_hallu_mean"] - out["mlp_truth_mean"]
    return out


def load_head(path: Path) -> dict[str, np.ndarray | float | int]:
    z = np.load(path)
    hallu = z["lpi_hallu"].astype(np.float64)
    truth = z["lpi_truth"].astype(np.float64)
    n_h = hallu.shape[0]
    n_t = truth.shape[0]
    n = n_h + n_t
    p = n_h / n

    hallu_mean = np.nanmean(hallu, axis=0)
    truth_mean = np.nanmean(truth, axis=0)
    bc = hallu_mean - truth_mean
    all_sum = np.nansum(hallu, axis=0) + np.nansum(truth, axis=0)
    all_sumsq = np.nansum(hallu * hallu, axis=0) + np.nansum(truth * truth, axis=0)
    all_mean = all_sum / n
    all_std = np.sqrt(np.maximum(all_sumsq / n - all_mean * all_mean, 0))
    r = np.divide(bc * np.sqrt(p * (1 - p)), all_std, out=np.full_like(bc, np.nan), where=all_std > 0)

    text_bc = np.nanmean(z["lpi_text_hallu"].astype(np.float64), axis=0) - np.nanmean(
        z["lpi_text_truth"].astype(np.float64), axis=0
    )
    img_bc = np.nanmean(z["lpi_img_hallu"].astype(np.float64), axis=0) - np.nanmean(
        z["lpi_img_truth"].astype(np.float64), axis=0
    )
    flat_bc = bc.reshape(-1)
    flat_r = r.reshape(-1)
    valid = np.isfinite(flat_bc) & np.isfinite(flat_r)
    top_idx = np.argsort(flat_bc)[::-1][:50]
    text_mean = float(text_bc.reshape(-1)[top_idx].mean())
    img_mean = float(img_bc.reshape(-1)[top_idx].mean())
    denom = text_mean + img_mean
    return {
        "bc": bc,
        "r": r,
        "pearson": corr(flat_bc[valid], flat_r[valid]),
        "spearman": corr(rankdata_average(flat_bc[valid]), rankdata_average(flat_r[valid])),
        "top50_bc_mean": float(flat_bc[top_idx].mean()),
        "text_mean": text_mean,
        "img_mean": img_mean,
        "text_pct": 100 * text_mean / denom,
        "img_pct": 100 * img_mean / denom,
        "n_hallu": n_h,
        "n_truth": n_t,
    }


def sums_and_sumsq(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr)
    return arr.sum(axis=0, dtype=np.float64), np.einsum("ijk,ijk->jk", arr, arr, dtype=np.float64, optimize=True)


def load_neuron_scatter(path: Path) -> dict[str, np.ndarray | float | int]:
    with np.load(path) as z:
        hallu = z["lpi_hallu"]
        truth = z["lpi_truth"]
        n_h = hallu.shape[0]
        n_t = truth.shape[0]
        sum_h, ss_h = sums_and_sumsq(hallu)
        gc.collect()
        sum_t, ss_t = sums_and_sumsq(truth)
        gc.collect()
    n = n_h + n_t
    p = n_h / n
    bc = sum_h / n_h - sum_t / n_t
    mean_all = (sum_h + sum_t) / n
    std_all = np.sqrt(np.maximum((ss_h + ss_t) / n - mean_all * mean_all, 0))
    r = np.divide(bc * np.sqrt(p * (1 - p)), std_all, out=np.full_like(bc, np.nan), where=std_all > 0)
    flat_bc = bc.reshape(-1)
    flat_r = r.reshape(-1)
    valid = np.isfinite(flat_bc) & np.isfinite(flat_r)
    return {
        "bc": flat_bc,
        "r": flat_r,
        "pearson": corr(flat_bc[valid], flat_r[valid]),
        "spearman": corr(rankdata_average(flat_bc[valid]), rankdata_average(flat_r[valid])),
        "n_neurons": int(valid.sum()),
    }


def load_neuron_layer_drop(base_path: Path, ablate_path: Path) -> pd.DataFrame:
    with np.load(base_path) as z:
        base_h = z["lpi_hallu"].mean(axis=0, dtype=np.float64)
        gc.collect()
        base_t = z["lpi_truth"].mean(axis=0, dtype=np.float64)
        gc.collect()
    with np.load(ablate_path) as z:
        ablated_h = z["lpi_hallu"].mean(axis=0, dtype=np.float64)
        gc.collect()

    score = base_h - base_t
    n_layers, n_neurons = score.shape
    rows = []
    for layer in range(n_layers):
        desc = np.argsort(score[layer])[::-1]
        asc = np.argsort(score[layer])
        for percent in (1, 2, 3):
            n_top = max(1, int(round(n_neurons * percent / 100)))
            for panel, idx in (("top", desc[:n_top]), ("bottom", asc[:n_top])):
                rows.append(
                    {
                        "layer": layer,
                        "percent": percent,
                        "panel": panel,
                        "drop": float(base_h[layer, idx].mean() - ablated_h[layer, idx].mean()),
                    }
                )
    return pd.DataFrame(rows)


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True if grid_axis == "both" else False, axis=grid_axis, color=GRID, alpha=0.7, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_module(data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(len(MODELS), 3, figsize=(14.2, 9.0))
    for i, model in enumerate(MODELS):
        d = data[model["key"]]["module"]
        layers = d["layers"]
        for ax, comp, title in ((axes[i, 0], "attn", "Attention LPI"), (axes[i, 1], "mlp", "MLP LPI")):
            ax.plot(layers, d[f"{comp}_hallu_mean"], color=RED, marker="o", markersize=3.5, linewidth=1.9, label="Hallu")
            ax.plot(
                layers,
                d[f"{comp}_truth_mean"],
                color=BLUE,
                marker="s",
                markersize=3.2,
                linewidth=1.9,
                linestyle="--",
                label="Truth",
            )
            ax.axhline(0, color="#888888", linestyle=":", linewidth=1)
            ax.set_title(title if i == 0 else "")
            ax.set_xlabel("Layer")
            style_axis(ax)
        axes[i, 2].plot(layers, d["attn_bc"], color=ORANGE, marker="o", markersize=3.5, linewidth=2.0, label="Attn")
        axes[i, 2].plot(layers, d["mlp_bc"], color=BLUE, marker="s", markersize=3.5, linewidth=2.0, linestyle="--", label="MLP")
        axes[i, 2].axhline(0, color="#888888", linestyle=":", linewidth=1)
        axes[i, 2].set_title("Module BC-Score" if i == 0 else "")
        axes[i, 2].set_xlabel("Layer")
        style_axis(axes[i, 2])
        axes[i, 0].set_ylabel(f"{model['name']}\nLog-prob diff")
        axes[i, 2].set_ylabel("BC-Score")
        if i == 0:
            axes[i, 0].legend(frameon=True)
            axes[i, 2].legend(frameon=True)
    fig.tight_layout(w_pad=1.5, h_pad=1.5)
    fig.savefig(OUT_DIR / "model_module_lpi_bcscore_combined.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "model_module_lpi_bcscore_combined.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_scatter(data: dict[str, dict], key: str, x_label: str, out_stem: str) -> None:
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14.2, 4.2), sharey=False)
    for ax, model in zip(axes, MODELS):
        d = data[model["key"]][key]
        x = np.asarray(d["bc"]).reshape(-1)
        y = np.asarray(d["r"]).reshape(-1)
        valid = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[valid], y[valid], s=2 if key == "neuron_scatter" else 9, alpha=0.12 if key == "neuron_scatter" else 0.45, color="#4B5563", edgecolors="none", rasterized=True)
        ax.axhline(0, color="#999999", linestyle="--", linewidth=0.9)
        ax.axvline(0, color="#999999", linestyle="--", linewidth=0.9)
        if valid.sum() > 2:
            coef = np.polyfit(x[valid], y[valid], 1)
            xs = np.linspace(np.nanpercentile(x[valid], 0.2), np.nanpercentile(x[valid], 99.8), 100)
            ax.plot(xs, coef[0] * xs + coef[1], color=DARK, linewidth=1.6)
        ax.text(
            0.04,
            0.95,
            f"Pearson r = {d['pearson']:.3f}\nSpearman ρ = {d['spearman']:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD", alpha=0.9),
        )
        ax.set_title(model["name"], fontweight="bold")
        ax.set_xlabel(x_label)
        style_axis(ax)
    axes[0].set_ylabel("Point-biserial r")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_source(data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14.2, 4.2), sharey=True)
    max_height = max(data[m["key"]]["head"]["text_mean"] + data[m["key"]]["head"]["img_mean"] for m in MODELS)
    ymax = max_height * 1.38
    for ax, model in zip(axes, MODELS):
        h = data[model["key"]]["head"]
        text_mean = h["text_mean"]
        img_mean = h["img_mean"]
        ax.bar(0, text_mean, width=0.52, color=BLUE, edgecolor=DARK, linewidth=0.8)
        ax.bar(0, img_mean, bottom=text_mean, width=0.52, color=ORANGE, edgecolor=DARK, linewidth=0.8)
        ax.text(0, text_mean / 2, f"{h['text_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=12)
        ax.text(0, text_mean + img_mean / 2, f"{h['img_pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=12)
        ax.text(0, text_mean + img_mean + 0.012 * ymax, f"BC mean={h['top50_bc_mean']:.3f}", ha="center", va="bottom", fontsize=10.5)
        ax.annotate(f"Text {text_mean:.3f}", xy=(0.26, text_mean / 2), xytext=(0.46, text_mean / 2), arrowprops=dict(arrowstyle="-", color=DARK, lw=1), fontsize=10.5, ha="left", va="center", fontweight="bold")
        ax.annotate(f"Image {img_mean:.3f}", xy=(0.26, text_mean + img_mean / 2), xytext=(0.46, text_mean + img_mean / 2), arrowprops=dict(arrowstyle="-", color=DARK, lw=1), fontsize=10.5, ha="left", va="center", fontweight="bold")
        ax.set_title(model["name"], fontweight="bold")
        ax.set_xticks([0])
        ax.set_xticklabels(["Top-50 heads"])
        ax.set_xlim(-0.6, 1.25)
        ax.set_ylim(0, ymax)
        style_axis(ax, "y")
    axes[0].set_ylabel("Mean BC-Score")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT_DIR / "model_top50_head_source_contribution.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "model_top50_head_source_contribution.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_neuron_drop(data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(len(MODELS), 2, figsize=(14.2, 9.0), sharey="row")
    for i, model in enumerate(MODELS):
        df = data[model["key"]]["neuron_drop"]
        for j, (panel, prefix, title) in enumerate((("top", "Top", "Top BC-score neurons"), ("bottom", "Bottom", "Bottom BC-score neurons"))):
            ax = axes[i, j]
            for percent, color in ((1, ORANGE), (2, BLUE), (3, GREEN)):
                sub = df[(df["panel"] == panel) & (df["percent"] == percent)].sort_values("layer")
                ax.plot(sub["layer"], sub["drop"], color=color, marker="o", markersize=4.2, linewidth=2.0, label=f"{prefix} {percent}%")
            ax.axhline(0, color="#888888", linestyle="--", linewidth=0.9)
            ax.set_title(title if i == 0 else "")
            ax.set_xlabel("Layer")
            style_axis(ax)
            if i == 0:
                ax.legend(frameon=True)
        axes[i, 0].set_ylabel(f"{model['name']}\nBaseline - Ablated score")
    fig.tight_layout(w_pad=1.5, h_pad=1.3)
    fig.savefig(OUT_DIR / "model_neuron_layerwise_top_bottom_drop.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "model_neuron_layerwise_top_bottom_drop.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    data: dict[str, dict] = {}
    summary_rows = []
    neuron_rows = []

    for model in MODELS:
        print(f"Loading {model['name']}", flush=True)
        module = load_module(model["module"])
        head = load_head(model["head"])
        neuron_scatter = load_neuron_scatter(model["neuron"])
        neuron_drop = load_neuron_layer_drop(model["neuron"], model["ablate"])
        data[model["key"]] = {"module": module, "head": head, "neuron_scatter": neuron_scatter, "neuron_drop": neuron_drop}
        summary_rows.append(
            {
                "model": model["name"],
                "head_pearson_bc_vs_r": head["pearson"],
                "head_spearman_bc_vs_r": head["spearman"],
                "top50_bc_mean": head["top50_bc_mean"],
                "top50_text_source_mean": head["text_mean"],
                "top50_image_source_mean": head["img_mean"],
                "top50_text_pct": head["text_pct"],
                "top50_image_pct": head["img_pct"],
                "n_hallu_head_tokens": head["n_hallu"],
                "n_truth_head_tokens": head["n_truth"],
            }
        )
        neuron_rows.append(
            {
                "model": model["name"],
                "n_neurons": neuron_scatter["n_neurons"],
                "pearson": neuron_scatter["pearson"],
                "spearman": neuron_scatter["spearman"],
            }
        )
        gc.collect()

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "model_generalization_summary_values.csv", index=False)
    pd.DataFrame(neuron_rows).to_csv(OUT_DIR / "model_neuron_bcscore_pointbiserial_scatter_values.csv", index=False)

    plot_module(data)
    plot_scatter(data, "head", "Head BC-Score", "model_head_bcscore_pointbiserial_scatter")
    plot_scatter(data, "neuron_scatter", "Neuron BC-Score", "model_neuron_bcscore_pointbiserial_scatter")
    plot_source(data)
    plot_neuron_drop(data)
    print(f"Saved figures under {OUT_DIR}")


if __name__ == "__main__":
    main()
