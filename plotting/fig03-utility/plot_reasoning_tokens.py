"""Draw paired reasoning-token distributions with full-range whiskers and arithmetic means."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import CONTRAST_FILLS as FILLS, EDGES

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["GPT 5.6 Luna", "GPT 6.1 Terra", "DeepSeek V4.1 Flash", "Qwen3.8-Flash", "GLM 5.3 Flash"]
DATASETS = ["QuALITY", "SynContextQA", "LoCoMo", "LongBench v2"]
CONDITIONS = [("Natural language", "natural_language"), ("Inner speech", "inner_speech")]
INK, TITLE, MUTED, GRID = "#203734", "#1F2D2D", "#4D6361", "#D8E3DE"
W, H = 600, 219.2  # Layout in points, including the space reserved for the two mean labels.
ROW = 27.3


def load_stats(folder):
    stats = pd.read_csv(folder / "reasoning-boxplot-statistics.csv").set_index(
        ["model", "dataset", "condition"], verify_integrity=True
    )
    pairs = pd.read_csv(folder / "reasoning-per-question.csv")
    pairs = pairs[pairs["in_five_model_figure"].astype(str).str.lower().eq("true")]
    groups = pairs.groupby(["model", "dataset"])
    for model in MODELS:
        for ds in DATASETS:
            group = groups.get_group((model, ds))
            for condition, field in CONDITIONS:
                key = (model, ds, condition)
                r = stats.loc[key]
                v = group[field].to_numpy()
                recorded = [r.lower_whisker, r.q1, r["median"], r.q3, r.upper_whisker, r["mean"]]
                expected = [*np.percentile(v, [0, 25, 50, 75, 100]), v.mean()]
                if len(v) != r.paired_questions or not np.allclose(recorded, expected, rtol=1e-12):
                    raise ValueError(f"Box statistics do not match the paired observations for {key}")
    return stats


def draw_box(ax, r, row, condition, upper):
    side = 2 * condition - 1
    y = row + side * 2.65
    edge = EDGES[condition]
    box = dict(q1=r.q1, med=r["median"], q3=r.q3, whislo=r.lower_whisker,
               whishi=r.upper_whisker, mean=r["mean"])
    ax.bxp(
        [box], positions=[y], orientation="horizontal", widths=3.54, capwidths=2.7,
        patch_artist=True, manage_ticks=False, showfliers=False, showmeans=True,
        boxprops=dict(facecolor=FILLS[condition], edgecolor=edge, linewidth=.44),
        medianprops=dict(color=edge, linewidth=.68),
        whiskerprops=dict(color=edge, linewidth=.49), capprops=dict(color=edge, linewidth=.54),
        meanprops=dict(marker="D", markersize=2.95, markerfacecolor=TITLE,
                       markeredgecolor="white", markeredgewidth=.52, zorder=5, clip_on=False),
    )
    label = str(Decimal(str(round(r["mean"], 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    # Keep text at the edges inside its column without moving the data marker.
    pad = .017 * len(label)
    x = np.clip(np.log1p(r["mean"]) / np.log1p(upper), pad, 1 - pad)
    ax.text(x, row + side * 9.57, label, transform=ax.get_yaxis_transform(),
            ha="center", va="center", color=edge, fontsize=7.25)


def draw(stats, highlight):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.weight": "bold", "pdf.fonttype": 42, "svg.fonttype": "none", "text.color": INK})
    upper = 5000
    while upper < stats.upper_whisker.max():
        upper *= 2
    ticks = [0] + [10**k for k in range(1, int(np.log10(upper)) + 1)]
    if upper == 5000:
        ticks.append(upper)
    tick_labels = [str(v) if v < 1000 else f"{v // 1000}k" for v in ticks]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(W / 72, H / 72))
    top = 54.25 if highlight else 40
    fig.subplots_adjust(left=100 / W, right=590.7 / W, top=1 - top / H,
                        bottom=1 - (top + ROW * len(MODELS)) / H, wspace=16 / 110.675)
    fig.text(.011, .929, "c", fontsize=11.82, color=TITLE)
    fig.text(.036, .929, "Reasoning tokens per answer", fontsize=11.58, color=TITLE)
    fig.add_artist(Line2D([.012, .988], [.899, .899], transform=fig.transFigure, color="#D8DDDA", lw=.49))
    if highlight:
        means = stats["mean"].unstack("condition").loc[pd.MultiIndex.from_product([MODELS, DATASETS])]
        n = (means["Inner speech"] > means["Natural language"]).sum()
        fig.text(.016, .858, f"Mean token use was higher with inner speech in {n} of {len(means)} model–dataset pairs.",
                 va="center", fontsize=8.25, family="DejaVu Sans")
    keys = [Patch(facecolor=FILLS[i], edgecolor=EDGES[i], linewidth=.45, label=label)
            for i, label in enumerate(("Natural language (NL)", "Inner speech (IS)"))]
    keys.append(Line2D([], [], ls="none", marker="D", ms=4, mfc=TITLE, mec="white", mew=.5, label="Mean"))
    whisker = Line2D([], [], color=INK, marker="|", ms=4, mew=.65, lw=.65, label="Whiskers (min–max)")
    fig.legend(handles=[*keys, whisker], handler_map={whisker: HandlerLine2D(numpoints=2, marker_pad=0)},
               loc="center right", bbox_to_anchor=(.983, .947), ncol=4, frameon=False, borderaxespad=0,
               handlelength=1.52, handletextpad=.55, columnspacing=1.6, prop={"family": "DejaVu Sans",
               "weight": "bold", "size": 7.25})
    for i, model in enumerate(MODELS):
        if i % 2:
            fig.add_artist(Rectangle((.012, 1 - (top + (i + 1) * ROW) / H), .975, ROW / H,
                                     transform=fig.transFigure, color="#F2F6F3", lw=0, zorder=-1))
        fig.text(.017, 1 - (top + (i + .5) * ROW) / H, model, va="center", family="DejaVu Sans", fontsize=6.84)
    for ax, ds in zip(axes, DATASETS):
        ax.set_facecolor("none")
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ax.set(xlim=(0, upper), ylim=(len(MODELS) * ROW, 0), yticks=[])
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set(visible=True, color="#C2D4CE", linewidth=.46)
        ax.set_xticks(ticks, tick_labels, family="DejaVu Sans")
        ax.tick_params(axis="x", colors=MUTED, labelsize=6.3, length=1.9, width=.49, pad=1)
        ax.set_xlabel("Reasoning tokens\n(log1p scale)", fontsize=6.9, family="DejaVu Sans",
                      color=INK, weight="bold", labelpad=2.2)
        for i, model in enumerate(MODELS):
            row = (i + .5) * ROW
            ax.vlines(ticks, row - 4.63, row + 4.63, color=GRID, lw=.46, zorder=0)
            for j, (condition, _) in enumerate(CONDITIONS):
                draw_box(ax, stats.loc[model, ds, condition], row, j, upper)
    headers = [(.017, .146, "Model")] + [(ax.get_position().x0, ax.get_position().x1, ds)
                                         for ax, ds in zip(axes, DATASETS)]
    for x0, x1, label in headers:
        fig.text(x0, 1 - (top - 8.55) / H, label, family="DejaVu Sans", fontsize=8.2, color=TITLE, va="center")
        fig.add_artist(Line2D([x0, x1], [1 - (top - 3.2) / H] * 2, transform=fig.transFigure, color=GRID, lw=.55))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/fig03-utility")
    parser.add_argument("--output", type=Path, default=ROOT / "build/plots/fig03-reasoning")
    parser.add_argument("--highlight-changes", action="store_true", help="Include the number of higher means.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig = draw(load_stats(args.data), args.highlight_changes)
    stem = "3c-reasoning" if args.highlight_changes else "reasoning-tokens"
    for fmt in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"{stem}.{fmt}", dpi=600)
    if not args.highlight_changes:
        fig.savefig(args.output / "reasoning-tokens.jpg", dpi=240, pil_kwargs={"quality": 97, "subsampling": 0})
    fig.savefig(args.output / ("3c-preview.png" if args.highlight_changes else "preview.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
