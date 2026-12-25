"""Plot empirical similarity distributions of retained source propositions."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import model_color

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "plotting/support"))
sys.path.insert(0, str(ROOT / "src/experiments/fig04_mechanism"))
from recompute_proposition_composition import DATASETS as ALL_DATASETS, MODELS, load_inputs

DATASETS = {"quality": "QuALITY", "locomo": "LoCoMo"}
COLORS = {key: "#435B64" if key == "NL" else model_color(name)[0] for key, name in MODELS.items()}
INK, MUTED, RULE = "#19343F", "#516971", "#D2DFE1"
EDGES = np.linspace(-1, 1, 2001)
GRID = (EDGES[1:] + EDGES[:-1]) / 2
STEP = EDGES[1] - EDGES[0]


def score_density(scores, bandwidth):
    if not np.isfinite(bandwidth) or bandwidth <= 0 or len(scores) == 0:
        raise ValueError("A density requires nonempty scores and a positive source bandwidth.")
    radius = int(np.ceil(5 * bandwidth / STEP))
    offsets = np.arange(-radius, radius + 1) * STEP
    kernel = np.exp(-.5 * (offsets / bandwidth) ** 2)
    kernel /= kernel.sum()
    hist, _ = np.histogram(scores, bins=EDGES)
    density = np.convolve(np.pad(hist, radius, mode="symmetric"), kernel, mode="valid") / (len(scores) * STEP)
    if not np.isclose(density.sum() * STEP, 1):
        raise ValueError("Density area must be one")
    return density


def render_run(data, output):
    """A new experiment stores the matched scores directly in each model record."""
    from src.experiments.fig04_mechanism.mechanism import MINILM

    groups = defaultdict(list)
    with gzip.open(data / "similarity.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["dataset"], row["model"]].extend(row["scores"])
    table = pd.read_csv(data / "quartiles.csv").set_index(["dataset", "model"], verify_integrity=True)
    result, windows = {}, {}
    for display in ALL_DATASETS.values():
        bandwidth = table.loc[(display, MODELS["NL"]), "kde_bandwidth"]
        for model, name in MODELS.items():
            scores = np.asarray(groups[display, name], dtype=float)
            summary = table.loc[display, name]
            if (not len(scores) or len(scores) != summary.propositions or not np.isfinite(scores).all()
                    or np.max(np.abs(scores)) > 1.000001):
                raise ValueError(f"Missing or invalid cosine scores for {display}/{name}")
            q1, q3 = np.quantile(scores, [.25, .75])
            if not np.allclose([q1, q3, bandwidth], [summary.p25, summary.p75, summary.kde_bandwidth]):
                raise ValueError(f"Quartiles or bandwidth disagree for {display}/{name}")
            windows[display, model] = np.quantile(scores, [.025, .975], method="inverted_cdf")
            density = score_density(scores.clip(-1, 1), bandwidth)
            result[display, model] = density, len(scores), q1, q3, bandwidth
    render(result, MINILM, output, datasets=ALL_DATASETS, row_windows=windows)


def distributions(masks, inputs, datasets=DATASETS, row_windows=None):
    table = pd.read_csv(inputs / "source-scores.csv.gz")
    groups = table.groupby(["dataset", "source_id"])
    result = {}
    legacy_shares = {}
    saved = pd.read_csv(inputs / "model-summary.csv").set_index(["dataset", "representation"])
    thresholds = pd.read_csv(inputs / "thresholds.csv").set_index("dataset")
    expected_sources = {(datasets[ds], sid) for (ds, sid), rows in masks.items() if len(rows["NL"][0])}
    if set(groups.groups) != expected_sources:
        raise ValueError("Score and retention cohorts disagree")
    for dataset, display in datasets.items():
        chunks = {model: [] for model in MODELS}
        for key, retained in masks.items():
            if key[0] != dataset or not len(retained["NL"][0]):
                continue
            row = groups.get_group((display, key[1])).sort_values("proposition_position_1based")
            scores = row.highest_question_cosine.to_numpy()
            if (not np.array_equal(row.proposition_position_1based, 1 + np.arange(len(retained["NL"][0])))
                    or not np.isfinite(scores).all() or np.max(np.abs(scores)) > 1):
                raise ValueError(f"Invalid source scores for {key}")
            for model in MODELS:
                chunks[model].append(scores[retained[model][0]])
        all_source = np.concatenate(chunks["NL"])
        # Scott bandwidth from the source is shared by all distributions in this column.
        bandwidth = np.std(all_source, ddof=1) * len(all_source) ** (-.2)
        for model, name in MODELS.items():
            scores = np.concatenate(chunks[model])
            if len(scores) != saved.loc[(display, name), "propositions"]:
                raise ValueError(f"Counts differ from previous analysis for {display}/{name}")
            q1, q3 = np.quantile(scores, [.25, .75], method="linear")
            if row_windows is not None:
                row_windows[display, model] = np.quantile(scores, [.025, .975], method="inverted_cdf")
            if model == "NL" and not np.allclose([q1, q3], thresholds.loc[display, ["q1", "q3"]].to_numpy(float)):
                raise ValueError(f"Source quartiles changed for {display}")
            source_q1, source_q3 = thresholds.loc[display, ["q1","q3"]].to_numpy(float)
            per_text = [(100*np.mean(values < source_q1), 100*np.mean(values > source_q3))
                        for values in chunks[model] if len(values)]
            tails = np.median(per_text, axis=0)
            previous = saved.loc[(display, name), ["low_median_text_pct","high_median_text_pct"]]
            if not np.allclose(tails, previous.to_numpy(float)):
                raise ValueError(f"Median per-text shares differ from original figure: {display}/{name}")
            legacy_shares[display, model] = tails
            density = score_density(scores, bandwidth)
            result[display, model] = (density, len(scores), float(q1), float(q3), bandwidth)
    return result, legacy_shares


def label_quartile_pair(ax, positions, heights, curve, reference, color, max_density):
    """Keep both large labels inside their own panel and above both curves."""
    labels = [f"Q1 {positions[0]:.3f}", f"Q3 {positions[1]:.3f}"]
    font = FontProperties(size=13.2, weight="bold")
    renderer = ax.figure.canvas.get_renderer()
    px_to_x = np.ptp(ax.get_xlim()) / ax.bbox.width
    half = np.array([renderer.get_text_width_height_descent(s, font, False)[0]
                     for s in labels]) * px_to_x / 2
    gap = renderer.points_to_pixels(6) * px_to_x
    left, right = ax.get_xlim()
    # Separate adjacent labels symmetrically, then slide the pair inside the panel.
    centers = positions.copy()
    spread = max(0, half.sum() + gap - np.diff(centers)[0])
    centers += np.array([-.5, .5]) * spread
    centers += max(0, left + gap/2 - (centers[0] - half[0]))
    centers -= max(0, centers[1] + half[1] - right + gap/2)
    height = max(curve.max(), reference.max()) + .10*max_density
    for q, peak, x, w, label in zip(positions, heights, centers, half, labels):
        ax.plot([q, np.clip(q, x-w*.86, x+w*.86)], [peak, height],
                color=color, lw=.85, ls=(0, (1.3, 1.5)), zorder=3)
        ax.annotate(label, (x, height), xytext=(0, 1.6), textcoords="offset points",
                    ha="center", va="bottom", fontproperties=font)


def render(result, encoder, output, legacy_shares=None, datasets=DATASETS, score_ranges=None, row_windows=None,
           labeled_axes=False):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.labelcolor": INK, "text.color": INK, "savefig.facecolor": "white"})
    inline_quartiles = legacy_shares is None
    wide = len(datasets) > 2
    focus = row_windows is not None
    if labeled_axes:
        figsize = (18.75, 10.2)
    elif wide:
        figsize = (18.75, 12.25 if focus else 10.6)
    else:
        figsize = (13.6, 8.0 if inline_quartiles else 7.3)
    fig, axes = plt.subplots(len(MODELS), len(datasets), figsize=figsize,
                             sharex="col" if wide else True, sharey="col" if wide else True)
    if labeled_axes:
        fig.subplots_adjust(left=.185, right=.985, top=.821, bottom=.065, hspace=.47, wspace=.18)
    elif focus:
        fig.subplots_adjust(left=.157, right=.985, top=.82, bottom=.034, hspace=.52, wspace=.11)
    elif wide:
        fig.subplots_adjust(left=.157, right=.985, top=.806, bottom=.105, hspace=.17, wspace=.11)
    elif inline_quartiles:
        fig.subplots_adjust(left=.181, right=.978, top=.785, bottom=.108, hspace=.20, wspace=.12)
    else:
        fig.subplots_adjust(left=.166, right=.88, top=.755, bottom=.14, hspace=.13, wspace=.46)
    title = "Reference–question similarity in inner speech" if focus else "Similarity of retained propositions to questions"
    fig.text(.018, .95 if labeled_axes else .935, f"d   {title}", weight="bold", size=25.5 if wide else 20)
    if inline_quartiles:
        fig.text(.982, .969, "Similarity encoder", ha="right", color=MUTED, size=12 if wide else 9.2)
    fig.text(.982, .943, encoder, ha="right", color=MUTED, weight="semibold", size=14 if wide else 11)
    if focus:
        description = ("We compare all references with those retained in inner speech, scoring each by its highest "
                       "cosine similarity to a question about the same text." if labeled_axes else
                       "Each reference is scored by its highest cosine similarity to a question about the same text. "
                       "We compare scores for all source references and the subset retained in inner speech.")
        fig.text(.018, .907 if labeled_axes else .903, description, size=13.4, color=INK)
    header_rule_y = .889 if focus else .912
    fig.add_artist(Line2D([.018, .982], [header_rule_y, header_rule_y], transform=fig.transFigure, color=RULE, lw=.9))
    unit = "references" if focus else "propositions"
    handles = [Line2D([], [], color=COLORS["NL"], lw=1.4, ls=(0,(3,2)), label=f"Natural language (all source {unit})"),
               Patch(facecolor="#C8DDDF", edgecolor="#527A81", label=f"{unit.capitalize()} retained in inner speech"),
               Line2D([], [], color=INK, marker="o", ms=4, ls="none",
                      label=("Source 25th and 75th percentiles" if legacy_shares is not None
                             else "Q1 (25th) and Q3 (75th) for each row"))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.013, .865), ncol=3, frameon=False,
               fontsize=14 if wide else 10.8, handlelength=1.8, columnspacing=2.2, handletextpad=.55)
    common_max = max(values[0].max() for values in result.values()) * 1.1
    for col, dataset in enumerate(datasets.values()):
        if focus:
            intervals = np.array([row_windows[dataset, model] for model in MODELS])
            padding = result[dataset, "NL"][4] / 2
            xmin = max(-1, np.floor((intervals[:, 0].min() - padding) * 40) / 40)
            xmax = min(1, np.ceil((intervals[:, 1].max() + padding) * 40) / 40)
        elif wide:
            lo, hi = score_ranges.loc[dataset, ["min", "max"]]
            bandwidth = result[dataset, "NL"][4]
            xmin = max(-1, np.floor((lo - bandwidth) * 20) / 20)
            xmax = min(1, np.ceil((hi + bandwidth) * 20) / 20)
        else:
            xmin, xmax = -.10, 1
        visible = (GRID >= xmin) & (GRID <= xmax)
        max_density = (1.1 * max(result[dataset,model][0].max() for model in MODELS)
                       if wide else common_max)
        if labeled_axes:
            # Give each column one readable positive reference tick within its density range.
            magnitude = 10 ** np.floor(np.log10(max_density))
            density_tick = max(v * magnitude for v in (.5, 1, 2, 5) if v * magnitude <= max_density)
        ref = result[dataset, "NL"][0]
        top = axes[0,col].get_position()
        title_y = top.y1 + .012 if wide else (.808 if inline_quartiles else .792)
        fig.text(top.x0, title_y, dataset, weight="bold", size=19.5 if wide else 15)
        source_q1, source_q3 = result[dataset, "NL"][2:4]
        if legacy_shares is not None:
            column_headers = (f"< {source_q1:.3f}", f"> {source_q3:.3f}")
            for j, text in enumerate(("Below Q1","Above Q3")):
                fig.text(top.x1+.029+j*.058, .817, text, ha="center", size=8.3, color=MUTED)
            for j, text in enumerate(column_headers):
                fig.text(top.x1 + .029 + j*.058, .788, text, ha="center", size=10.2, weight="bold")
        for i, (model, name) in enumerate(MODELS.items()):
            ax = axes[i,col]
            curve, _, q1, q3, _ = result[dataset, model]
            color = COLORS[model]
            ax.set(xlim=(xmin,xmax), ylim=(0, max_density * (1.44 if inline_quartiles else 1)))
            ax.spines[["left","right","top"]].set_visible(False)
            ax.spines["bottom"].set(color=RULE, linewidth=.7)
            if labeled_axes:
                ax.spines["left"].set(visible=True, color=RULE, linewidth=.7, bounds=(0, density_tick))
                ax.set_yticks([0, density_tick])
                ax.tick_params(axis="y", labelleft=(i == 0), length=2.3, width=.6, pad=2.4,
                               colors=MUTED, labelsize=11)
            else:
                ax.set_yticks([])
            ticked = focus or i == len(MODELS)-1
            ax.tick_params(axis="x", bottom=ticked, labelbottom=ticked, length=3,
                           colors=MUTED, labelsize=12 if wide else 10, pad=2.5)
            if model != "NL":
                ax.fill_between(GRID[visible], 0, curve[visible], color=color, alpha=.34, linewidth=0)
                ax.plot(GRID[visible], curve[visible], color=color, lw=1.85 if wide else 1.55)
            ax.plot(GRID[visible], ref[visible], color=COLORS["NL"], lw=1.4 if wide else 1.15, ls=(0,(3.1,2.2)))
            positions = np.asarray([source_q1, source_q3] if legacy_shares is not None else [q1,q3])
            heights = np.interp(positions, GRID, curve)
            ax.vlines(positions, 0, heights, colors=color, linewidth=.9)
            ax.scatter(positions, heights, color=color, s=24 if wide else 15, edgecolors="white", linewidths=.45, zorder=4)
            bounds = ax.get_position()
            y = (bounds.y0 + bounds.y1)/2
            if col == 0:
                fig.text(.032 if labeled_axes else .019, y, name, va="center", color=color, size=14.6 if wide else 11.5, weight="bold")
            if wide and inline_quartiles:
                label_quartile_pair(ax, positions, heights, curve, ref, color, max_density)
            elif inline_quartiles:
                for q, peak, label, align in zip(positions, heights, ("Q1", "Q3"), ("right", "left")):
                    # Keep the label above both curves in its own part of the panel.
                    span = (.18 if align == "right" else -.18)
                    left, right = sorted((q, q-span))
                    under_label = (GRID >= left) & (GRID <= right)
                    label_y = max(curve[under_label].max(), ref[under_label].max(), peak) + .055 * max_density
                    ax.vlines(q, peak, label_y, color=color, lw=.65, ls=(0,(1.5,1.6)))
                    ax.annotate(f"{label} {q:.3f}", (q, label_y), xytext=(0,1.4),
                                textcoords="offset points", ha=align, va="bottom",
                                fontsize=9.9, weight="semibold", color=INK)
            else:
                for j, pct in enumerate(legacy_shares[dataset, model]):
                    fig.text(bounds.x1+.029+j*.058, y, f"{pct:.2f}%", ha="center", va="center",
                             size=10.5, color=INK)
        if focus:
            # Keep linear spacing, with more labels where the SynContextQA curves peak.
            ticks = {"QuALITY": [.2, .3, .4, .5, .7], "SynContextQA": [.6, .7, .75, .8, .85],
                     "LoCoMo": [.2, .4, .6, .8], "LongBench v2": [0, .1, .2, .3, .5]}[dataset]
            ticks = [v for v in ticks if xmin <= v <= xmax]
            axes[-1,col].set_xticks(ticks, labels=[f"{v:g}".replace("-", "−") for v in ticks])
        elif wide:
            # A sparse scale for each dataset, identical across its model rows.
            ticks = {"QuALITY": [0, .3, .6, .9], "SynContextQA": [.6, .7, .8, .9],
                     "LoCoMo": [0, .3, .6, .9], "LongBench v2": [-.3, 0, .3, .6, .9]}[dataset]
            axes[-1,col].set_xticks(ticks, labels=[f"{v:g}".replace("-", "−") for v in ticks])
        else:
            axes[-1,col].set_xticks(np.arange(0,1.01,.2), labels=["0","0.2","0.4","0.6","0.8","1.0"])
        if not focus:
            axes[-1,col].set_xlabel("Highest cosine similarity to a question" if wide else
                                    "Highest cosine similarity to a question about the same text", fontsize=11.8 if wide else 9.7,
                                    weight="semibold", labelpad=8)
    if labeled_axes:
        fig.text(.010, .443, "Probability density", rotation=90, ha="center", va="center",
                 weight="semibold", size=14.5, color=INK)
        fig.text(.585, .010, "Highest cosine similarity to a question", ha="center", va="bottom",
                 weight="semibold", size=14.5, color=INK)
    if not focus:
        note = ("Each proposition contributes one score. All curves have unit area and use the same vertical scale."
                if legacy_shares is None else
                "Curves pool proposition scores. Percentages show the median share per text below the source Q1 or above the source Q3 for that dataset.")
        if wide:
            note = "Each proposition is compared with questions about its own text. Models share the same axes within each dataset."
        fig.text(.018, .032, note, size=12.2 if wide else 10.1, color=MUTED)
    from audit_panel_alignment import require_matplotlib_panel_alignment
    qa = output/"qa"
    qa.mkdir(exist_ok=True, parents=True)
    require_matplotlib_panel_alignment(fig, axes=list(axes.flat), json_out=qa/"alignment.json", strict=True)
    stem = output/"d-similarity-distributions"
    fig.savefig(stem.with_suffix(".png"), dpi=360)
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(qa/"preview.png", dpi=2160 / fig.get_figwidth())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-minilm", action="store_true", help="Use all four MiniLM datasets (default).")
    parser.add_argument("--focus", action="store_true", help="Zoom the four-dataset plot to the central score ranges and repeat numeric ticks in every row.")
    parser.add_argument("--labeled-axes", action="store_true", help="Add density scales and shared axis titles to the compact four-dataset view.")
    args = parser.parse_args()
    if args.labeled_axes and not args.focus:
        parser.error("--labeled-axes requires --all-minilm --focus")
    masks, _ = load_inputs()
    # The analysis independently reconstructs these four frozen tables in build/.
    # Rendering also works standalone and never modifies the published inputs.
    inputs = ROOT / "results/fig04-mechanism/minilm"
    row_windows = {} if args.focus else None
    result, _ = distributions(masks, inputs, ALL_DATASETS, row_windows=row_windows)
    encoder, = pd.read_csv(inputs/"thresholds.csv").encoder.unique()
    out = ROOT/"build/plots"/("fig04d-reference-question-similarity" if args.focus else "fig04d-minilm-four-datasets-large")
    if args.labeled_axes:
        out = ROOT/"build/plots/fig04d-reference-similarity-axes"
    score_ranges = None
    if not args.focus:
        score_ranges = (pd.read_csv(inputs/"source-scores.csv.gz", usecols=["dataset", "highest_question_cosine"])
                        .groupby("dataset").highest_question_cosine.agg(["min", "max"]))
    render(result, encoder, out, datasets=ALL_DATASETS, score_ranges=score_ranges, row_windows=row_windows,
           labeled_axes=args.labeled_axes)
    with (out/"quartiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset","model","propositions","p25","p75","kde_bandwidth"])
        for (dataset, model), (_, n, q1, q3, bandwidth) in result.items():
            writer.writerow([dataset, MODELS[model], n, q1, q3, bandwidth])
