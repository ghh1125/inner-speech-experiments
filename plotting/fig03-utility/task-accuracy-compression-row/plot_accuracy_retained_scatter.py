"""Plot paired QA accuracy and byte retention for a Figure 3a cohort."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from manuscript_palette import model_color

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS = ("QuALITY", "SynContextQA", "LoCoMo", "LongBench v2")
MODELS = ("GPT 5.6 Luna", "DeepSeek V4.1 Flash", "Qwen3.8-Flash", "GLM 5.3 Flash",
          "MiniMax M3", "Doubao Seed 2.1 Pro", "GPT 6.1 Terra")


COLORS = dict(zip(TASKS, ("#BB6541", "#407A92", "#358777", "#876599")))
MARKERS = dict(zip(MODELS, ("o", "s", "D", "^", "v", "P", "X")))
INK, MUTED = "#203734", "#4D6361"

MODEL_COLORS, MODEL_EDGES = zip(*(model_color(m) for m in MODELS))
# Mean byte lengths displayed in the source panel, in decimal kB.
MEAN_INPUT_KB = dict(zip(TASKS, ("24.4", "0.065", "79.2", "330.4")))


def plot_datasets(rows, output, lengths):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(16, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.084, right=.988, top=.536, bottom=.165, wspace=.23)
    fig.text(.02, .932, "a   QA accuracy and compression relative to natural language",
             fontsize=20.8, weight="bold")
    fig.add_artist(plt.Line2D([.02, .985], [.905, .905], transform=fig.transFigure,
                              color="#CFDADC", linewidth=.8))
    handles = [plt.Line2D([], [], marker="s" if i == 0 else "o", markersize=7.6, markerfacecolor=color,
                          markeredgecolor=MODEL_EDGES[i], markeredgewidth=.86, linestyle="none")
               for i, color in enumerate(MODEL_COLORS)]
    handles.append(plt.Line2D([], [], marker="o", markersize=7.6, markerfacecolor="white",
                              markeredgecolor=INK, markeredgewidth=1.4, linestyle="none"))
    fig.legend(handles, [*MODELS, "Conventional natural language (baseline)"], loc="center left",
               bbox_to_anchor=(.088, .795, .84, 0), mode="expand", ncol=4, frameon=False,
               borderaxespad=0, prop={"size": 12.7, "weight": "bold"}, labelspacing=.43,
               handlelength=1.4, handletextpad=.45)
    xmax = max(107, max(float(r["retained_bytes_pct"]) for r in rows) * 1.06)
    ymax = max(132, max(r["relative_accuracy_pct"] for r in rows) * 1.05)
    for ax, dataset in zip(axes, TASKS):
        dataset_rows = {r["model"]: r for r in rows if r["dataset"] == dataset}
        counts = [int(r["paired_questions"]) for r in dataset_rows.values()]
        ax.text(0, 1.35, dataset, transform=ax.transAxes, fontsize=17, weight="bold")
        ax.plot([0, 1], [1.3, 1.3], transform=ax.transAxes, clip_on=False, color="#D9E4E0", lw=.8)
        count_label = f"{max(counts):,}" if min(counts) == max(counts) else f"Up to {max(counts):,}"
        ax.text(0, 1.18, f"{count_label} questions/model", transform=ax.transAxes,
                fontsize=11.4, weight="bold", color=MUTED)
        ax.text(0, 1.061, f"Mean input length {lengths[dataset]} kB", transform=ax.transAxes,
                fontsize=11.4, weight="bold", color=MUTED)
        ax.set(xlim=(0, xmax), ylim=(0, ymax))
        if xmax == 107:
            ax.set_xticks((0, 25, 50, 75, 100))
        if ymax == 132:
            ax.set_yticks((0, 25, 50, 75, 100, 125))
        ax.tick_params(length=3, labelsize=12, colors=MUTED, labelleft=True, labelbottom=True)
        for tick in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            tick.set_fontweight("bold")
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#91AAA3")
        for level in (25, 50, 75, 125):
            ax.axhline(level, color="#D9E4E0", linewidth=.75, zorder=0)
        ax.axhline(100, color="#53776F", linewidth=1.35, linestyle=(0, (4, 2.6)), zorder=1)
        ax.axvline(100, color="#85A69D", linewidth=1.0, linestyle=(0, (2.2, 2.2)), zorder=1)
        for i, model in enumerate(MODELS):
            row = dataset_rows[model]
            ax.plot(float(row["retained_bytes_pct"]), row["relative_accuracy_pct"],
                    "s" if i == 0 else "o", ms=7.1, mfc=MODEL_COLORS[i],
                    mec=MODEL_EDGES[i], mew=.86, zorder=3)
        ax.plot(100, 100, "o", ms=7.6, mfc="white", mec=INK, mew=1.4, zorder=3)
    fig.text(.04, .365, "Relative QA accuracy\n(% of baseline accuracy)", rotation=90,
             ha="center", va="center", fontsize=12.1, weight="bold")
    fig.text(.54, .04, "Relative input length (% of baseline bytes)", ha="center", fontsize=15, weight="bold")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output / f"accuracy-vs-input-size-by-dataset.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def plot(source, output, by_dataset=False, *, lengths=MEAN_INPUT_KB):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(MODELS) * len(TASKS) or {
        (r["model"], r["dataset"]) for r in rows
    } != {(model, task) for model in MODELS for task in TASKS}:
        raise ValueError("Expected one row for each of the 28 model–dataset combinations")
    for r in rows:
        natural = float(r["natural_accuracy_pct"])
        if natural <= 0:
            raise ValueError(f"Relative accuracy is undefined for {r['model']} on {r['dataset']}")
        r["relative_accuracy_pct"] = 100 * float(r["inner_accuracy_pct"]) / natural

    output.mkdir(parents=True, exist_ok=True)
    with (output / "point-values.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK})
    if by_dataset:
        plot_datasets(rows, output, lengths)
        return
    fig = plt.figure(figsize=(11.1, 4.85), facecolor="white")
    fig.text(.025, .925, "a   QA accuracy versus inner-speech length", fontsize=19, weight="bold")
    fig.add_artist(plt.Line2D([.025, .976], [.892, .892], transform=fig.transFigure,
                              color="#CFDADC", linewidth=.8))
    ax = fig.add_axes([.092, .16, .60, .65])
    ax.set(xlim=(0, 105), ylim=(74, 126), xticks=(0, 20, 40, 60, 80, 100),
           yticks=(80, 90, 100, 110, 120))
    ax.set_xlabel("Input bytes retained (% of original)", fontsize=11.5, weight="semibold", labelpad=7)
    ax.set_ylabel("QA accuracy relative to original (%)", fontsize=11.5,
                  weight="semibold", labelpad=8)
    ax.tick_params(length=3, colors=MUTED, labelsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#A3B5BB")
    for y in (80, 90, 110, 120):
        ax.axhline(y, color="#E3EBED", linewidth=.65, zorder=0)
    ax.axhline(100, color="#667E87", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    ax.scatter(100, 100, s=60, marker="o", facecolors="white", edgecolors=INK, linewidths=1.6)
    ax.annotate("Original text", (100, 100), xytext=(1, 9), textcoords="offset points",
                ha="right", fontsize=10, weight="semibold")
    for r in rows:
        ax.scatter(float(r["retained_bytes_pct"]), r["relative_accuracy_pct"], s=54,
                   marker=MARKERS[r["model"]], facecolors=COLORS[r["dataset"]],
                   edgecolors="white", linewidths=.7, zorder=3)

    key = fig.add_axes([.733, .11, .247, .745], frameon=False)
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.axis("off")
    key.text(.005, .955, "Dataset", fontsize=10.5, weight="bold")
    key.text(.985, .955, "Paired questions", ha="right", fontsize=9.5, weight="bold")
    for i, task in enumerate(TASKS):
        y = .865 - i * .07
        key.scatter(.028, y, marker="s", s=39, color=COLORS[task], linewidths=0)
        key.text(.092, y, task, va="center", fontsize=10.1)
        counts = [int(r["paired_questions"]) for r in rows if r["dataset"] == task]
        low, high = min(counts), max(counts)
        n = f"{high:,}" if low == high else f"{low:,}–{high:,}"
        key.text(.985, y, n, ha="right", va="center", fontsize=10, color=MUTED)
    key.plot([.005, .985], [.578, .578], color="#DCE5E7", linewidth=.7)
    key.text(.005, .503, "Model", fontsize=10.5, weight="bold")
    for i, model in enumerate(MODELS):
        y = .418 - i * .072
        key.scatter(.028, y, s=43, marker=MARKERS[model], color=MUTED, linewidths=0, clip_on=False)
        key.text(.092, y, model, va="center", fontsize=10.1)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output / f"accuracy-vs-input-size.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--by-dataset", action="store_true")
    args = parser.parse_args()
    plot(args.source, args.output, args.by_dataset)
