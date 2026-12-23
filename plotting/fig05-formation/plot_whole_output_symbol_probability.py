"""Figure 5b. Show how often an emoji or math symbol appears in a sampled answer."""

import csv
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import EDGES, SYMBOL
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/fig05-formation/training"
OUT = ROOT / "build/plots/fig05b-whole-output"
BOUNDARY = 800_063_488
END = BOUNDARY + 611 * 131_072
AFTER = {BOUNDARY + step * 131_072 for step in (39, 77, 153, 306, 458, 611)}
SERIES = (("emoji", "Emoji", EDGES[1], "o"), ("math", "Math symbols", SYMBOL, "s"))


def position(tokens):
    """The two linear stages have different horizontal scales and a shared endpoint."""
    split = .39
    if tokens <= BOUNDARY:
        return split * tokens / BOUNDARY
    return split + (1 - split) * (tokens - BOUNDARY) / (END - BOUNDARY)


def wilson_interval(positive, n):
    z = NormalDist().inv_cdf(.975)
    p = positive / n
    center = (p + z*z / (2*n)) / (1 + z*z / n)
    radius = z * math.sqrt(p * (1-p) / n + z*z / (4*n*n)) / (1 + z*z / n)
    return 100 * max(0., center - radius), 100 * min(1., center + radius)


def read_series():
    with (RESULTS / "checkpoint-symbol-rates.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    result = {}
    for family, *_ in SERIES:
        selected = [r for r in rows if r["family"] == family and
                    r["branch"] in {"shared", "multilingual", "symbol"}]
        by_stage = sorted(selected, key=lambda r: int(r["additional_tokens"]))
        tokens = [int(r["additional_tokens"]) for r in by_stage]
        if not (tokens and tokens[0] == 0 and BOUNDARY in tokens and
                {t for t in tokens if t > BOUNDARY} == AFTER and len(set(tokens)) == len(tokens)):
            raise ValueError(f"Missing or duplicate training checkpoints for {family}")
        for row in by_stage:
            n, k, unresolved = (int(row[key]) for key in ("n_outputs", "n_positive", "n_unresolved"))
            if n != 1378 or not (0 <= k <= k + unresolved <= n):
                raise ValueError(f"Inconsistent counts for {family}: {row}")
        result[family] = by_stage
    return result


def render():
    series = read_series()
    OUT.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42, "svg.fonttype":"none", "text.color":"#142D35",
                         "axes.labelcolor":"#142D35", "xtick.color":"#29454E",
                         "ytick.color":"#29454E"})
    fig = plt.figure(figsize=(8.6, 4.35), facecolor="white")
    fig.text(.024, .935, "b", weight="bold", fontsize=23, va="center")
    fig.text(.081, .935, "Emoji and math-symbol use during training",
             weight="bold", fontsize=21, va="center")
    ax = fig.add_axes([.095, .18, .865, .485])
    left, right = -.012, 1.12
    boundary = position(BOUNDARY)
    ax.axvspan(left, boundary, color="#F1F5F7", linewidth=0)
    ax.axvspan(boundary, right, color="#EDF6F3", linewidth=0)
    ax.axvline(boundary, color="#72928A", lw=.85, ls=(0,(3,3)))
    for x, label, color in [((left+boundary)/2, "Multilingual training", "#486674"),
                             ((boundary+right)/2, "Symbol + emoji training", "#256A61")]:
        ax.text(x, 1.035, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                weight="bold", color=color, fontsize=12)
    ymax = 0.
    for family, label, color, marker in SERIES:
        xs, ys, lower, upper = [], [], [], []
        spans = []
        for row in series[family]:
            n = int(row["n_outputs"])
            k = int(row["n_positive"])
            missing = int(row["n_unresolved"])
            xs.append(position(int(row["additional_tokens"])))
            ys.append(100*k/n)
            if missing:
                spans.append((xs[-1], 100*k/n, 100*(k+missing)/n))
            lower.append(wilson_interval(k, n)[0])
            upper.append(wilson_interval(k+missing, n)[1])
        ymax = max(ymax, max(upper))
        ax.fill_between(xs, lower, upper, color=color, alpha=.16, linewidth=0)
        ax.plot(xs, ys, color=color, marker=marker, ms=4, lw=1.9, mew=1,
                mfc=color if family == "emoji" else "white", label=label,
                linestyle="-" if family == "emoji" else (0, (4, 1.7)), zorder=3)
        for x, lo, hi in spans:
            ax.vlines(x, lo, hi, color=color, lw=1.2, zorder=4)
            ax.plot([x,x], [lo,hi], ls="none", marker="_", ms=6, color=color,
                    markeredgewidth=1, zorder=4, clip_on=False)
        # Label the expanded stage. Offsets are in points, so label positions
        # remain the same relative to their markers at print and screen sizes.
        label_offsets = {
            "emoji": [(-3, 8), (7, 12), (0, -12), (0, -12), (0, -12), (6, -2)],
            "math": [(18, -7), (0, 15), (4, -13), (0, 15), (0, 15), (6, 2)],
        }
        measured = [(x, y) for x, y in zip(xs, ys) if x > boundary]
        for index, ((x, y), offset) in enumerate(zip(measured, label_offsets[family])):
            ax.annotate(f"{y:.2f}", (x, y), xytext=offset, textcoords="offset points",
                        ha="left" if index == len(measured)-1 else "center", va="center",
                        fontsize=9.8, weight="bold", color=color)
    yticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, 1.05*ymax)
    ax.set_ylim(0, yticks[-1])
    ax.set_yticks(yticks)
    ax.set_xlim(left, right)
    ax.set_axisbelow(True)
    ticks = [0, 400_000_000, BOUNDARY] + [BOUNDARY+i*1_000_000 for i in (20,40,60,80)]
    ax.set_xticks([position(t) for t in ticks], [str(round(t / 1e6)) for t in ticks])
    ax.set_xlabel("Additional training tokens (millions)", fontsize=15, weight="bold", labelpad=5)
    ax.set_ylabel("Probability (%)", fontsize=15, weight="bold", labelpad=5)
    ax.tick_params(length=3.5, labelsize=13, pad=4)
    for tick in ax.get_xticklabels()+ax.get_yticklabels():
        tick.set_weight("bold")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#668089")
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.53,.815),
               ncol=2, frameon=False, prop={"size":14, "weight":"bold"})
    fig.savefig(OUT/"symbol-use.png", dpi=600)
    fig.savefig(OUT/"symbol-use.pdf")
    fig.savefig(OUT/"symbol-use.svg")
    plt.close(fig)
    (OUT/"figure-caption.txt").write_text(
        "At each checkpoint, the same 1,378 English prompts described an emoji or Unicode "
        "symbol concept and allowed any language, emoji or mathematical notation. Each sampled answer "
        "was scored separately for the presence of emoji and math notation, at any "
        "position in the generated text. An answer may count in both categories. "
        "Lines show the observed percentages. All 8,268 answers from the six symbol-training "
        "checkpoints reached the model's end token. Two previously sampled answers at 700M "
        "stopped after sustained repetition. A capped vertical mark gives "
        "the possible percentage range when a repeat-stopped output had not yet used a "
        "form. Shading gives pointwise 95% Wilson intervals across prompts, widened to "
        "include this stopping uncertainty where applicable. The horizontal "
        "scale expands after 800 million additional training tokens.\n",
        encoding="utf-8")


if __name__ == "__main__":
    render()
