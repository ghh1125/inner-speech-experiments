"""Figure 5d/e. Keep training-stage colors and five model pairs consistent."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import EDGES as EDGE, FILLS as FILL
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/fig05-formation"
OUT = ROOT / "build/plots/fig05de"
sys.path.insert(0, str(ROOT / "src/experiments/fig05_formation"))
from analyze_semantic_pairs import fits, MODELS

INK, MUTED, RULE = "#1c3334", "#435f5e", "#d6e3df"
STAGES = ("Base", "Post-training")
MARKERS = ("o", "s", "^", "D", "p")


def panel(title, subtitle, top, two_lines=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "axes.labelsize": 13, "axes.labelweight": "bold", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10.3, 5.7))
    fig.subplots_adjust(left=.119, right=.975, top=top, bottom=.15)
    fig.text(.013, .965, title, va="top", size=18, weight="bold", linespacing=1.04)
    rule = .834 if two_lines else .89
    fig.add_artist(Line2D([.012, .986], [rule, rule], transform=fig.transFigure, color=RULE))
    fig.text(.033, top + .022, subtitle, fontsize=11.3, weight="bold", color=MUTED)
    ax.set(ylim=(0, 111), yticks=np.arange(0, 101, 25), ylabel="Inner-speech generation\npropensity (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=.75)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#94ada7")
    ax.tick_params(colors=MUTED, length=3, labelsize=11)
    return fig, ax


def save(fig, name, output):
    for fmt in ("pdf", "png", "svg"):
        fig.savefig(output / f"{name}.{fmt}", dpi=260, facecolor="white")
    plt.close(fig)


def news(source=DATA / "posttraining-news-extension/figure-source-data.csv", output=OUT):
    frame = pd.read_csv(source)
    data = frame[frame.language == "all"].set_index("model_key", verify_integrity=True).loc[list(MODELS)]
    # Fresh news.csv contains checkpoint keys and counts. The release also includes display labels.
    if "model" not in data and "stage" not in data:
        data["model"], data["stage"] = zip(*(MODELS[k].rsplit(" ", 1) for k in data.index))
    if not (data.n.gt(0).all() and np.allclose(data.percent, 100 * data.adopted_n / data.n)):
        raise ValueError("News percentages disagree with the generation counts")
    if (data.model + " " + data.stage).tolist() != list(MODELS.values()):
        raise ValueError("Stage and model labels do not agree")
    fig, ax = panel("d   Inner-speech generation before and after post-training",
                    "CNN/DailyMail (English) + XL-Sum (Chinese, Japanese)", .724)
    fig.legend(handles=[Patch(facecolor=FILL[i], edgecolor=EDGE[i], label=s) for i, s in enumerate(STAGES)],
               ncol=2, loc="center", bbox_to_anchor=(.52, .840), prop={"weight": "bold", "size": 12}, frameon=False)
    for i in range(2):
        pos = np.arange(5) + (i - .5) * .285
        vals = data.percent.to_numpy()[i::2]
        ax.bar(pos, vals, width=.23, color=FILL[i], edgecolor=EDGE[i], lw=1)
        for x, y in zip(pos, vals):
            ax.text(x, y+1.65, f"{y:.1f}%", ha="center", color=EDGE[i], size=11, weight="bold")
    ax.set_xticks(range(5), data.model.tolist()[::2], weight="bold")
    ax.set_xlabel("Model")
    save(fig, "fig05d", output)


def semantic(source=DATA / "semantic-reading/figure-source-data.csv", output=OUT):
    frame = pd.read_csv(source).set_index("key").loc[list(MODELS)]
    if frame.model.tolist() != list(MODELS.values()):
        raise ValueError("Unpaired checkpoint")
    fig, ax = panel("e   How semantic comprehension relates to\n     the propensity to generate inner speech",
                    "RACE + QuALITY", .559, True)
    x, y = frame.semantic_pct.to_numpy(), frame.inner_speech_label_pct.to_numpy()
    grid, mid, radius, _, _ = fits(x, y)
    ax.fill_between(grid, mid - radius, mid + radius, fc="#D4E8E1")
    ax.plot(grid, mid, color="#476F67", lw=1.65, zorder=2)
    keys = []
    for i, row in enumerate(frame.itertuples()):
        color, marker = EDGE[i % 2], MARKERS[i // 2]
        ax.errorbar(x[i], y[i], xerr=[[x[i] - row.semantic_ci_low], [row.semantic_ci_high - x[i]]],
                    yerr=[[y[i] - row.label_ci_low], [row.label_ci_high - y[i]]], fmt=marker,
                    color=color, markersize=9, mec="white", mew=.85, elinewidth=1.1, capsize=3, zorder=4)
        keys.append(Line2D([], [], ls="", marker=marker, color=color, ms=8.5, label=row.model))
    fig.legend(handles=keys[::2] + keys[1::2], loc="center", bbox_to_anchor=(.53, .714),
               ncol=2, labelspacing=.32, frameon=False, handletextpad=.25, prop={"size": 10.5, "weight": "bold"})
    lo = min(44, frame.semantic_ci_low.min() - 1)
    hi = max(95, frame.semantic_ci_high.max() + 1)
    ax.set(xlabel="Semantic comprehension (%)", xlim=(lo, hi))
    if (lo, hi) == (44, 95):
        ax.set_xticks([50, 60, 70, 80, 90])
    save(fig, "fig05e", output)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    news()
    semantic()
