"""Figure 5a. Compare non-English text incidence across training checkpoints."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import EDGES
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/fig05-formation/training"
OUT = ROOT / "build/plots/fig05a-nonenglish-natural-eos"
STYLES = [
    ("multilingual", "Multilingual pretraining", EDGES[1], "-"),
    ("english", "English-only pretraining", EDGES[0], (0, (4.5, 2.3))),
]


def read_observations(folder, matched):
    fields = {"branch", "additional_tokens", "concept_id", "detected_nonenglish",
              "stopped_eos", "stop_reason", "n_tokens"}
    df = pd.read_csv(folder / "output-language-evidence.csv.gz",
                     usecols=lambda name: name in fields)
    assert df.detected_nonenglish.isin([0, 1]).all()
    if not matched:
        assert df.n_tokens.gt(0).all()
        unfinished = df.loc[df.stopped_eos.eq(0)]
        if not unfinished.empty:
            # A verified occurrence settles the binary outcome, even in a recurring
            # sequence. An unfinished text with no evidence could still turn positive.
            if not unfinished.detected_nonenglish.eq(1).all():
                raise ValueError("The final event rate is unresolved for one or more outputs.")
            allowed = {"repetition", "in_progress", "evidence_confirmed"}
            if "stop_reason" not in df or not unfinished.stop_reason.isin(allowed).all():
                raise ValueError("Missing or unrecognized stopping status.")
    table = df.pivot(index="concept_id", columns=["branch","additional_tokens"],
                     values="detected_nonenglish").sort_index()
    assert table.shape == (1378, 23) and table.notna().all().all()
    assert set(table.columns.get_level_values(0)) == {"shared", "english", "multilingual"}
    assert list(table["shared"].columns) == [0]
    assert table["english"].columns.equals(table["multilingual"].columns)
    return table


def checkpoint_rates(table):
    n = len(table)
    positive = table.sum(axis=0)
    p = positive / n
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denominator
    radius = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denominator
    result = pd.DataFrame({
        "responses": n, "positive": positive, "percent": 100*p,
        "low_pct": 100*(center-radius).clip(lower=0),
        "high_pct": 100*(center+radius).clip(upper=1),
    }).reset_index()
    return result.sort_values(["additional_tokens", "branch"])


def draw_curve(ax, rates):
    baseline = rates.loc[rates.branch == "shared"]
    # Stagger the labels of closely spaced late checkpoints on the log axis.
    offsets = {
        "multilingual": [(-2,16), (0,12), (1,14), (1,13), (0,13), (-2,-12),
                         (-8,14), (0,15), (-5,-16), (-6,15), (1,-14), (9,15)],
        "english": [(5,9), (0,-13), (0,-11), (0,-12), (0,-12), (0,12),
                    (-2,-13), (0,13), (-9,-12), (-2,16), (1,-8), (8,14)],
    }
    for branch, label, color, style in STYLES:
        sub = pd.concat([baseline, rates.loc[rates.branch == branch]]).sort_values("additional_tokens")
        x = sub.additional_tokens.to_numpy() / 1e6
        assert len(x) == 12 and np.all(np.diff(x) > 0)
        y = sub.percent.to_numpy()
        ax.fill_between(x, sub.low_pct.to_numpy(), sub.high_pct.to_numpy(), color=color,
                        alpha=.14, lw=0, zorder=1)
        ax.plot(x, y, color=color, ls=style, lw=1.9, marker="o", ms=2.8,
                mec=color, mfc=color if branch == "multilingual" else "white",
                mew=.75, label=label, zorder=3)
        for i, (xx, yy, offset) in enumerate(zip(x, y, offsets[branch])):
            if i == 0 and branch == "english":
                continue
            col = "#3B4042" if i == 0 else color
            ax.annotate(f"{yy:.2f}", (xx, yy), xytext=offset,
                        textcoords="offset points", ha="center", va="center",
                        color=col, fontsize=9.2, weight="bold", zorder=5,
                        arrowprops={"arrowstyle":"-", "color":col, "lw":.48,
                                    "shrinkA":4, "shrinkB":2.4} if i >= 7 else None)
    ax.set_xscale("symlog", base=10, linthresh=10, linscale=.48)
    ax.set_xlim(-1.7, 965)
    ax.set_xticks([0,10,30,100,300,800], labels=["0","10","30","100","300","800"])
    ax.xaxis.set_minor_locator(NullLocator())
    ymax = rates.high_pct.max()
    ticks = MaxNLocator(nbins=5, steps=[1,2,2.5,5,10]).tick_values(0, 1.03*ymax)
    half_step = (ticks[1] - ticks[0]) / 2
    top = min(100, math.ceil(1.03*ymax / half_step)*half_step)
    ax.set_ylim(0, top)
    ax.set_yticks(ticks[ticks <= top])
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_linewidth(.85)
    ax.spines[["bottom", "left"]].set_color("#242424")
    ax.tick_params(direction="out", length=3.4, width=.75, pad=4, labelsize=16)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.set_xlabel("Additional training tokens (millions)", labelpad=6,
                  fontsize=18, fontweight="bold")
    ax.set_ylabel("Probability (%)", labelpad=9,
                  fontsize=18, fontweight="bold")


def render(input_folder, out):
    # Matched excerpts remain reproducible for comparison with the earlier panel.
    matched_method = input_folder / "observation-method.json"
    matched = matched_method.is_file() and "length_distribution" in json.loads(matched_method.read_text())
    observations = read_observations(input_folder, matched)
    rates = checkpoint_rates(observations)
    n_prompts = len(observations)
    if matched:
        method = json.loads(matched_method.read_text())
        lengths = sorted(map(int, method["length_distribution"]))
        assert method["n_concepts"] == n_prompts
        scope = f"Matched output lengths ({lengths[0]}–{lengths[-1]} tokens per prompt)"
    else:
        scope = "Non-English text at any position in the response"
    published = pd.read_csv(input_folder / "checkpoint-language-rates.csv").set_index(
        ["branch", "additional_tokens"])
    for row in rates.itertuples():
        match = published.loc[row.branch, row.additional_tokens]
        assert row.positive == match.positive and row.responses == match.n_outputs
        assert abs(row.percent - match.percent) < 1e-7
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / "checkpoint-incidence.csv", index=False)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                         "text.color":"#171717","axes.labelcolor":"#111111","pdf.fonttype":42,
                         "svg.fonttype":"none", "savefig.transparent":False})
    fig = plt.figure(figsize=(8.6, 4.35), facecolor="white")
    fig.text(.024,.935,"a", fontsize=23, weight="bold", va="center")
    fig.text(.087,.935,"Probability of cross-language use",
             fontsize=23, weight="bold", va="center")
    ax = fig.add_axes([.12,.184,.85,.546])
    draw_curve(ax, rates)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False,
               loc="center", bbox_to_anchor=(.52,.814), prop={"size":13,"weight":"bold"},
               handlelength=1.9, handletextpad=.5, columnspacing=1.45)
    fig.savefig(out / "nonenglish-use.png", dpi=600, facecolor="white")
    fig.savefig(out / "nonenglish-use.svg", facecolor="white")
    fig.savefig(out / "nonenglish-use.pdf", facecolor="white")
    plt.close(fig)
    caption = (
        f"{scope}. Each checkpoint uses the same {n_prompts:,} English prompts. "
        "Points show measured checkpoints. Shading shows pointwise 95% Wilson intervals. "
        "The training-token axis is logarithmic above 10 million tokens.")
    if "n_repetition" in published and published.n_repetition.sum() > 0:
        caption += (f" Of {published.n_outputs.sum():,} responses, {published.n_eos.sum():,} "
                    f"ended at the sampled end token. {published.n_repetition.sum()} "
                    "additional responses were stopped during sustained repetition. "
                    f"{published.n_repetition_positive.sum()} had already contained non-English text.")
    (out / "figure-caption.txt").write_text(caption + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    render(args.input,args.out)
