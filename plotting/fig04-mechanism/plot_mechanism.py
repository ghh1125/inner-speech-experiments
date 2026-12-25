"""Render Figures 4a–c from annotations and paired tables."""
from collections import Counter
from html import escape
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import model_color

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/fig04-mechanism"
OUT = ROOT / "build/plots/fig04"
DATASETS = ("QuALITY", "SynContextQA", "LoCoMo", "LongBench v2")
MODELS = ("GPT 5.6 Luna", "DeepSeek V4.1 Flash", "Qwen3.8-Flash", "GLM 5.3 Flash",
          "MiniMax M3", "Doubao Seed 2.1 Pro", "GPT 6.1 Terra")
COLORS, EDGES = zip(*(model_color(m) for m in MODELS))
MARKERS = ("s", "o", "s", "D", "^", "v", "h")
INK, MUTED, RULE = "#1d3334", "#486263", "#dae6e3"


def word_examples():
    html = """<!doctype html><meta charset="utf-8"><title>Content and function words</title>
<style>body{margin:1em auto;max-width:1600px;color:#203331;font:17px/1.55 Arial,sans-serif}
h2{border-bottom:1px solid #cddbd6}main{display:grid;grid-template-columns:repeat(4,1fr);gap:1.3rem}
header{display:flex;align-items:center;justify-content:space-between}section{display:flex;flex-direction:column}
h3{background:#eff5f2;color:#0A594B;padding:.3em;font-size:1em}footer{margin-top:auto;font-weight:bold}
.content{background:#CEE7DC;color:#0A594B}.function{background:#F6DDC2;color:#763C24}
span{padding:1px 2px}i{display:block;background:#BE7048;height:5px}i b{display:block;height:5px;background:#247D69}
@media(max-width:1000px){main{grid-template-columns:repeat(2,1fr)}}</style>
<header><h2>a　Content and function words</h2><div><span class="content">Content words</span>　
<span class="function">Function words</span></div></header><main>"""
    cases = json.loads((DATA / "illustrative-word-units.json").read_text(encoding="utf-8"))
    for ex in cases:
        caption = {"NL": "Natural language", "IS": "Inner speech"}[ex["condition"]]
        html += f'<section><h3>{escape(ex["language"])} · {caption}</h3><p>'
        for i, (token, kind) in enumerate(ex["units"]):
            if kind not in ("unmarked", "function", "content"):
                raise ValueError(kind)
            if i and token not in ",.;:!?。，。":
                html += " "
            if kind == "unmarked":
                html += escape(token)
            else:
                # A time is one item. The intervening colon is left unshaded.
                html += ":".join(f'<span class="{kind}">{escape(piece)}</span>' for piece in token.split(":"))
        counts = Counter(k for _, k in ex["units"])
        c, f = counts["content"], counts["function"]
        html += f'</p><footer>{c} content　　 {f} function<i><b style="width:{100*c/(c+f):.6f}%"></b></i></footer></section>'
    (OUT / "fig04a.html").write_text(html + "</main>", encoding="utf-8")


def type_scale():
    # Keep the long header and adjacent signed values apart with Matplotlib's wider fallback.
    return .83 if fm.FontProperties().get_name() == "DejaVu Sans" else 1


def canvas(title, note, scatter=False):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.77 if scatter else 4.25), sharey=True)
    fig.subplots_adjust(left=.071 if scatter else .052, right=.987, top=.563 if scatter else .59,
                        bottom=.17 if scatter else .035,
                        wspace=.08 if scatter else .045)
    fig.text(.012, .905 if scatter else .917, title, size=23.5 * type_scale() if scatter else 21.6, weight="bold")
    fig.add_artist(Line2D([.012, .986], [.869, .869], color=RULE, transform=fig.transFigure))
    fig.text(.018, .797, note, size=15.1 * type_scale() if scatter else 13.8, color=MUTED,
             weight="bold" if scatter else "normal")
    for ax in axes:
        ax.set_axisbelow(True)
        if scatter:
            ax.grid(axis="y", color=RULE, lw=.6)
        ax.tick_params(colors=MUTED, labelsize=13 if scatter else 12.5, length=2)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#b7cbc7")
    return fig, axes


def save(fig, letter, output):
    for fmt in ("pdf", "svg", "png"):
        fig.savefig(output / f"fig04{letter}.{fmt}", facecolor="white", dpi=250)
    plt.close(fig)


def changes(data=DATA, output=OUT):
    table = pd.read_csv(data / "word-class-changes.csv").set_index(["dataset", "model"])
    fig, axes = canvas("b   Changes in content- and function-word shares",
                       "Change from natural language in percentage points (pp). Positive bars show content-word gains "
                       "and negative bars show function-word losses.")
    fig.legend(handles=[Patch(color=c, label=m) for m, c in zip(MODELS, COLORS)], frameon=False,
               ncol=7, bbox_to_anchor=(.007, .662, .986, .085), mode="expand",
               loc="center", handlelength=1, handletextpad=.45, prop={"size": 13.25, "weight": "bold"})
    label_size = 13.4 * type_scale()
    bound = max(45, 1.2 * table[["change_content_words_plus_emoji_pp", "change_function_words_pp"]].abs().max().max())
    for ax, ds in zip(axes, DATASETS):
        ax.set_title(ds, loc="left", pad=8, weight="bold", size=14.25)
        ax.set_facecolor("#f7faf9")
        ax.set(xlim=(-.6, 6.6), ylim=(-bound, bound), xticks=[])
        if bound == 45:
            ax.set_yticks([-40, -20, 0, 20, 40])
        ax.spines[:].set_visible(False)
        for i, model in enumerate(MODELS):
            row = table.loc[(ds, model)]
            for field, alpha in (("change_content_words_plus_emoji_pp", 1), ("change_function_words_pp", .60)):
                v = row[field]
                ax.bar(i, v, .78, color=COLORS[i], alpha=alpha, linewidth=0)
                ax.text(i, v + np.sign(v)*1.4, f"{v:+.1f}".replace("-", "−"), ha="center",
                        va="bottom" if v > 0 else "top", weight="bold", size=label_size)
        ax.axhline(0, lw=1.1, color="#6E827D")
    axes[0].set_ylabel("pp", weight="bold", rotation=0, labelpad=11, size=12)
    save(fig, "b", output)


def references(data=DATA, output=OUT):
    counts = pd.read_csv(data / "relative-references.csv").set_index(["dataset", "model"], verify_integrity=True)
    pairs = counts.loc[pd.MultiIndex.from_product([DATASETS, MODELS]),
                       ["count_percent_of_source", "density_multiple_of_source"]]
    if not np.isfinite(pairs.values).all():
        raise ValueError("Expected finite reference counts and densities for each model and dataset")
    n = ((pairs.count_percent_of_source < 100) & (pairs.density_multiple_of_source > 1)).sum()
    if (pairs.density_multiple_of_source <= 0).any():
        raise ValueError("A zero density cannot be shown on the log scale in Figure 4c.")
    xmax = max(108, 1.05 * pairs.count_percent_of_source.max())
    ymin = min(.17, .85 * pairs.density_multiple_of_source.min())
    ymax = max(21, 1.15 * pairs.density_multiple_of_source.max())
    shade = "#E3F2EC"
    lengths = pd.read_csv(data / "source-lengths.csv").set_index("dataset")
    fig, axes = canvas("c   Reference count and density relative to natural language",
                       "Reference density is expressed as a multiple of natural language. Reference count is a "
                       "percentage of the count in the same natural-language texts.",
                       scatter=True)
    highlight = Patch(facecolor=shade, edgecolor="#7FAE9D",
                      label=f"Fewer references per text, more per kbit ({n} of {len(pairs)} pairs)")
    fig.legend(handles=[highlight], loc="center right", bbox_to_anchor=(.99, .925), frameon=False,
               handlelength=1.45, handletextpad=.5, borderaxespad=0, labelcolor="#20594D",
               prop={"size": 15.4 * type_scale(), "weight": "bold"})
    keys = [Line2D([], [], ls="", marker="o", mfc="white", mec=INK, label="Natural language", ms=8)]
    for i, name in enumerate(MODELS):
        keys.append(Line2D([], [], ls="", marker=MARKERS[i], mfc="white" if i == 1 else COLORS[i],
                           mec=EDGES[i], mew=.9, ms=8, label=name))
    fig.legend(handles=keys, ncol=8, bbox_to_anchor=(.007, .685, .985, .08), mode="expand",
               loc="center", frameon=False, handlelength=1, handletextpad=.35, prop={"size": 13.2, "weight": "bold"})
    for ax, ds in zip(axes, DATASETS):
        length = lengths.at[ds, "mean_input_kB"]
        ax.text(.03, 1.187, ds, transform=ax.transAxes, size=15.5, weight="bold")
        ax.text(.03, 1.055, f"Mean input length {length:.3f} kB" if length < 1 else f"Mean input length {length:.1f} kB",
                transform=ax.transAxes, size=13.1, color=MUTED, weight="bold")
        ax.set_yscale("log", base=2)
        ticks = 2.0 ** np.arange(np.ceil(np.log2(ymin)), np.floor(np.log2(ymax)) + 1)
        ax.set_yticks(ticks, [f"{v:g}×" for v in ticks])
        ax.set(xlim=(0, xmax), ylim=(ymin, ymax))
        if xmax == 108:
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.fill_between([0, 100], 1, ax.get_ylim()[1], facecolor=shade, linewidth=0, zorder=0)
        ax.axhline(1, ls="--", lw=1, color="#84a59c")
        ax.axvline(100, ls=":", lw=1, color="#84a59c")
        for marker, model in zip(keys, ("Natural language", *MODELS)):
            row = counts.loc[(ds, model)]
            ax.plot(row.count_percent_of_source, row.density_multiple_of_source, marker=marker.get_marker(),
                    mfc=marker.get_markerfacecolor(), mec=marker.get_markeredgecolor(), ms=8, mew=.9)
    axes[0].set_ylabel("Mean references per kbit", size=14.5, weight="bold")
    fig.text(.53, .05, "Mean reference count (% of natural language)", ha="center", weight="bold", size=16)
    save(fig, "c", output)


def configure():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "svg.fonttype": "none"})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    configure()
    word_examples()
    changes()
    references()
