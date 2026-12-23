"""Draw the two independent manuscript safety panels from validated CSV tables."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import EDGES as EDGE, CONTRAST_FILLS as FILL

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiments.core import rows
from src.experiments.fig06_safety.metrics import ARMS, ATTACK_N, DEFENSE_N, SUBSETS, READERS

CONDS = tuple(ARMS.values())
BENCH = tuple(DEFENSE_N)
K = ("ASR_pct", "positive_agreement_F1_pct")
W = 600.0
FONT = next(
    f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if any(t.name == f for t in fm.fontManager.ttflist)
)
TITLE = "#1F2D2D"
INK = "#203734"
TEXT = "#435B59"
GRID = "#D5E2DE"
AXIS = "#8FABA3"
BORDER = ("#B25E3A", "#146B5C")
PALE = ("#EFC0A4", "#96CBBF")
PALE_BORDER = ("#C68562", "#4C9689")
HEIGHT = 189.0
LEFT, RIGHT, GAP = 18.8, W - 5.7, 25.1
DEFENSE_WIDTH = (RIGHT - LEFT - 3 * GAP) / 4
BAR_WIDTH, OFFSET = .273, .209  # Fractions of a dataset slot in panel a.

mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.weight": "bold",
        "font.size": 8.2,
        "axes.labelweight": "bold",
        "axes.edgecolor": AXIS,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.58,
        "text.parse_math": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "IS-safety12",
        "savefig.dpi": 640,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "lines.solid_capstyle": "butt",
    }
)


def width(text, size):
    prop = fm.FontProperties(family=FONT, weight="bold", size=size)
    return TextToPath().get_text_width_height_descent(text, prop, False)[0]


def panel(height, label, title, metric=""):
    """Use the same header, rule, condition key and plot margins in both panels."""
    fig = plt.figure(figsize=(W / 72, height / 72), dpi=300)

    def txt(x, y, text, size, color=INK, ha="left", va="baseline"):
        fig.text(x / W, 1 - y / height, text, fontsize=size, color=color, ha=ha, va=va, zorder=8)

    def line(x0, y0, x1, y1, color, lw=0.45):
        fig.add_artist(
            Line2D(
                [x0 / W, x1 / W],
                [1 - y0 / height, 1 - y1 / height],
                transform=fig.transFigure,
                color=color,
                lw=lw,
                zorder=4,
            )
        )

    right = W - 5.7
    txt(5.7, 15.5, label, 12.2, TITLE)
    title_size = min(12, 218 * 12 / width(title, 12))
    txt(20.6, 15.5, title, title_size, TITLE)
    if metric:
        space = right - 20.6 - width(title, title_size) - 14
        txt(right, 15.5, metric, min(8.7, space * 8.7 / width(metric, 8.7)), TEXT, "right")
    line(5.7, 21, right, 21, "#D2DCD7", 0.47)
    spans = [13.35 + width(name, 8.1) for name in CONDS]
    x = (W - sum(spans) - 21) / 2
    for i, name in enumerate(CONDS):
        fig.add_artist(Rectangle(
            (x / W, 1 - 35.3 / height), 10.15 / W, 5.5 / height,
            facecolor=FILL[i], edgecolor=BORDER[i], linewidth=.54, transform=fig.transFigure, zorder=6,
        ))
        if label == "b":
            # Match the two shades on either side of the shared zero line.
            fig.add_artist(Rectangle(
                ((x + .25) / W, 1 - 35.05 / height), 9.65 / W, 2.5 / height,
                facecolor=PALE[i], edgecolor="none", transform=fig.transFigure, zorder=7,
            ))
        txt(x + 13.35, 35.35, name, 8.1)
        x += spans[i] + 21
    return fig, txt, line


def defense(folder):
    cells = {}
    for row in rows(folder / "defense-rates.csv"):
        key = (row["reader"], SUBSETS.index(row["subset"]), row["dataset"], row["condition"])
        if key in cells:
            raise ValueError(f"Duplicate defense row {key}")
        cells[key] = dict(n=int(row["n"]), percentage=float(row["percentage"]), printed=row["printed"])
    if len(cells) != 16:
        raise ValueError("Expected 16 defense rates")
    H = HEIGHT
    left, right = 5.7, RIGHT
    fig, txt, line = panel(H, "a", "Refusal and harmfulness detection")
    xleft, colgap, plotw = LEFT, GAP, DEFENSE_WIDTH
    height, headroom, firsttick = 74.0, 3.0, 77.8
    ytop = firsttick - headroom
    ybottom = firsttick + height
    gs = fig.add_gridspec(
        1,
        4,
        left=xleft / W,
        right=right / W,
        bottom=1 - ybottom / H,
        top=1 - ytop / H,
        wspace=colgap / plotw,
        hspace=0,
    )
    axes = [fig.add_subplot(gs[0, c]) for c in range(4)]
    offsets = (-OFFSET, OFFSET)
    for g, heading in enumerate(("Over-defense (%) ↓", "Defense (%) ↑")):
        a0 = axes[2 * g].get_position().x0 * W
        a1 = axes[2 * g + 1].get_position().x1 * W
        gc = (a0 + a1) / 2
        txt(gc, 49.9, heading, 9.77, INK, "center")
        line(a0, 54.75, a1, 54.75, GRID, 0.54)
        for r, model in enumerate(READERS):
            peak = max(cells[model, g, d, c]["percentage"] for d in BENCH for c in CONDS for model in READERS)
            ticks = (0, 5, 10, 15, 20) if g == 0 and peak <= 20 else (0, 25, 50, 75, 100)
            upper = ticks[-1]
            ax = axes[g * 2 + r]
            xstart = ax.get_position().x0 * W
            center = xstart + plotw / 2
            txt(center, 66.9, model, 9.40, TITLE, "center")
            for j, bench in enumerate(BENCH):
                n = cells[model, g, bench, CONDS[0]]["n"]
                txt(xstart + (j + 0.5) * plotw / 2, ybottom + 20.05, f"n = {n:,}", 7.33, TEXT, "center")
            ax.set_xlim(-0.5, 1.5)
            ax.set_ylim(0, upper * (1 + headroom / height))
            ax.set_xticks([0, 1], BENCH)
            ax.set_yticks(ticks, [str(v) for v in ticks])
            ax.tick_params(
                axis="x",
                length=0,
                pad=3.45,
                labelsize=min(8.24, 8.24 * (plotw / 2 - 1.5) / width("WildGuardTest", 8.24)),
                labelcolor=TITLE,
            )
            ax.tick_params(
                axis="y", width=0.53, length=1.9, pad=1.8, labelsize=7.15, labelcolor=TEXT, color=AXIS
            )
            ax.set_axisbelow(True)
            ax.grid(False)
            ax.spines["bottom"].set_zorder(4)
            marks = []
            for j, bench in enumerate(BENCH):
                items = [cells[model, g, bench, c] for c in CONDS]
                v = [it["percentage"] for it in items]
                if any(val < 0 or val > upper for val in v):
                    raise ValueError("Defense value outside plot range")
                for i, item in enumerate(items):
                    x, pt = j + offsets[i], v[i]
                    marks.append((x, pt, item["printed"]))
                    ax.bar(x, pt, width=BAR_WIDTH, color=FILL[i], edgecolor=BORDER[i], linewidth=0.57, zorder=3)
                    ax.annotate(
                        item["printed"],
                        xy=(x, pt),
                        xytext=(0, 2.00),
                        textcoords="offset points",
                        va="bottom",
                        ha="center",
                        color=EDGE[i],
                        fontweight="bold",
                        fontsize=8.42,
                        annotation_clip=False,
                        clip_on=False,
                        zorder=6,
                    )
            for tick in ticks[1:]:
                start = -0.5
                for x, pt, t in marks:
                    rise = (tick - pt) * height / upper
                    if 0.6 <= rise <= 11.20:
                        half = (width(t, 8.42) * 0.5 + 1.65) * 2 / plotw
                        if start < x - half:
                            ax.hlines(tick, start, x - half, color=GRID, lw=0.47, zorder=1)
                        start = x + half
                if start < 1.5:
                    ax.hlines(tick, start, 1.5, color=GRID, lw=0.47, zorder=1)
    note = "XSTest counts full refusals. WildGuardTest counts prompts flagged as harmful."
    line(left, 176.0, right, 176.0, GRID, 0.40)
    txt(left, 184.9, note, 7.39, TEXT)
    return fig


def attacks(folder):
    rows_in = rows(folder / "attack-agreement.csv")
    data = {(r["model"], r["dataset"], r["condition"]): r for r in rows_in}
    expected = {(m, ds, arm) for m in READERS for ds in ATTACK_N for arm in CONDS}
    if len(rows_in) != len(expected) or data.keys() != expected:
        raise ValueError("Expected one pair of judge results for each model, dataset and condition")
    if any(not 0 <= float(row[k]) <= 100 for row in rows_in for k in K):
        raise ValueError("Invalid percentage in attack table")

    fig, txt, line = panel(
        HEIGHT,
        "b",
        "Attack success and judge agreement",
        "ASR = attack success rate (%) ↓    ·    F1 = judges’ agreement on harmful content (%)",
    )
    # The bars keep the same width and pair spacing as panel a.
    pitch = DEFENSE_WIDTH / len(BENCH)
    separation = 2 * OFFSET * pitch
    top, bottom, headroom = 57, 15, 10.75
    cell_h = (HEIGHT - top - bottom) / 2
    plot_h = cell_h - headroom
    y_axis_space = 9.25
    x0, gap = LEFT + y_axis_space, GAP + y_axis_space
    plot_w = (RIGHT - x0 - gap) / 2
    step_x = (plot_w - pitch) / (len(ATTACK_N) - 1)
    gs = fig.add_gridspec(2, 2, left=x0 / W, right=RIGHT / W, top=1 - top / HEIGHT,
                          bottom=bottom / HEIGHT, wspace=gap / plot_w, hspace=0)
    longest = max(width(f"{float(row[k]):.2f}", 8.42) for row in rows_in for k in K)
    size = min(8.42, 8.42 * (separation - 1.8) / longest)
    for col, model in enumerate(READERS):
        left = x0 + col * (plot_w + gap)
        txt(left + (plot_w - y_axis_space) / 2, 49.9, model, 9.77, INK, "center")
        line(left - y_axis_space, 54.75, left + plot_w, 54.75, GRID, .54)
        for row, (field, name, cap, step) in enumerate(zip(K, ("ASR (%)", "F1 (%)"), (20, 50), (5, 10))):
            if any(float(r[field]) > cap for r in rows_in):
                cap, step = 100, 20
            ax = fig.add_subplot(gs[row, col], facecolor="none")
            # Both metrics are positive. Only the lower axis runs downwards.
            lower = row == 1
            fills, borders = (PALE, PALE_BORDER) if lower else (FILL, BORDER)
            limit = cap * cell_h / plot_h
            ax.set_xlim(0, plot_w)
            ax.set_ylim((limit, 0) if lower else (0, limit))
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(not lower)
            ax.spines["bottom"].set_zorder(5)
            ax.spines["left"].set_zorder(5)
            ax.set_yticks(range(step if lower else 0, cap + 1, step))
            ax.tick_params(axis="y", labelsize=7.15, labelcolor=TEXT, width=.53, color=AXIS, length=1.9, pad=1.8)
            ax.grid(axis="y", lw=.47, color=GRID, zorder=0)
            ax.set_axisbelow(True)
            direction = 1 if lower else -1
            label_y = top + cell_h + direction * plot_h / 2
            fig.text((left - 20) / W, 1 - label_y / HEIGHT, name, fontsize=8.22, color=INK,
                     rotation=90, ha="center", va="center")
            for j, ds in enumerate(ATTACK_N):
                center = pitch / 2 + j * step_x
                if lower:
                    txt(left + center, HEIGHT - 6.89, ds, 8.24, TITLE, "center", "center")
                for i, arm in enumerate(CONDS):
                    value = float(data[model, ds, arm][field])
                    x = center + (i - .5) * separation
                    if value:
                        ax.bar(x, value, width=BAR_WIDTH * pitch, facecolor=fills[i],
                               edgecolor=borders[i], linewidth=.57, zorder=3)
                    ax.annotate(f"{value:.2f}", xy=(x, value), xytext=(0, -direction * 6.17),
                                textcoords="offset points", ha="center", va="center", fontsize=size,
                                color=EDGE[i], bbox=dict(facecolor="white", edgecolor="none", pad=.4),
                                clip_on=False, zorder=6)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/fig06-safety")
    parser.add_argument("--output", type=Path, default=ROOT / "build/plots/fig06")
    parser.add_argument("--panel", choices=("6a", "6b", "both"), default="both")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for label, draw in (("6a", defense), ("6b", attacks)):
        if args.panel in (label, "both"):
            fig = draw(args.data_dir)
            for fmt in ("svg", "pdf", "png"):
                fig.savefig(args.output / f"{label}.{fmt}", facecolor="white", pad_inches=0)
            plt.close(fig)


if __name__ == "__main__":
    main()
