"""Render the single six-panel appendix figure from model–language summaries."""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plotting.support.audit_panel_alignment import require_matplotlib_panel_alignment
from src.appendix.composition import CATEGORIES, LANGUAGES, OUTPUT, ROOT

LABELS = {"Code": "Code / inline markup", "Unicode symbols (So)": "Graphical symbols"}
TITLE, INK, MUTED = "#1C2D2C", "#233C39", "#526965"
GREEN, RULE = "#0A675B", "#BFD2CD"
# One log scale and one sequential color ramp for both data sections and all panels.
TEAL = LinearSegmentedColormap.from_list(
    "teal", ["#E5F1ED", "#D1E9E1", "#B1DACE", "#83C3B0", "#459D87", "#07594E"], N=512
)
NORM = LogNorm(vmin=0.001, vmax=100, clip=True)
FONT = next(
    n
    for n in ("Arial", "Liberation Sans", "DejaVu Sans")
    if any(f.name == n for f in fm.fontManager.ttflist)
)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 6,
        "text.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "text.parse_math": False,
        "svg.hashsalt": "IS-appendix",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "lines.solid_capstyle": "butt",
    }
)
# Physical dimensions are in points. Row labels are shared across the three panels.
width_mm = 272
W = width_mm / 25.4 * 72
SIDE, TOP, FOOT, DX, DY, LABEL_W = 6.0, 4.8, 26.0, 11.5, 14.0, 87.0
PW = (W - 2 * SIDE - LABEL_W - 2 * DX) / 3
CW = PW / 6
TEXT = TextToPath()


def read_source(filename):
    """Expect six observed models per language. Never create an unobserved model column."""
    groups = {lang: {} for lang in LANGUAGES}
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            lang, family = row["input_language"], row["model_family"]
            if family in groups[lang] or int(row["n"]) <= 0:
                raise ValueError(f"Invalid model group for {lang} / {family}")
            shares = [float(row[k]) for k in CATEGORIES]
            if not all(0 <= x <= 100 for x in shares) or not math.isclose(
                math.fsum(shares), float(row["assigned_pct"]), abs_tol=1e-7
            ):
                raise ValueError(f"Invalid character shares for {lang} / {family}")
            groups[lang][family] = row
    panels = []
    for lang, models in groups.items():
        if len(models) != 6:
            raise ValueError(f"Figure S1 needs six measured models for {lang}, found {len(models)}")
        panels.append((lang, list(models.values())))
    return panels


def luminance(color):
    c = np.array(to_rgb(color))
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]


def foreground(face):
    lum = luminance(face)
    if 1.05 / (lum + 0.05) >= 4.5:
        return "white"
    for color in ("#142F2C", "#081C1A", "#000000"):
        if (lum + 0.05) / (luminance(color) + 0.05) >= 4.5:
            return color
    raise ValueError("No legible text color")


def put(ax, x, y, text, size, color=INK, bold=False, ha="left", max_width=None):
    style = "bold" if bold else "normal"
    if max_width is not None:
        prop = fm.FontProperties(family=FONT, size=size, weight=style)
        width = TEXT.get_text_width_height_descent(text, prop, False)[0]
        size = min(size, size * max_width / width)
    if size < 5:
        raise ValueError(f"{text} is too wide at publication size")
    ax.text(
        x, y, text, va="center", ha=ha, fontsize=size, color=color, weight=style, clip_on=False, zorder=5
    )


def rect(ax, x, y, w, h, fc):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="none", lw=0, clip_on=False, zorder=1))


def line(ax, y, x0=0, x1=PW, color=RULE, lw=0.43):
    ax.add_line(Line2D([x0, x1], [y, y], color=color, lw=lw, zorder=2, clip_on=False))


def legend(fig, H):
    span = W - 2 * SIDE
    key = fig.add_axes([SIDE / W, 0, span / W, FOOT / H])
    key.set(xlim=(0, span), ylim=(FOOT, 0))
    key.set_axis_off()
    put(key, 0, 12.65, "Mean share of visible characters (%)", 9.2, TITLE, True, max_width=162)
    put(key, 170, 12.65, "Log scale", 7.8, MUTED, True)
    a, b = 231, span - 111
    steps = np.geomspace(0.001, 100, 513)
    key.pcolormesh(
        np.linspace(a, b, 513),
        [5.55, 11.15],
        np.sqrt(steps[:-1] * steps[1:])[None, :],
        cmap=TEAL,
        norm=NORM,
        edgecolors="face",
        linewidth=0.36,
        antialiased=False,
    )
    for x, t in zip(np.linspace(a, b, 6), ("≤0.001", "0.01", "0.1", "1", "10", "100")):
        put(key, x, 17.95, t, 7.55, MUTED, True, ha="center")
    rect(key, span - 78, 8.5, 2.15, 8.25, GREEN)
    put(key, span - 71.0, 12.65, "Input language", 8.08, INK, True)


def panel(ax, i, profile, ph):
    lang, entries = profile
    numlang = len(LANGUAGES) + 1
    first = i % 3 == 0
    ax.set(xlim=(0, PW), ylim=(ph, 0))
    ax.set_axis_off()
    put(ax, 0, 6.45, "abcdef"[i], 11.55, TITLE, True)
    put(ax, 13, 6.45, lang, 11.55, TITLE, True)
    put(ax, PW - 0.2, 6.7, entries[0]["dataset"], 8.65, MUTED, True, ha="right")
    line(ax, 14.05, color="#AFC6C0", lw=0.52)
    left = -LABEL_W
    if first:
        put(ax, left, 6.7, "Input language", 9.3, TITLE, True)
        line(ax, 14.05, left, -6.0, color="#AFC6C0", lw=0.52)
        put(ax, left, 25.1, "Model", 8.3, TITLE, True)
        put(ax, left, 38, "Outputs (n)", 7.7, MUTED, True)
        put(ax, left, 47.6, "Bytes retained (%)", 8.1, INK, True, max_width=LABEL_W - 5)
    for j, meta in enumerate(entries):
        x = CW * (j + 0.5)
        put(ax, x, 21.48, meta["model_label"], 7.88, TITLE, True, "center", CW - 1.45)
        if meta["version"]:
            limit = CW if FONT == "DejaVu Sans" else CW - 1.0
            put(ax, x, 29.58, meta["version"], 6.72, MUTED, True, "center", limit)
        put(ax, x, 38, meta["n"], 7.70, MUTED, True, "center")
        put(ax, x, 47.6, f"{float(meta['bytes_retained_pct']):.1f}", 8.37, INK, True, "center")
    top = 55.5
    gap = 5.6
    end = ph - 14.45
    h = (end - top - gap) / len(CATEGORIES)
    assert h > 7.92, h
    start = left if first else 0
    line(ax, top - 2.0, start, PW, color="#AAC4BC", lw=0.55)
    line(ax, top + h * numlang + gap / 2, start, PW, color="#C0D4CD", lw=0.48)
    for j in range(1, 6):
        x = j * CW
        for y1, y2 in ((top, top + h * numlang), (top + h * numlang + gap, end)):
            ax.add_line(Line2D([x, x], [y1, y2], color="#E5EFEB", lw=0.24, zorder=0.7))
    for k, name in enumerate(CATEGORIES):
        y = top + h * k + (gap if k >= numlang else 0)
        ty = y + h * 0.5 + 0.24
        if first:
            put(ax, left, ty, LABELS.get(name, name), 8.06, INK, True, "left", LABEL_W - 5)
        if name == lang:
            rect(ax, -3.1, y + 0.22, 1.85, h - 0.44, GREEN)
        if k and k != numlang:
            line(ax, y, start, PW, color="#E8F0ED", lw=0.25)
        for j, entry in enumerate(entries):
            share = float(entry[name])
            x0 = j * CW
            if not share:
                continue
            face = TEAL(NORM(share))
            rect(ax, x0 + 0.23, y + 0.18, CW - 0.46, h - 0.36, face)
            tiny = share < 0.01
            text = "<0.01" if tiny else f"{share:.2f}"
            fg = "#435F58" if tiny else foreground(face)
            put(ax, x0 + CW / 2, ty, text, 7.58 if tiny else 8.4, fg, True, "center")
    line(ax, end + 1.5, start, PW, color="#AAC4BC", lw=0.55)
    if first:
        put(ax, left, ph - 6.6, "Assigned total (%)", 8.1, INK, True, max_width=LABEL_W - 5)
    for j, meta in enumerate(entries):
        put(ax, CW * (j + 0.5), ph - 6.6, f"{float(meta['assigned_pct']):.2f}", 8.37, INK, True, "center")
    line(ax, ph - 0.3, start, PW, color="#BACFC8", lw=0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=OUTPUT)
    p.add_argument("--out", type=Path, default=ROOT / "build/plots/appendix")
    args = p.parse_args()
    grouped = read_source(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    H = 195 / 25.4 * 72
    PH = (H - TOP - FOOT - DY) / 2
    fig, axes = plt.subplots(2, 3, figsize=(W / 72, H / 72), dpi=300)
    fig.subplots_adjust(
        left=(SIDE + LABEL_W) / W,
        right=1 - SIDE / W,
        top=1 - TOP / H,
        bottom=FOOT / H,
        wspace=DX / PW,
        hspace=DY / PH,
    )
    for i, ax in enumerate(axes.flat):
        panel(ax, i, grouped[i], PH)
    legend(fig, H)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=list(axes.flat),
        panel_ids=list("abcdef"),
        row_groups=[list("abc"), list("def")],
        column_groups=[list("ad"), list("be"), list("cf")],
        json_out=args.out / "figure-s1.alignment.json",
        require_panel_labels=True,
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(
        args.out / "figure-s1.pdf",
        metadata={"Title": "Language and notation in inner speech", "CreationDate": None},
    )
    fig.savefig(args.out / "figure-s1.svg", metadata={"Date": None})
    fig.savefig(args.out / "figure-s1.png", dpi=600)
    plt.close(fig)
    print(f"Rendered Figure S1 in {args.out}")


if __name__ == "__main__":
    main()
