"""Figure 2c: matched English and input-language shares on opposite sides of zero."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager as fm
from matplotlib.textpath import TextToPath
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from manuscript_palette import model_color

LANGUAGES = ("English", "Chinese", "Japanese", "Spanish", "Arabic", "French")
MODEL_COLORS = {
    "Gemini": "#B6904F",
    "GPT": "#526279",
    "DeepSeek": "#46788F",
    "Qwen": "#C7805E",
    "GLM": "#86A68D",
    "MiniMax": "#9C88AE",
    "Hunyuan": "#167367",
    "Doubao": "#B37389",
}
WARM_COLORS = {
    "Gemini": "#CFA466",
    "GPT": "#837E86",
    "DeepSeek": "#77949B",
    "Qwen": "#D88F6D",
    "GLM": "#A4B28F",
    "MiniMax": "#B098AD",
    "Hunyuan": "#508D7B",
    "Doubao": "#C5878D",
}
LIGHT_WARM_COLORS = {
    "Gemini": "#EAC68A",
    "GPT": "#C5B8BB",
    "DeepSeek": "#A6CAD0",
    "Qwen": "#F3B596",
    "GLM": "#C5D6A8",
    "MiniMax": "#D6BEDD",
    "Hunyuan": "#8CC9B2",
    "Doubao": "#E8B0BC",
}
ENGLISH = "English in the output"
RETAINED = "Input language in the output"
INK = "#203331"
MUTED = "#435B56"
STEM = "Fig2-c-mirrored-language-shares"


def draw(source, dest, palette_name="fig4d"):
    values = {}
    counts = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["metric"] not in (ENGLISH, RETAINED):
                continue
            pair = (row["input_language"], row["model_family"])
            key = (*pair, row["metric"])
            value = float(row["mean_document_share_pct"])
            assert key not in values and 0 <= value <= 100
            values[key] = value
            assert counts.setdefault(pair, int(row["valid_outputs"])) == int(row["valid_outputs"])
    assert len(values) == 72 and len(counts) == 36 and sum(counts.values()) == 7097
    render(values, counts, dest, palette_name)


def render(values, counts, dest, palette_name="fig4d", *, fresh=False):
    assert all(
        values[lang, model, ENGLISH] == values[lang, model, RETAINED]
        for lang, model in counts
        if lang == "English"
    )

    palettes = {
        "original": {model: np.array(to_rgb(color)) * 0.84 + 0.16 for model, color in MODEL_COLORS.items()},
        "warm": WARM_COLORS,
        "light-warm": LIGHT_WARM_COLORS,
        "fig4d": {model: model_color(model)[0] for model in MODEL_COLORS},
    }
    palette = palettes[palette_name]
    if fresh:
        selected = {family for _, family in counts}
        palette = {m: color for m, color in palette.items() if m in selected}
    stem = STEM if palette_name == "original" else f"{STEM}-{palette_name}"
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "text.color": INK,
            "font.weight": "bold",
            "svg.fonttype": "none",
        }
    )
    saved = []
    data = {}
    for lang in LANGUAGES:
        data[lang] = {}
        for model in palette:
            if (lang, model) not in counts:
                continue
            a, b = values[lang, model, ENGLISH], values[lang, model, RETAINED]
            n = counts[lang, model]
            data[lang][model] = (a, b, n)
            saved.append(
                dict(
                    input_language=lang,
                    model_family=model,
                    valid_outputs=n,
                    english_character_share_pct=a,
                    input_language_character_share_pct=b,
                )
            )
        if not fresh and len(data[lang]) != 6:
            raise ValueError("Expected six measured model families for each input language")
    if fresh:
        data = {lang: group for lang, group in data.items() if group}
    fig = draw_groups(data, palette, sum(counts.values()), len(counts), fresh=fresh)
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{stem}.pdf", facecolor="white", transparent=False)
    fig.savefig(dest / f"{stem}.svg", facecolor="white")
    png = dest / f"{stem}.png"
    fig.savefig(png, dpi=500, facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(png) as im:
        opaque = im.convert("RGB")
    opaque.save(png, dpi=(500, 500))
    with (dest / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=saved[0])
        writer.writeheader()
        writer.writerows(saved)


tool = TextToPath()


def measure(t, s, f=None, weight="bold"):
    return tool.get_text_width_height_descent(t, fm.FontProperties(family=f, size=s, weight=weight), False)[0]


TITLE = "#1F2D2D"


def draw_groups(data, colors, total, pairs, *, fresh=False):
    W, H, pitch0, gap, bw, angle = 665, 298, 17.95, 10.05, 9.60, 90
    font = None
    ns = min(8.42, 8.42 * 16.46 / measure("88.8", 8.42))
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=320)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()

    def txt(x, y, t, s, color=INK, ha="left", va="baseline", f=None, weight="bold", **kw):
        return ax.text(
            x,
            y,
            t,
            fontsize=s,
            fontfamily=f,
            fontweight=weight,
            ha=ha,
            va=va,
            color=color,
            clip_on=False,
            zorder=6,
            **kw,
        )

    def line(x0, y0, x1, y1, co, lw=0.4, z=1):
        ax.add_line(Line2D([x0, x1], [y0, y1], color=co, lw=lw, solid_capstyle="butt", zorder=z))

    def box(x0, y0, w, h, fill, z):
        ax.add_patch(Rectangle((x0, y0), w, h, edgecolor="none", facecolor=fill, lw=0, zorder=z))

    # Match the typography, title rule and flat fills of the adjacent panels.
    x0, x1 = 47.5, W - 6.3
    top, base = 53.0, H - (43.2 if fresh else 37.2)
    middle = (top + base) / 2
    scale = (base - top) / 200.0
    txt(5.7, 15.5, "c", 12.9, TITLE)
    txt(22.2, 15.5, "Language preference in inner speech", 12.8, TITLE)
    line(5.7, 21.0, x1, 21.0, "#D2DCD7", 0.47)
    legend_size = min(8.8, 8.8 * 320 / sum(measure(m, 8.8) for m in colors))
    lx = 6.2
    for model, col in colors.items():
        box(lx, 30.8, 6.65, 5.95, col, 3)
        txt(lx + 9.3, 36.47, model, legend_size)
        lx += 9.3 + measure(model, legend_size) + 10.2
    summary = f"{total:,} output{'s' if total != 1 else ''}  ·  {pairs} model–language pair{'s' if pairs != 1 else ''}"
    txt(x1, 36.47, summary, 8.16, MUTED, "right", weight="normal")

    for i, t in enumerate(["English\ncharacter share (%)", "Input-language\ncharacter share (%)"]):
        txt(
            15.4,
            top + (i + 0.5) * (base - top) / 2,
            t,
            8.82,
            INK,
            "center",
            "center",
            rotation=angle,
            rotation_mode="anchor",
            linespacing=1.06,
            multialignment="center",
        )
    first = 6 * pitch0 + gap
    widths = [first] + [(x1 - x0 - first) / 5] * 5
    if fresh:
        widths = [(x1 - x0) / len(data)] * len(data)
        ns = min(ns, 7.1)
    start = [x0 + sum(widths[:g]) for g in range(len(data))]
    bar = bw
    for g in range(1, len(data), 2):
        box(start[g], top, widths[g], base - top, "#F6F9F7", 0)
    for tick in [100, 50, 0, -50, -100]:
        yy = middle - tick * scale
        txt(x0 - 3.2, yy + 2.84, str(abs(tick)), 8.89, MUTED, "right")
        if not tick:
            line(x0, yy, x1, yy, "#3F5754", 0.78, 4)
        elif abs(tick) == 100:
            line(x0, yy, x1, yy, "#D6E4DD", 0.47)
    values = []
    for g, (lan, d) in enumerate(data.items()):
        center = start[g] + widths[g] / 2
        step = (widths[g] - gap) / len(d)
        txt(center, base + (19 if fresh else 14), lan, 9.45, ha="center")
        for j, (model, (a, b, n)) in enumerate(d.items()):
            x = center + (j - (len(d) - 1) / 2) * step
            for sign, v in [(1, a), (-1, b)]:
                y = middle - sign * v * scale
                box(x - bar * 0.5, min(y, middle), bar, v * scale, colors[model], 2)
                if not fresh and lan == "Japanese" and model == "Qwen" and sign == -1 and v < 0.1:
                    continue  # Keep this measured bar without its callout.
                else:
                    label = "<0.1" if fresh and 0 < v < 0.1 else f"{v:.1f}".rstrip("0").rstrip(".")
                    values.append(
                        dict(
                            sign=sign,
                            x=x,
                            y=y,
                            label=label,
                            group=g,
                            model=model,
                            w=measure(label, ns, font),
                            dy=0,
                            dx=0,
                            v=v,
                        )
                    )
    txt((x0 + x1) / 2, H - 9.3, "Input language", 9.65, ha="center")
    if fresh:
        # The label offsets below are tuned to the manuscript and its specific values.
        for point in values:
            y = point["y"] + (-2.6 if point["sign"] == 1 else 2.6 + ns * 0.72)
            txt(point["x"], y, point["label"], ns, INK, "center")
        return fig
    d0 = data["English"]
    for sign in [1, -1]:
        pts = [v for v in values if v["sign"] == sign]
        # Place numbers next to bar tips. Give close pairs extra lateral separation.
        for a in pts:
            g, m = a["group"], a["model"]
            step = (widths[g] - gap) / 6
            extra = max(0, measure("88.8", ns, font) + 2.6 - step)
            if g == 0:
                # Closely spaced values share a baseline within each cluster.
                a["dx"] = {
                    "Gemini": 0,
                    "GPT": -1.56,
                    "DeepSeek": 0.9,
                    "Qwen": -(extra + 0.7) * 0.65,
                    "GLM": (extra + 0.7) * 0.35,
                    "MiniMax": (extra + 0.7) * 1.35,
                }[m]
                if m in ("GPT", "DeepSeek"):
                    a["dy"] = (d0["DeepSeek"][0] - a["v"]) * scale + 0.32
                if m in ("Qwen", "GLM", "MiniMax"):
                    a["dy"] = (d0["MiniMax"][0] - a["v"]) * scale
            if g == 1 and sign == 1 and m in ("GLM", "MiniMax", "Doubao"):
                a["dx"] = {"GLM": -0.48, "MiniMax": 0, "Doubao": 0.48}[m]
                a["dy"] = (data["Chinese"]["GLM"][0] - a["v"]) * scale
            if g == 1 and sign == -1:
                a["dx"] = {"GLM": -0.70, "Doubao": 0.70}.get(m, 0)
            if g == 2:
                if sign == 1:
                    a["dx"] = {"GLM": -0.05, "MiniMax": 0.35, "Doubao": 0.50}.get(m, 0)
                    if m == "MiniMax":
                        a["dy"] = max(0, ns * 1.04 - scale * (a["v"] - data["Japanese"]["GLM"][0]))
                else:
                    a["dx"] = {"GLM": -extra * 0.88, "MiniMax": extra * 0.08}.get(m, 0)
                    if m == "MiniMax":
                        a["dy"] = (data["Japanese"]["GLM"][1] - a["v"]) * scale
            if g == 3:
                if sign == 1:
                    a["dx"] = {"GLM": -2.09, "MiniMax": 0.16}.get(m, 0)
                    if m == "GLM":
                        a["dy"] = (data["Spanish"]["MiniMax"][0] - a["v"]) * scale
                else:
                    a["dx"] = {"GLM": -0.76, "MiniMax": 0.53}.get(m, 0)
                    if m == "GLM":
                        a["dy"] = max(0, ns * 1.03 - scale * (a["v"] - data["Spanish"]["MiniMax"][1]))
            if g == 4 and sign == 1:
                a["dx"] = {"DeepSeek": -0.57, "Qwen": 0.57}.get(m, 0)
                if m == "Qwen":
                    a["dy"] = max(0, ns * 1.04 - scale * (a["v"] - data["Arabic"]["DeepSeek"][0]))
            if g == 4 and sign == -1 and m == "GLM":
                a["dx"] = -0.75
            if g == 5:
                if sign == 1:
                    a["dx"] = {"DeepSeek": -extra * 0.5, "Qwen": extra * 0.5}.get(m, 0)
                    if m == "DeepSeek":
                        a["dy"] = (data["French"]["Qwen"][0] - a["v"]) * scale
                else:
                    a["dx"] = {"GLM": -0.52, "MiniMax": 0.65}.get(m, 0)
                    if m == "MiniMax":
                        a["dy"] = max(0, ns * 1.03 - scale * (a["v"] - data["French"]["GLM"][1]))
            x, y = a["x"], a["y"]
            q = y - sign * (2.94 + a["dy"])
            txt(
                x + a["dx"],
                q + (0.0 if sign == 1 else ns * 0.72),
                a["label"],
                ns,
                INK,
                "center",
                "baseline",
                font,
            )
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    style = p.add_mutually_exclusive_group()
    style.add_argument("--warm", dest="palette", action="store_const", const="warm")
    style.add_argument("--light-warm", dest="palette", action="store_const", const="light-warm")
    style.add_argument("--fig4d", dest="palette", action="store_const", const="fig4d")
    p.set_defaults(palette="fig4d")
    args = p.parse_args()
    draw(args.source, args.dest, args.palette)
