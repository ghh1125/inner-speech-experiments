"""Render stand-alone panels a and b from the pooled per-mark frequency tables."""

import argparse
import os
import sys
import csv
from collections import Counter, defaultdict
from pathlib import Path
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from manuscript_palette import EDGES, FILLS, SYMBOL as SYMBOL_INK, model_color
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

# Display labels and real examples. Count membership comes from the item tables.
EMOJI = {
    "Objects & tools": ("Objects & tools", ["⚖️", "📅", "📉", "💰"]),
    "Flags": ("Flags", ["🇺🇸", "🇬🇧", "🇨🇳", "🇫🇷"]),
    "Warnings & checks": ("Warnings & checks", ["⚠️", "🚫", "✅", "❌"]),
    "Places & transport": ("Places & transport", ["🌍", "🏛️", "✈️", "🏠"]),
    "People & body": ("People & body parts", ["🗣️", "👤", "👥", "🧠"]),
    "Faces & gestures": ("Faces & gestures", ["😡", "😢", "🤝", "👍"]),
    "Hearts & comic symbols": ("Hearts & comic symbols", ["❤️", "💬", "💥", "💤"]),
    "Arrows, signs & shapes": ("Arrows, signs & shapes", ["➡️", "❓", "🔄", "🆚"]),
    "Nature & weather": ("Nature & weather", ["🐦", "🌊", "🔥", "⚡"]),
    "Sports & leisure": ("Sports & leisure", ["🏆", "🥇", "⚽", "🎭"]),
    "Food & dining": ("Food & dining", ["🍎", "☕", "🍽️", "🔪"]),
}
SYMBOL = {
    "Arrows": ("Arrows", ["→", "⇒", "↑", "=>"]),
    "Formatting, lists & code": ("Formatting, lists & code", ["**", "•", "1.", "##"]),
    "Comparisons & relations": ("Equality & comparison", ["=", ">", "≠", "≈"]),
    "Arithmetic & calculus": ("Arithmetic & calculus", ["+", "×", "−", "±"]),
    "Tilde, bar & ampersand": ("Tilde, bar & ampersand", ["~", "|", "&"]),
    "Currency & percentages": ("Currency & percentages", ["%", "$", "£", "€"]),
    "Logic & sets": ("Logic & sets", ["∈", "∧", "¬", "∀"]),
    "Other symbols": ("Other signs & units", ["♀", "♂", "✓", "°"]),
}
INK = "#203734"
MUTED = "#4d656d"
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "text.parse_math": False,
    }
)


def category_counts(path, labels):
    counts = defaultdict(Counter)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            category = row.get("broad_category") or row["category"]
            if category == "Expressions & gestures":
                subgroup = row["unicode_subgroup"]
                if subgroup in {"heart", "emotion"}:
                    category = "Hearts & comic symbols"
                elif "face" in subgroup or subgroup.startswith("hand") or subgroup == "person-gesture":
                    category = "Faces & gestures"
                else:
                    raise ValueError(f"Unknown expression subgroup: {subgroup}")
            counts[category][row["mark"]] += int(row["count"])
    if set(counts) != set(labels):
        raise ValueError(f"Unmapped categories in {path}")
    for category, (_, examples) in labels.items():
        for example in examples:
            if example.replace("\ufe0f", "") not in counts[category]:
                raise ValueError(f"{example} is absent from {category}")
    return {category: sum(items.values()) for category, items in counts.items()}


def emoji_font():
    apple = "/System/Library/Fonts/Apple Color Emoji.ttc"
    noto = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
    path = os.getenv("FIGURE_EMOJI_FONT", apple if Path(apple).is_file() else noto)
    size = os.getenv("FIGURE_EMOJI_SIZE", "109" if "NotoColorEmoji" in path else "160")
    try:
        return ImageFont.truetype(path, int(size))
    except OSError as exc:
        raise ValueError(
            f"Cannot open {path} at size {size}. Install a color emoji font or set "
            "FIGURE_EMOJI_FONT and FIGURE_EMOJI_SIZE. See plotting/README.md."
        ) from exc


def emoji_icons(labels):
    glyphs = [s for _, examples in labels.values() for s in examples]
    font = emoji_font()
    result = {}
    bitmap = None
    for glyph in glyphs:
        im = Image.new("RGBA", (400, 260))
        ImageDraw.Draw(im).text((0, 0), glyph, font=font, embedded_color=True)
        if im.getbbox() is None and font.path.endswith("Apple Color Emoji.ttc"):
            # Pillow builds without libraqm cannot shape pairs of regional indicators.
            # Read the same font's precomposed flag glyph in that case.
            if bitmap is None:
                from fontTools.ttLib import TTFont

                with TTFont(font.path, fontNumber=0, lazy=True) as tt:
                    strikes = tt["sbix"].strikes
                    bitmap = strikes[max(strikes)].glyphs
            key = "_".join(f"u{ord(ch):X}" for ch in glyph)
            if key in bitmap and bitmap[key].imageData:
                im = Image.open(BytesIO(bitmap[key].imageData)).convert("RGBA")
        if im.getbbox() is None:
            raise ValueError(f"No glyph available for {glyph}. Check FIGURE_EMOJI_FONT.")
        im = im.crop(im.getchannel("A").getbbox())
        im.thumbnail((108, 102), Image.Resampling.LANCZOS)
        tile = Image.new("RGBA", (112, 108))
        tile.alpha_composite(im, ((112 - im.width) // 2, (108 - im.height) // 2))
        result[glyph] = tile
    return result


def draw_panel(ax, letter, title, labels, counts, bar_color, icons=None):
    """Use matching title, column and scale positions on both 297 × 180 pt panels."""
    ax.set(xlim=(0, 297), ylim=(180, 0))
    ax.set_axis_off()
    left, right, x0, x1 = 5.7, 291.3, 109.1, 179.7
    marks = (222.7, 242.8, 262.9, 283)
    track, ink = ("#E3EFEA", EDGES[1]) if icons is not None else ("#EFEBF2", SYMBOL_INK)

    def text(x, y, value, size, color=INK, ha="left", **kwargs):
        ax.text(
            x,
            y,
            value,
            va="baseline",
            ha=ha,
            fontsize=size,
            fontweight="bold",
            color=color,
            zorder=5,
            **kwargs,
        )

    def line(xa, ya, xb, yb, color="#DEE9E5", width=0.3):
        ax.add_line(Line2D([xa, xb], [ya, yb], color=color, lw=width, zorder=1))

    text(left, 15.5, letter, 12.2)
    text(20.6, 15.5, title, 12)
    line(left, 21, right, 21, "#D2DCD7", 0.47)
    total = sum(counts.values())
    if not total:
        text(left, 43, "No occurrences in this run.", 9, MUTED)
        return
    maximum = next(p for p in (25, 50, 75, 100) if max(counts.values()) * 100 <= p * total)
    text(left, 31.5, "Category", 8.48)
    text(x0, 31.5, "Occurrence share", 8.25)
    text(sum(marks) / 4, 31.5, "Examples", 8.48, ha="center")
    line(left, 35.5, right, 35.5, "#B9CCC5", 0.46)
    for x, tick in ((x0, "0"), ((x0 + x1) / 2, f"{maximum / 2:g}"), (x1, f"{maximum}%")):
        text(x, 43.2, tick, 6.55, MUTED, "center")
        line(x, 45.2, x, 175.65)
    ordered = sorted(counts, key=counts.get, reverse=True)
    pitch = (176.3 - 45.6) / len(ordered)
    height = 6.55 if icons is not None else 7.65
    size = 8.34
    font = FontProperties(size=size, weight="bold")
    widest = max(TextToPath().get_text_width_height_descent(labels[k][0], font, False)[0] for k in ordered)
    size *= min(1, (x0 - left - 3) / widest)
    for i, category in enumerate(ordered):
        label, examples = labels[category]
        y = 45.6 + (i + 0.5) * pitch
        if i:
            line(left, y - pitch / 2, right, y - pitch / 2)
        text(left, y + 2.9, label, size)
        share = counts[category] / total * 100
        text(210.9, y + 3, f"{share:.1f}%", 8.65, ink, "right")
        for pct, color in ((maximum, track), (share, bar_color)):
            ax.add_patch(
                Rectangle(
                    (x0, y - height / 2),
                    (x1 - x0) * pct / maximum,
                    height,
                    facecolor=color,
                    edgecolor="none",
                    zorder=2,
                )
            )
        for x, mark in zip(marks, examples):
            if icons:
                zoom = (11.65 if i == 1 else 10.05) / icons[mark].width
                ax.add_artist(
                    AnnotationBbox(
                        OffsetImage(icons[mark], zoom=zoom),
                        (x, y),
                        frameon=False,
                        box_alignment=(0.5, 0.5),
                        pad=0,
                    )
                )
            else:
                compact = mark in ("=>", "##")
                ax.text(
                    x - 0.95 if compact else x,
                    y,
                    mark,
                    fontsize=10.4 if compact else 11,
                    color=INK,
                    ha="center",
                    va="center",
                    fontfamily="DejaVu Sans",
                    weight="bold",
                )


def save(fig, path):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=360, facecolor="white")


def render(data, out):
    panels = [
        (
            "a",
            "Emoji categories",
            EMOJI,
            category_counts(data / "emoji-items.csv", EMOJI),
            FILLS[1],
            emoji_icons(EMOJI),
        ),
        (
            "b",
            "Symbol categories",
            SYMBOL,
            category_counts(data / "symbol-items.csv", SYMBOL),
            model_color("MiniMax")[0],
            None,
        ),
    ]
    save_panels(panels, out)


def save_panels(panels, out):
    out.mkdir(parents=True, exist_ok=True)
    for settings, filename in zip(panels, ["a-emoji-categories", "b-symbol-categories"]):
        fig = plt.figure(figsize=(297 / 72, 180 / 72))
        draw_panel(fig.add_axes([0, 0, 1, 1]), *settings)
        save(fig, out / filename)
        plt.close(fig)
    with (out / "category-shares.csv").open("w", encoding="utf-8-sig", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(("panel", "category", "occurrences", "share_pct"))
        for letter, _, labels, counts, _, _ in panels:
            for name in sorted(counts, key=counts.get, reverse=True):
                writer.writerow(
                    (
                        letter,
                        labels[name][0],
                        counts[name],
                        round(100 * counts[name] / sum(counts.values()), 4),
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.data, args.output)
