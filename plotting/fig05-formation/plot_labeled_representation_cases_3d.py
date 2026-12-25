"""Orthographic before/after views of word and emoji representations."""
from functools import lru_cache
from pathlib import Path
import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plot_representation_cases_3d import INK, MUTED, OUT, SYMBOLS, coordinates

COLORS = ("#2E788F", "#B45D40", "#AB7B1C", "#76589A", "#147661", "#865F4B", "#A53D66", "#6C8833")

TITLE_SIZE = 15.5
GROUP_SIZE = 13
STAGE_SIZE = 11.5
LABEL_SIZE = 10.5
CHINESE = FontProperties(fname=os.getenv("FIGURE_CJK_FONT", "/System/Library/Fonts/STHeiti Medium.ttc"), size=LABEL_SIZE)

def common_view():
    """Use the same oblique camera in all panels with the PC3 axis upright."""
    azimuth, elevation = np.deg2rad((60, 30))
    sight = np.array([np.cos(elevation)*np.cos(azimuth),
                      np.cos(elevation)*np.sin(azimuth), np.sin(elevation)])
    vertical = np.array([0., 0., 1.])
    right = np.cross(sight, vertical)
    up = vertical - sight * sight[2]
    right /= np.linalg.norm(right)
    up /= np.linalg.norm(up)
    return np.stack((right, up)), sight


def emoji_font():
    path = os.getenv("FIGURE_EMOJI_FONT", "/System/Library/Fonts/Apple Color Emoji.ttc")
    size = os.getenv("FIGURE_EMOJI_SIZE", "109" if "NotoColorEmoji" in path else "160")
    try:
        return ImageFont.truetype(path, int(size))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot open {path} at size {size}. Set FIGURE_EMOJI_FONT and FIGURE_EMOJI_SIZE.") from exc


def check_fonts():
    from matplotlib.ft2font import FT2Font

    try:
        font = FT2Font(CHINESE.get_file())
        if not font.get_char_index(ord("中")):
            raise ValueError("No Chinese glyphs")
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Set FIGURE_CJK_FONT to a Chinese font. Cannot use {CHINESE.get_file()}.") from exc
    emoji_font()


@lru_cache(maxsize=8)
def emoji_image(glyph):
    font = emoji_font()
    im = Image.new("RGBA", (195, 195))
    ImageDraw.Draw(im).text((8, 8), glyph, font=font, embedded_color=True)
    return np.asarray(im.crop(im.getbbox()).resize((96, 96), Image.Resampling.LANCZOS))


def label_positions(y):
    order = np.argsort(y, kind="stable")
    locs = np.linspace(-1, 1, len(y)) * 68
    locs += np.clip(np.mean(y), 92, 107)
    result = np.empty_like(locs)
    result[order] = locs
    return result


def spatial_frame(ax, low, high, project, sight):
    """Draw the two far walls and floor in the same 3-D basis as the points."""
    far = np.where(sight > 0, low, high)
    for fixed, (value, face) in enumerate(zip(far, ["#D7E5EE", "#EDF3F7", "#CEDFE8"])):
        u, v = [dim for dim in range(3) if dim != fixed]
        def point(a, b):
            xyz = low.copy()
            xyz[fixed], xyz[u], xyz[v] = value, a, b
            return xyz
        vertices = [point(low[u],low[v]), point(high[u],low[v]),
                    point(high[u],high[v]), point(low[u],high[v])]
        ax.add_patch(Polygon(project(vertices), facecolor=face, edgecolor="#879DAA",
                             linewidth=.85, zorder=-3))
        for t in (1/3, 2/3):
            a = low[u] + t*(high[u]-low[u])
            b = low[v] + t*(high[v]-low[v])
            for ends in ((point(a,low[v]), point(a,high[v])),
                         (point(low[u],b), point(high[u],b))):
                ax.plot(*project(ends).T, color="#FFFFFF", lw=.7, alpha=.94, zorder=-2)

    a, b, c = low
    x, y, z = high
    # Trace the two front floor edges. The open top keeps the data visible.
    front = np.array([x, y, c])
    for edge in ((a, y, c), (x, b, c)):
        ax.plot(*project([edge, front]).T, color="#698390", lw=1.3, zorder=-1)
    for tag, location, delta in [
        ("PC1", ((a+x)/2, y, c), (-10, -33)),
        ("PC2", (x, .72*y+.28*b, c), (19, -30)),
        ("PC3", (a, b, z), (-22, 9))]:
        xy = project(location) + np.array(delta)
        ax.text(*xy, tag, ha="center", va="center", color="#4B626E",
                fontsize=8.5, weight="bold", zorder=1)


def cell(ax, xyz, forms, concepts, means, ci, si, frame):
    ax.set(xlim=(0, 440), ylim=(0, 210), aspect="equal")
    ax.axis("off")
    title = ("Before training", ("After 800M training tokens", "After 80M training tokens")[ci])[si]
    ax.text(0, 1.014, title, transform=ax.transAxes, va="baseline", ha="left",
            fontsize=STAGE_SIZE, weight="bold", color=INK)
    ax.text(1, 1.014, f"Mean distance  {means[si]:.3f}", transform=ax.transAxes,
            va="baseline", ha="right", fontsize=LABEL_SIZE, color=MUTED)
    ax.plot([0, 439], [208, 208], lw=.65, color="#D0DCDE", zorder=0)
    spatial_frame(ax, *frame)
    low, _, project, sight = frame
    pos = project(xyz)
    floor = xyz.copy()
    floor[:,:,2] = low[2]
    footprints = project(floor)
    for point, foot in zip(pos.reshape(-1,2), footprints.reshape(-1,2)):
        ax.plot([point[0],foot[0]], [point[1],foot[1]], color="#758F9C",
                lw=.55, alpha=.53, zorder=.2)
    ax.scatter(*footprints.reshape(-1,2).T, s=7, facecolor="#839EA9",
               edgecolors="none", alpha=.6, zorder=0)
    for k, color in enumerate(COLORS):
        ax.plot(*pos[:, k].T, color=color, lw=2.25, alpha=.91, solid_capstyle="round", zorder=2)
    for i, form in enumerate(forms):
        left = (i == 0) if ci == 0 else (i == 1)
        rail = 88 if left else 353
        direction = -1 if left else 1
        text_gap = 7
        yy = label_positions(pos[i, :, 1])
        for k, (x, y) in enumerate(pos[i]):
            col = COLORS[k]
            glyph = concepts[k]["forms"][form]
            ax.plot([x, rail - direction*4, rail], [y, yy[k], yy[k]], color=col,
                    lw=.85, linestyle=(0,(1.8, 1.5)), alpha=.9, zorder=1)
            ax.scatter([x], [y], marker=SYMBOLS[form], color=col, s=46,
                       edgecolors="white", linewidths=.7, zorder=4+float(xyz[i,k]@sight))
            if form == "form":
                artist = AnnotationBbox(OffsetImage(emoji_image(glyph), zoom=.144),
                                        (rail + direction*13, yy[k]), frameon=False,
                                        box_alignment=(.5, .5), pad=0)
                artist.set_gid(f"emoji-{concepts[k]['id']}-{si}")
                ax.add_artist(artist)
            else:
                options = {"fontproperties":CHINESE} if form == "zh" else {"fontsize":LABEL_SIZE, "weight":"bold"}
                ax.text(rail + direction*text_gap, yy[k], glyph,
                        color=np.asarray(colors.to_rgb(col))*.77,
                        ha="right" if left else "left", va="center", **options)


def render(concepts, panels, output=OUT):
    plt.rcParams.update({"font.family":"Arial", "text.color":INK, "pdf.fonttype":42,
                         "svg.fonttype":"path"})
    fig, axes = plt.subplots(2,2,figsize=(9.3,5.15),gridspec_kw={
        "left":.027, "right":.985, "top":.812, "bottom":.016, "hspace":.237, "wspace":.025})
    fig.text(.026,.966,"c",weight="bold",fontsize=TITLE_SIZE,va="center")
    fig.text(.073,.966,"Cross-lingual and word–emoji representation spaces before and after pretraining",
             weight="bold",fontsize=TITLE_SIZE,va="center")
    handles = [Line2D([],[],color="#435B62",marker=SYMBOLS[f],linestyle="",ms=6,label=t)
               for f,t in (("en","English"),("zh","Chinese"),("form","Emoji"))]
    handles.append(Line2D([],[],color="#617880",lw=2,label="Same meaning"))
    fig.legend(handles=handles,frameon=False,ncol=4,loc="center left",bbox_to_anchor=(.022,.917),
               handlelength=1.4,handletextpad=.33,columnspacing=1.3,fontsize=LABEL_SIZE)

    all_points = np.concatenate([p[0].reshape(-1,3) for p in panels])
    low = np.floor(all_points.min(0)*20)/20
    high = np.ceil(all_points.max(0)*20)/20
    camera, sight = common_view()
    corners = np.array(np.meshgrid(*zip(low,high))).reshape(3,-1).T @ camera.T
    centre = (corners.max(0)+corners.min(0))/2
    scale = np.min(np.array([245,167])/np.ptp(corners,axis=0))
    def project(xyz):
        return (np.asarray(xyz) @ camera.T - centre)*scale + [219,104]
    frame = low, high, project, sight
    for g, (xyz, forms, means) in enumerate(panels):
        row_y = (.869,.43)[g]
        fig.text(.026,row_y,("c.1","c.2")[g],fontsize=GROUP_SIZE,weight="bold",va="center")
        fig.text(.073,row_y,("Multilingual training  ·  English and Chinese words",
                             "Symbol and emoji training  ·  Chinese words and emoji")[g],
                 fontsize=GROUP_SIZE,weight="bold",va="center")
        for stage in range(2):
            cell(axes[g, stage], xyz[stage], forms, concepts, means, g, stage, frame)
    fig.canvas.draw()
    qa = Path(__file__).resolve().parents[1]/"support"
    if qa.is_dir():
        sys.path.insert(0, str(qa))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=output/"alignment.json")
    stem = output/"representation-cases-3d-labeled"
    for ext in ("pdf","svg","png"):
        fig.savefig(stem.with_suffix("."+ext),dpi=350)
    fig.savefig(output/"preview.png",dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    render(*coordinates())
