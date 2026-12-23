"""Render Figure 2d from the original model-level weighted shares."""
import argparse
import csv
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

TITLE = "Symbol and emoji use in model inner speech"
INK = "#203331"
SYMBOL = "#71568D"
EMOJI = "#075B50"


def render(source, dest):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    models = [r["model"] for r in rows]
    assert models == ["Gemini", "GPT", "DeepSeek", "Qwen", "GLM", "MiniMax", "Hunyuan", "Doubao"]
    assert sum(int(r["outputs"]) for r in rows) == 7097
    draw(rows, dest)


def draw(rows, dest):
    models = [r["model"] for r in rows]
    step = max(1, ceil(max(float(r[k]) for r in rows for k in ("symbols_pct", "emoji_pct")) / 4))
    ticks = range(0, 4 * step + 1, step)

    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                         "pdf.fonttype":42,"font.size":8.2,"text.color":INK,"xtick.color":INK,"ytick.color":INK})
    fig, ax = plt.subplots(figsize=(7.65,2.05))
    fig.subplots_adjust(left=.040,right=.986,bottom=.137,top=.775)
    fig.text(.011,.942,"d",weight="bold",size=12.5,va="center")
    fig.text(.042,.942,TITLE,weight="bold",size=11.5,va="center")
    fig.add_artist(Line2D([.011,.988],[.867,.867],transform=fig.transFigure,color="#DCE5E0",lw=.66))
    fig.text(.012,.817,"Mean share of visible characters (%)",size=8,weight="semibold",va="center")
    symbol_style = dict(marker="o",ms=4.3,mfc=SYMBOL,mec="white",mew=.55)
    emoji_style = dict(marker="D",ms=4.15,mfc="white",mec=EMOJI,mew=.88)
    handles = [Line2D([],[],ls="none",**style) for style in (symbol_style,emoji_style)]
    fig.legend(handles,["Symbols","Emoji"],loc="center right",bbox_to_anchor=(.987,.941),
               frameon=False,ncol=2,handlelength=.9,handletextpad=.36,columnspacing=1.1,
               prop={"weight":"semibold","size":8.0},borderaxespad=0)
    ax.set_xlim(-.54,len(models) - .45)
    ax.set_ylim(-.075 * step,4.18 * step)
    ax.set_yticks(ticks)
    ax.set_xticks(range(len(models)),models,fontsize=8.3,fontweight="bold")
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    ax.hlines(0,-.54,len(models) - .45,color="#9EB2A9",lw=.65,zorder=1)
    ax.vlines(-.54,0,4.10 * step,color="#B0C2B9",lw=.55,zorder=1)
    labels = []
    for i,r in enumerate(rows):
        symbol,emoji = float(r["symbols_pct"]),float(r["emoji_pct"])
        ax.vlines(i,min(symbol,emoji),max(symbol,emoji),color="#819F94",lw=.9,zorder=2)
        ax.plot(i,symbol,ls="none",clip_on=False,**symbol_style,zorder=4)
        ax.plot(i,emoji,ls="none",clip_on=False,**emoji_style,zorder=4)
        # Values below 0.2% sit just above their markers, clear of the x-axis.
        sym_dy = -1 if r["model"]=="Qwen" else 0
        emoji_dy = 5 if emoji<.2 else (2 if r["model"]=="Qwen" else 0)
        for value,dx,dy,align,color in ((symbol,-4.3,sym_dy,"right",SYMBOL),(emoji,4.8,emoji_dy,"left",EMOJI)):
            labels.append(ax.annotate(f"{value:.2f}",(i,value),xytext=(dx,dy),textcoords="offset points",
                                      va="center",ha=align,fontsize=7.8,fontweight="semibold",color=color,zorder=5))
    # Break the light 1% guides around the labels rather than running them through the digits.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bounds = [t.get_window_extent(fig.canvas.get_renderer()).expanded(1.13,1.10).transformed(inv) for t in labels]
    for y in ticks[1:]:
        left,right = ax.get_xlim()
        for box in sorted((b for b in bounds if b.y0 <= y <= b.y1), key=lambda b:b.x0):
            if box.x0 > left:
                ax.hlines(y,left,box.x0,color="#E1EAE5",lw=.5,zorder=0)
            left = max(left,box.x1)
        if left < right:
            ax.hlines(y,left,right,color="#E1EAE5",lw=.5,zorder=0)
    dest.mkdir(parents=True,exist_ok=True)
    name="Fig2-d-symbol-emoji-compact"
    fig.savefig(dest/f"{name}.pdf",facecolor="white",transparent=False)
    png = dest/f"{name}.png"
    fig.savefig(png,dpi=600,facecolor="white",transparent=False)
    plt.close(fig)
    with Image.open(png) as im:
        opaque=im.convert("RGB")
    opaque.save(png,dpi=(600,600))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    render(args.source,args.dest)
