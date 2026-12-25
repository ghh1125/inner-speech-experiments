"""Single matched-team comparison. Bars show team accuracy and lines show final team input."""
from pathlib import Path
import csv
import json

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pymupdf
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import EDGES, FILLS
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "plotting/support"))
from audit_panel_alignment import require_matplotlib_panel_alignment

OUT = REPO / "build/plots/fig03d"
DATA = REPO / "results/fig03-utility/hiddenbench/summary.csv"
STEM = "Fig3-d-HiddenBench-compact"
W, H = 89 * 72 / 25.4, 216.0
TITLE = "#1f2d2d"
INK, MUTED, GRID, AXIS, RULE = "#203734", "#4d6361", "#d9e4e0", "#91aaa3", "#d8ddda"
ARMS = {
    "NL": ("Natural language (NL)", FILLS[0], EDGES[0], (0,(3.20,2.94)), "o", 3.66, -1),
    "IS": ("Inner speech (IS)", FILLS[1], EDGES[1], "solid", "D", 2.86, 1),
}
SIZES = (4, 8, 16, 32, 64)
TICKS = np.array([3000., 10000., 20000., 100000., 200000., 1000000., 1500000.])
KNOTS = np.array([0., 20000., 200000., 2000000.])
LEVELS = np.arange(4, dtype=float)
def mapped(v, src, dst):
    assert np.all(np.diff(src)>0) and np.all(np.diff(dst)>0)
    v = np.asanyarray(v)
    j = np.clip(np.searchsorted(src, v, side="right")-1, 0, len(src)-2)
    return dst[j]+(v-src[j])*(dst[j+1]-dst[j])/(src[j+1]-src[j])
def forward(v):
    return mapped(v,KNOTS,LEVELS)
def inverse(v):
    return mapped(v,LEVELS,KNOTS)

def model_label(rows):
    """Keep the run's display name even when the deployment configuration changes."""
    identities = {(r["model"], r.get("model_alias"), r.get("model_name")) for r in rows}
    if len(identities) != 1:
        raise ValueError("Expected one consistent HiddenBench model across all arms and sizes")
    deployment, alias, name = identities.pop()
    if not deployment:
        raise ValueError("Missing HiddenBench deployment ID")
    if alias is not None or name is not None:
        if alias != "qwen" or not name or not name.strip():
            raise ValueError("Expected the configured Qwen route and display name for Figure 3d")
        return name
    # Published and older summaries predate the two model metadata columns.
    config = json.loads((REPO / "src/config/models.json").read_text(encoding="utf-8"))
    qwen = config["models"]["qwen"]
    return qwen["name"] if deployment == qwen["id"] else deployment


def get_data(source):
    with source.open(newline="", encoding="utf-8") as file:
        rows=list(csv.DictReader(file))
    assert len(rows)==10
    label = model_label(rows)
    acc,totals={},{}
    for arm in ARMS:
        sub=sorted((r for r in rows if r["condition"]==arm),key=lambda r:int(r["agents"]))
        assert [int(r["agents"]) for r in sub] == list(SIZES)
        assert all((r["dataset"],r["paired_tasks"])==("HiddenBench","58") for r in sub)
        acc[arm]=np.array([float(r["team_accuracy_pct"]) for r in sub])
        np.testing.assert_allclose(acc[arm],[100*int(r["team_correct"])/58 for r in sub],atol=1e-10)
        totals[arm]=np.array([float(r["mean_final_input_tokens_per_team"]) for r in sub])
        assert np.all((acc[arm] >= 0) & (acc[arm] <= 100))
        assert np.all(np.isfinite(totals[arm]) & (totals[arm] > 0))
        if source == DATA:
            assert np.all(acc[arm] <= 25)
            assert np.all((TICKS[0] < totals[arm]) & (totals[arm] < TICKS[-1]))
        np.testing.assert_allclose(inverse(forward(totals[arm])),totals[arm],rtol=1e-12)
    return acc,totals,label

def marker(arm):
    _,_,color,_,shape,ms,_=ARMS[arm]
    return dict(linestyle="none",marker=shape,markersize=ms,markeredgecolor=color if arm=="NL" else "white",
                markerfacecolor="white" if arm=="NL" else color,markeredgewidth=.78 if arm=="NL" else .36)

def header(fig, model_name):
    def txt(x,y,t,s,*,weight="bold",color=INK,align="left",family="DejaVu Sans",va="center"):
        return fig.text(x/W,1-y/H,t,ha=align,va=va,fontsize=s,fontweight=weight,color=color,family=family)
    txt(5.75,13.25,"d",10.05,color=TITLE,family="Arial",va="baseline")
    txt(18.4,13.25,"Same-model agent scaling on HiddenBench",9.85,color=TITLE,family="Arial",va="baseline")
    fig.add_artist(Line2D([5.75/W,1-5.75/W],[1-18.7/H]*2,lw=.56,color=RULE,transform=fig.transFigure))
    txt(7.2,27.3,model_name,8.25)
    txt(W-7.2,27.6,"58 paired tasks per team size",6.25,weight="medium",color=MUTED,align="right")
    by,ly=39.4,50.0
    txt(7.2,by,"Bars",6.45)
    txt(7.2,ly,"Lines",6.45)
    txt(28.2,by,"(left axis)",6.15,weight="medium",color=MUTED)
    txt(28.2,ly,"(right axis)",6.15,weight="medium",color=MUTED)
    for arm,cx in zip(ARMS,(73.7,174.4)):
        name,fill,edge,ls,_,_,_=ARMS[arm]
        fig.add_artist(Rectangle(((cx-4.7)/W,1-(by+2.28)/H),9.4/W,4.56/H,facecolor=fill,edgecolor=edge,
                                 linewidth=.5,transform=fig.transFigure))
        fig.add_artist(Line2D([(cx-8)/W,(cx+8)/W],[1-ly/H]*2,color=edge,ls=ls,lw=1.08,transform=fig.transFigure))
        fig.add_artist(Line2D([cx/W],[1-ly/H],transform=fig.transFigure,**marker(arm)))
        for y in [by,ly]:
            txt(cx+10.9,y,name,6.02)

def draw(source=DATA, output=OUT):
    qa = output / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial","Helvetica"],
        "font.size":6.5, "font.weight":"bold","axes.labelweight":"bold","axes.labelcolor":INK,
        "text.color":INK,"axes.linewidth":.55,"pdf.fonttype":42,"svg.fonttype":"none",
        "figure.facecolor":"white","savefig.facecolor":"white","savefig.transparent":False,
        "axes.facecolor":"white","lines.solid_capstyle":"round","svg.hashsalt":"hiddenbench-d"})
    acc,totals,model_name=get_data(source)
    fig=plt.figure(figsize=(3.503937008,H/72),dpi=300)
    header(fig, model_name)
    x=np.arange(len(SIZES),dtype=float)
    left,right,top,bottom=28.0,41.5,61.6,24.7
    ax=fig.add_axes([left/W,bottom/H,(W-left-right)/W,(H-bottom-top)/H])
    ax2=ax.twinx()
    ax2.patch.set_visible(False)
    ax.set_xlim(-.5,4.5)
    peak = max(max(v) for v in acc.values())
    ax.set_ylim(0, 25 if peak <= 25 else 100)
    ax.set_xticks(x,[str(n) for n in SIZES])
    ax.set_yticks([0,5,10,15,20,25] if peak <= 25 else [0,25,50,75,100])
    ax.set_xlabel("Number of agents",fontsize=6.95,labelpad=2.4)
    ax.set_ylabel("Team accuracy (%)",fontsize=6.85,labelpad=3.35,rotation_mode="anchor")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,linewidth=.43)
    ax2.set_yscale("function",functions=(forward,inverse))
    values = np.concatenate(list(totals.values()))
    ticks = TICKS
    if values.min() <= ticks[0] or values.max() >= ticks[-1]:
        ticks = np.r_[0., TICKS[1:-1], max(TICKS[-1], np.ceil(values.max()/1e5)*1e5)]
    ax2.set_ylim(ticks[0], ticks[-1])
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_yticks(ticks, [f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}k" if v else "0" for v in ticks])
    ax2.set_ylabel("Mean final input (tokens/team)",fontsize=6.7,labelpad=3.35,rotation=270,rotation_mode="anchor",va="bottom")
    for target,sides in ((ax,{"left","bottom"}),(ax2,{"right"})):
        target.tick_params(axis="both",colors=MUTED,length=2.1,width=.5,pad=2.25,labelsize=6.5)
        for k,sp in target.spines.items():
            sp.set_visible(k in sides)
            sp.set_color(AXIS)
    for tick,val in zip(ax2.yaxis.get_major_ticks(),ticks):
        if val in KNOTS[1:3]:
            tick.tick2line.set_markersize(3.75)
            tick.tick2line.set_markeredgewidth(.84)
    width,shift=.18,.1675
    for arm,(_,fill,edge,ls,_,_,side) in ARMS.items():
        ax.bar(x+side*shift,acc[arm],width=width,facecolor=fill,edgecolor=edge,linewidth=.43,zorder=2)
        vals=totals[arm]
        ax2.plot(x,vals,color=edge,lw=1.13,ls=ls,zorder=3,
                 path_effects=[pe.Stroke(linewidth=1.96,foreground="white"),pe.Normal()])
        ax2.plot(x,vals,**marker(arm),zorder=4)
    ax2.vlines(x,totals["IS"],totals["NL"],color="#adc2bd",lw=.47,zorder=1)
    fig.canvas.draw()
    np.testing.assert_allclose(ax2.get_position().bounds,ax.get_position().bounds)
    require_matplotlib_panel_alignment(fig,axes=[ax],panel_ids=["d"],strict=True,json_out=qa/"alignment.json")
    fig.savefig(output/(STEM+".pdf"),facecolor="white",transparent=False)
    fig.savefig(output/(STEM+".svg"),facecolor="white",transparent=False)
    fig.savefig(output/(STEM+".tiff"),dpi=600,facecolor="white",transparent=False,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)
    with pymupdf.open(output/(STEM+".pdf")) as doc:
        p=doc[0]
        assert len(doc)==1 and "DeepSeek" not in p.get_text() and "AgentsNet" not in p.get_text()
        assert model_name in p.get_text() and p.get_text().count("HiddenBench")==1
        p.get_pixmap(dpi=600,alpha=False).save(output/(STEM+".png"))

if __name__=="__main__":
    draw()
