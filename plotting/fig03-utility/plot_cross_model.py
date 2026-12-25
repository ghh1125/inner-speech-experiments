"""Two matched comparisons of communication outcomes and resource use."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
import numpy as np
import pymupdf
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manuscript_palette import EDGES
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "plotting/support"))
from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = REPO / "build/plots/fig03e"
DATA = REPO / "results/fig03-utility/cross-model/summary.csv"
STEM="Fig3-e-Cross-model"
WIDTH,HEIGHT=341.,216.535
TOP,INK,MUTED="#1f2d2d","#203734","#4d6361"
RULE,GRID,OUTER="#d8ddda","#d9e4e0","#adc2bd"
LINE={"NL":(EDGES[0],(0,(3.4,2.3))),"IS":(EDGES[1],"solid")}
AXES=("failure_pct","actions","input_tokens","output_tokens","call_seconds","data_sent_kbit")
SPECS=(
    ("AirDialogue",2,99,"GLM 5.3 Flash ↔ Qwen3.8-Flash","Failure rate",
     [100,6,5000,1500,30,8],["0–100%","0–6","0–5k","0–1.5k","0–30 s","0–8 kbit"]),
    ("DialOp Mediation",3,30,"Qwen3.8-Flash · GLM 5.3 Flash · MiniMax M3.1 Flash","No joint acceptance",
     [100,20,30000,6000,100,40],["0–100%","0–20","0–30k","0–6k","0–100 s","0–40 kbit"]),
)
THETA=np.radians([90,30,-30,-90,-150,150])
RAYS=np.stack([np.cos(THETA),np.sin(THETA)],axis=1)

def text(fig, x, y, label, size, color=INK, align="center", family="DejaVu Sans", va="center"):
    return fig.text(x/WIDTH,1-y/HEIGHT,label,fontsize=size,fontweight='bold',color=color,
                    family=family,ha=align,va=va)
def band(fig, x0, x1, y, color=RULE, width=.56, ls="solid"):
    fig.add_artist(Line2D([x0/WIDTH,x1/WIDTH],[1-y/HEIGHT]*2,
                   transform=fig.transFigure,lw=width,color=color,ls=ls,solid_capstyle="butt"))
def draw(source=DATA, output=ROOT):
    qa = output / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
        "font.size":6.5,"font.weight":"bold","pdf.fonttype":42,"svg.fonttype":"none",
        "text.color":INK,"savefig.facecolor":"white","figure.facecolor":"white","savefig.transparent":False,
        "svg.hashsalt":"communication-e"})
    with source.open(newline="") as f:
        rows=list(csv.DictReader(f))
    data={(r["dataset"],r["condition"]):r for r in rows}
    assert len(rows)==len(data)==4
    fig=plt.figure(figsize=(WIDTH/72,HEIGHT/72),dpi=300)
    text(fig,5.75,13.5,"e",10.88,TOP,"left","sans-serif","baseline")
    text(fig,18.45,13.5,"Cross-model communication",10.68,TOP,"left","sans-serif","baseline")
    band(fig,5.75,WIDTH-5.75,18.95)
    text(fig,6.3,28.9,"Lower is better on every axis",7.28,MUTED,"left")
    for x,cond,lab in [(155.1,"NL","Natural language"),(258.4,"IS","Inner speech")]:
        color,style=LINE[cond]
        band(fig,x,x+18.1,28.9,color,1.24,style)
        text(fig,x+21.9,28.9,lab,7.43,INK,"left")
    axes=[]
    # DejaVu Sans has wider bold glyphs than Arial and Liberation Sans.
    label_scale = .83 if mpl.font_manager.FontProperties().get_name() == "DejaVu Sans" else 1
    cy=146.76
    rad=42.1
    for k,spec in enumerate(SPECS):
        title,agents,n,models,first,limits,units=spec
        if source != DATA:
            n = int(data[title, "NL"]["paired_scenarios"])
            assert n > 0
            limits, units = list(limits), list(units)
            for i, field in enumerate(AXES):
                peak = max(float(data[title, arm][field]) for arm in ("NL", "IS"))
                if peak > limits[i] and i:
                    limits[i] = int(np.ceil(peak / limits[i])) * limits[i]
                    unit = ("%", "", "", "", " s", " kbit")[i]
                    units[i] = f"0–{limits[i]:g}{unit}"
        mid=(.5+k)*WIDTH/2
        cx=mid-4.36
        text(fig,cx,44.7,f"{title} · {agents} agents",8.88)
        band(fig,cx-74.9,cx+74.9,52.25,GRID,.48)
        text(fig,cx,60.4,f"{n} paired scenarios",7.29,LINE['IS'][0])
        text(fig,cx,72.2,models,6.60*label_scale,MUTED,family="sans-serif")
        area=rad+1
        ax=fig.add_axes([(cx-area)/WIDTH,1-(cy+area)/HEIGHT,2*area/WIDTH,2*area/HEIGHT])
        ax.set(xlim=(-area,area),ylim=(-area,area),aspect="equal")
        ax.axis("off")
        axes.append(ax)
        for r,color,lw in ((rad/2,"#dce5e2",.40),(rad,OUTER,.55)):
            ax.add_patch(Circle((0,0),r,edgecolor=color,facecolor="none",linewidth=lw,zorder=1.5))
        for xx,yy in RAYS*rad:
            ax.plot([0,xx],[0,yy],color=GRID,lw=.40,zorder=1)
        for condition in ("IS","NL"):
            rec=data[title,condition]
            assert int(rec['paired_scenarios'])==n and int(rec['agents'])==agents
            assert abs(float(rec['success_pct'])+float(rec['failure_pct'])-100)<1e-9
            measures=np.array([float(rec[k]) for k in AXES])
            assert np.all(np.array(limits)>0)
            length=measures/np.array(limits)
            assert np.all(np.isfinite(length)) and np.all((length>=0)&(length<=1))
            pts=RAYS*rad*length[:,None]
            closed=np.vstack([pts,pts[0]])
            col,ls=LINE[condition]
            if condition=="IS":
                ax.fill(*pts.T,facecolor="#D4E9E2",edgecolor="none",zorder=.5)
            ax.plot(*closed.T,color=col,ls=ls,lw=1.12 if condition=="NL" else 1.18,
                    zorder=4 if condition=="NL" else 3,solid_joinstyle="round",
                    dash_joinstyle="round",solid_capstyle="round")
        names=(first,"Actions","Input tokens","Output tokens","Call time","Data sent")
        dx=40.2
        dy=25.7
        locs=[(cx,92.65,"center"),(cx+dx,cy-dy,"left"),(cx+dx,cy+dy,"left"),
              (cx,cy+rad+12.7,"center"),(cx-dx,cy+dy,"right"),(cx-dx,cy-dy,"right")]
        for (x,y,ha),metric,unit in zip(locs,names,units):
            text(fig,x,y-4.48,metric,7.54*label_scale,INK,ha,family="sans-serif")
            text(fig,x,y+4.48,unit,6.82*label_scale,MUTED,ha,family="sans-serif")
    ids=[s[0] for s in SPECS]
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=ids,row_groups=[ids],strict=True,
        json_out=qa/"alignment.json",overlay_svg=qa/"alignment.svg")
    fig.savefig(output/(STEM+".svg"),facecolor="white",transparent=False)
    fig.savefig(output/(STEM+".pdf"),facecolor="white",transparent=False)
    fig.savefig(output/(STEM+".tiff"),facecolor="white",transparent=False,dpi=600,
                pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)
    with pymupdf.open(output/(STEM+".pdf")) as d:
        p=d[0]
        assert len(d)==1 and "MutualFriends" not in p.get_text()
        assert all(p.get_text().count(s[0])==1 for s in SPECS)
        p.get_pixmap(dpi=600,alpha=False).save(output/(STEM+".png"))
if __name__=="__main__":
    draw()
