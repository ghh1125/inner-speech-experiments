"""Three-dimensional case examples at the checkpoints used in Figure 5a and b."""
from pathlib import Path
import os
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/fig05-formation/representation-selection.json"
VECTORS = SOURCE.with_name("representation-vectors.npz")
OUT = ROOT / "build/plots/fig05c-representation-cases"
COLORS = ("#32799C", "#CE614E", "#B88616", "#8467A5", "#358375", "#9A6858", "#B04769", "#77933D")
INK = "#172F38"
MUTED = "#465B62"
SYMBOLS = {"en":"o", "zh":"^", "form":"s"}
EXPERIMENTS = (
    ("multilingual", ("stage-a-12208", "stage-b-06104"), ("en","zh")),
    ("symbol", ("stage-b-06104", "stage-c-00611"), ("zh","form")),
)


def coordinates(output=OUT, *, vector_file=None, manifest_file=None):
    manifest = json.loads((manifest_file or SOURCE).read_text())
    concepts = manifest["concepts"]
    assert len(concepts) == len(COLORS)
    with np.load(vector_file or VECTORS, allow_pickle=False) as vectors:
        selected = vectors["selected"]
    records, panels = [], []
    for experiment, checkpoints, forms in EXPERIMENTS:
        stages = [manifest["checkpoints"].index(k) for k in checkpoints]
        modalities = [manifest["modalities"].index(k) for k in forms]
        vector = selected[stages, 1:][:, :, modalities].astype(float)
        assert vector.shape == (2,12,2,8,1024)
        vector /= np.linalg.norm(vector, axis=-1, keepdims=True)
        full = vector.transpose(0,2,3,1,4).reshape(2,2,8,-1) / np.sqrt(12)
        centered = full - full.mean(axis=(1,2), keepdims=True)
        flat = centered.reshape(32,-1)
        gram = np.einsum("ik,jk->ij", flat, flat, optimize=False)
        val, basis = np.linalg.eigh(gram)
        order = np.argsort(val)[::-1]
        val = np.maximum(val[order],0.)
        scores = basis[:,order[:3]] * np.sqrt(val[:3])
        # Sign convention independent of plotting angle or direction of the training effect.
        sign = np.sign(scores[np.abs(scores).argmax(axis=0),np.arange(3)])
        xyz = (scores * sign).reshape(2,2,8,3)
        distances = np.linalg.norm(full[:,0] - full[:,1],axis=-1)
        explained = val[:3].sum()/val.sum()
        for si, checkpoint in enumerate(checkpoints):
            for mi, modality in enumerate(forms):
                for ci, c in enumerate(concepts):
                    words = c["forms"]
                    records.append(dict(experiment=experiment,stage=("before","after")[si],
                        checkpoint=checkpoint,concept_id=c["id"],english=words["en"],chinese=words["zh"],
                        emoji=words["form"],form="emoji" if modality=="form" else modality,
                        expression=words[modality],**dict(zip(("pc1","pc2","pc3"),xyz[si,mi,ci])),
                        distance=distances[si,ci],pc3_share=explained))
        panels.append((xyz, forms, distances.mean(axis=1)))
    output.mkdir(exist_ok=True, parents=True)
    with (output/"representation-cases.csv").open("w",newline="",encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return concepts, panels


def render(concepts, panels):
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                         "text.color":INK, "axes.labelcolor":MUTED, "pdf.fonttype":42,
                         "svg.fonttype":"path"})
    fig = plt.figure(figsize=(12.2,5.45),facecolor="white")
    fig.text(.016,.946,"c",fontsize=20,weight="bold",va="center")
    fig.text(.049,.946,"Word and emoji representations across training",
             fontsize=19,weight="bold",va="center")
    handles = [Line2D([],[],ls="",marker=marker,ms=7,mfc="#495E67",mec="white",mew=.6,
                      label=label) for marker,label in (("o","English"),("^","Chinese"),("s","Emoji"))]
    handles.append(Line2D([],[],color="#71868E",lw=1.6,label="Same meaning"))
    fig.legend(handles=handles,ncol=4,frameon=False,loc="center left",
               bbox_to_anchor=(.04,.86),columnspacing=1.55,handlelength=1.45,
               handletextpad=.35,prop={"weight":"bold","size":10.7})
    intervals = ((.016,.494),(.507,.985))
    for gi,(xyz, forms, averages) in enumerate(panels):
        left,right = intervals[gi]
        group_title = ("Multilingual training · English–Chinese","Symbol + emoji training · Chinese–emoji")[gi]
        fig.text(left+.003,.771,group_title,weight="bold",fontsize=13.4,va="center")
        fig.add_artist(Line2D([left,right],[.733,.733],transform=fig.transFigure,color="#C7D5DA",lw=.75))
        subset_limits = np.max(np.abs(xyz))*1.085
        for si in range(2):
            width = (right-left)/2
            x = left+width*si
            name = "Before training" if si==0 else ("After 800M tokens","After 80M tokens")[gi]
            fig.text(x+width/2,.68,name,weight="bold",fontsize=12.5,ha="center")
            ax = fig.add_axes([x+.003,.221,width-.006,.445],projection="3d",
                              proj_type="ortho",computed_zorder=False)
            ax.view_init(elev=19,azim=-64)
            ax.set_box_aspect((1,1,1),zoom=1.13)
            ax.set(xlim=(-subset_limits,subset_limits),ylim=(-subset_limits,subset_limits),
                   zlim=(-subset_limits,subset_limits))
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                axis.set_ticks([0]);axis.set_ticklabels([])
                axis.pane.fill=True
                axis.pane.set_facecolor("#F3F7F8");axis.pane.set_edgecolor("#BDCCD0")
                axis._axinfo["grid"].update({"color":"#DBE4E6","linewidth":.5})
                axis.line.set_color("#A9BBC0");axis.line.set_linewidth(.65)
                axis._axinfo["tick"]["outward_factor"]=0
            for label, tx, ty in (("PC1",.31,-.025),("PC2",.88,.04),("PC3",1.065,.56)):
                ax.text2D(tx,ty,label,transform=ax.transAxes,ha="center",va="center",
                          color=MUTED,fontsize=8,weight="bold")
            for ci,col in enumerate(COLORS):
                pair = xyz[si,:,ci]
                ax.plot(*pair.T,color=col,lw=1.75,alpha=.9,zorder=3)
            for mi,form in enumerate(forms):
                ax.scatter(*xyz[si,mi].T,marker=SYMBOLS[form],s=33,c=COLORS,
                           edgecolors="white",linewidths=.58,depthshade=False,zorder=4)
        fig.text((left+right)/2,.176,
                 f"Mean pair distance in full space    {averages[0]:.3f}  →  {averages[1]:.3f}",
                 ha="center",fontsize=10.8,weight="bold",color=MUTED)
    fig.add_artist(Line2D([.019,.981],[.137,.137],transform=fig.transFigure,color="#D6E0E3",lw=.7))
    cjk = FontProperties(fname=os.getenv("FIGURE_CJK_FONT", "/System/Library/Fonts/STHeiti Light.ttc"),size=10.5)
    icon = FontProperties(fname=SOURCE/"source/notoemoji/NotoEmoji-wght.ttf",size=13.3)
    for ci,c in enumerate(concepts):
        x = .05 + (ci%4)*.245
        y = .1 - (ci//4)*.066
        col = COLORS[ci]
        fig.add_artist(Line2D([x-.022,x-.006],[y,y],lw=3,color=col,transform=fig.transFigure))
        fig.text(x,y,c["forms"]["en"],ha="left",va="center",fontsize=10.7,weight="bold")
        fig.text(x+.082,y,c["forms"]["zh"],fontproperties=cjk,va="center")
        fig.text(x+.135,y,c["forms"]["form"].replace("\ufe0f",""),color=col,
                 fontproperties=icon,va="center")
    fig.savefig(OUT/"representation-cases.pdf")
    fig.savefig(OUT/"representation-cases.svg")
    fig.savefig(OUT/"representation-cases.png",dpi=400)
    plt.close(fig)


if __name__=="__main__":
    render(*coordinates())
