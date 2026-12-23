"""Figure 3b. Compare input length with byte retention within each dataset."""
import argparse
import csv
import io
import tarfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from PIL import Image

MODELS = ("Gemini 3.8 Flash", "GPT 5.6 Luna", "DeepSeek V4.1 Flash")
# Distinct hues distinguish overlapping datasets. Marker shapes repeat in the legend.
STYLES = {
    "cnn-dailymail": ("CNN/DailyMail", "#20567B", "o"),
    "meetingbank": ("MeetingBank", "#1D7F76", "s"),
    "govreport": ("GovReport", "#537E3D", "^"),
    "quality": ("QuALITY", "#AF5939", "D"),
    "arxiv": ("arXiv", "#3588B6", "v"),
    "pubmed": ("PubMed", "#9A721B", "P"),
    "longbench-v2": ("LongBench v2", "#694F95", "o"),
    "locomo": ("LoCoMo", "#AB426E", "s"),
    "syncontextqa": ("SynContextQA", "#516779", "^"),
}
INK, MUTED, RULE = "#182a32", "#455e69", "#c6d2d5"
TABLE = "local/fig/document-length-bubbles/verified-by-model/source-data.csv"

def load_documents(source):
    groups = defaultdict(list)
    seen = set()
    with tarfile.open(source, "r:gz") as archive:
        with io.TextIOWrapper(archive.extractfile(TABLE), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                model, dataset = row["model"], row["dataset"]
                if row["series"] != "english-benchmarks" or model not in MODELS:
                    continue
                key = model, dataset, row["source_hash"]
                if key in seen or dataset not in STYLES:
                    raise ValueError(f"Unexpected source row {key}")
                seen.add(key)
                original, inner = int(row["original_bytes"]), int(row["inner_bytes"])
                if original <= 0 or inner < 0:
                    raise ValueError(f"Invalid byte counts for {key}")
                groups[model, dataset].append((original / 1000, 100 * inner / original))
    return {key: np.asarray(records) for key, records in groups.items()}

def length_bins(points):
    # Split near equal-count boundaries without separating documents of identical length.
    ordered = points[np.argsort(points[:, 0], kind="stable")]
    n = len(ordered)
    boundaries = np.flatnonzero(ordered[1:, 0] != ordered[:-1, 0]) + 1
    for count in range(min(5, n // 5), 0, -1):
        cuts = [0]
        for i in range(1, count):
            possible = boundaries[(boundaries >= cuts[-1] + 5) & (boundaries <= n - 5 * (count-i))]
            if not len(possible):
                break
            cuts.append(int(possible[np.argmin(abs(possible - n * i/count))]))
        if len(cuts) == count:
            return np.split(ordered, cuts[1:])
    return [ordered]

def draw(groups, output, audit_layout=False):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Liberation Sans","DejaVu Sans"],
                         "font.size":13, "text.color":INK,
                         "axes.labelcolor":INK, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#99adb3", "xtick.color":MUTED, "ytick.color":MUTED,
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.78))
    fig.subplots_adjust(left=.078, right=.972, bottom=.17, top=.589, wspace=.208)
    from matplotlib import font_manager
    title_fonts = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans")
                   if f in font_manager.get_font_names()]
    fig.text(.012, .915, "b", fontsize=27, weight="bold", fontfamily=title_fonts)
    fig.text(.036, .915, "Input length and byte retention", fontsize=26.4, weight="bold",
             fontfamily=title_fonts)
    fig.add_artist(Line2D([.012, .984], [.88, .88], transform=fig.transFigure, color=RULE, lw=.95))
    keys = [Line2D([], [], ls="none", marker="o", ms=9.5, color="#668D82", label="Document"),
            Line2D([], [], lw=3, marker="o", ms=8, color=INK, label="Length-bin median")]
    entries = [Line2D([], [], marker=marker, color=color, lw=2.8, ms=9, label=label)
               for label,color,marker in STYLES.values()]
    for handles, y in [(entries[:6], .836), (entries[6:] + keys, .775)]:
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5,y), ncol=len(handles),
                   frameon=False, handlelength=1.35, handletextpad=.38, columnspacing=1.5,
                   prop={"size":16.5,"weight":"bold"})
    ymax = max(points[:, 1].max() for points in groups.values())
    ymax = max(100, 10 * np.ceil((ymax + 2) / 10))
    summary = []
    for ax, model in zip(axes, MODELS):
        series = {dataset: groups[model,dataset] for dataset in STYLES if (model,dataset) in groups}
        combined = np.concatenate(list(series.values()))
        ax.set_title(model,fontsize=22,weight="bold",pad=34,loc="left",color=INK)
        ax.text(0,1.035,f"{len(combined):,} documents",transform=ax.transAxes,
                va="bottom",fontsize=16.5,color=MUTED,weight="bold")
        ax.set_xscale("log")
        ax.set_xlabel("Original input length (kB, log scale)", fontsize=17.4, weight="bold", labelpad=10)
        xmin, xmax = combined[:,0].min(), combined[:,0].max()
        padding = max(.047, .028 * np.log10(xmax/xmin))
        ax.set_xlim(xmin / 10**padding, xmax * 10**padding)
        ax.set_ylim(-2,ymax)
        ticks = [5,10,30,100,300,1000] if xmin>1 else [.05,.2,1,5,20,100,500,1500]
        ticks = [t for t in ticks if ax.get_xlim()[0]<=t<=ax.get_xlim()[1]]
        ax.set_xticks(ticks, [f"{t/1000:g}k" if t >= 1000 else f"{t:g}" for t in ticks])
        if ticks[-2:] == [500, 1500]:
            # Give the last two labels some room on the logarithmic scale.
            ax.get_xticklabels()[-1].set_ha("left")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(np.arange(0, ymax+1, 20))
        ax.tick_params(axis="both", length=3.8, labelsize=14.3, pad=5)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.grid(axis="y",color="#e0e8ea",linewidth=.7)
        ax.set_axisbelow(True)
        for dataset, points in series.items():
            _, color, _ = STYLES[dataset]
            ax.scatter(points[:,0],points[:,1],s=14,c=color,alpha=.43,edgecolors="none",zorder=2)
        for dataset, points in series.items():
            label, color, marker = STYLES[dataset]
            bins = length_bins(points)
            centers = np.array([np.median(batch, axis=0) for batch in bins])
            assert sum(len(batch) for batch in bins) == len(points)
            line, = ax.plot(centers[:,0], centers[:,1], color=color, lw=2.05, marker=marker,
                            ms=5.7, mec="white", mew=.65, zorder=3.5)
            line.set_path_effects([patheffects.Stroke(linewidth=3.4, foreground="white",alpha=.82),
                                   patheffects.Normal()])
            for i,(batch,center) in enumerate(zip(bins,centers), start=1):
                summary.append(dict(model=model,dataset=label,length_bin=i,documents=len(batch),
                                    min_input_kB=batch[0,0],max_input_kB=batch[-1,0],
                                    median_input_kB=center[0],median_byte_retention_pct=center[1]))
    axes[0].set_ylabel("Original bytes retained (%)",fontsize=17,weight="bold",labelpad=10)
    fig.canvas.draw()
    if audit_layout:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=MODELS,
                                           json_out=output/"alignment.json")
    stem = output/"fig03b-input-length-and-byte-retention"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=320, facecolor="white")
    plt.close(fig)
    with Image.open(stem.with_suffix(".png")) as preview:
        preview.thumbnail((2100, 900), Image.Resampling.LANCZOS)
        preview.save(output/"preview.png")
    with (output/"length-bin-medians.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Archived document-level byte counts (records-001.tar.gz)")
    parser.add_argument("output",type=Path)
    parser.add_argument("--audit-layout",action="store_true")
    args = parser.parse_args()
    draw(load_documents(args.source),args.output,args.audit_layout)
