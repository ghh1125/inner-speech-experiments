"""Render a finished experiment from results/runs, without opening published measurements."""
from collections import defaultdict
from pathlib import Path
import os
import subprocess
import sys

from src.experiments.core import ROOT, module, read, require, require_modules, rows

HERE = Path(__file__).resolve().parent
UTILITY = HERE / "fig03-utility"
MECHANISM = HERE / "fig04-mechanism"
FORMATION = HERE / "fig05-formation"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build/.mpl"))


def representation_plot():
    sys.path.insert(0, str(FORMATION))
    try:
        return module("representations", FORMATION / "plot_labeled_representation_cases_3d.py")
    finally:
        sys.path.remove(str(FORMATION))


def check_plotting(panels):
    panels = set(panels) - {"1b", "4a"}
    if not panels:
        return
    require_modules("matplotlib", "numpy", "PIL")
    if panels & {"3c", "4b", "4c", "4d", "5a", "5d", "5e"}:
        require_modules("pandas")
    if panels & {"3d", "3e"}:
        require_modules("pymupdf")
    if "2a" in panels:
        require_modules("fontTools")
        module("fig02_run", HERE / "fig02-composition/plot_run.py").check_plotting()
    if "5c" in panels:
        representation_plot().check_fonts()


def script(path, *args):
    subprocess.run([sys.executable, path, *args], check=True, cwd=ROOT)


def input_lengths(path):
    """Count each source once even if multiple models read it."""
    import statistics

    docs = defaultdict(dict)
    for row in rows(path):
        sizes = docs[row["dataset"]]
        length = int(row["original_bytes"])
        require(length > 0 and sizes.setdefault(row["source_id"], length) == length,
                f"Conflicting source lengths in {path}")
    return {ds: f"{statistics.mean(sizes.values()) / 1000:.3g}" for ds, sizes in docs.items()}


def retention(plot, path):
    import numpy as np

    groups, seen = defaultdict(list), set()
    for row in rows(path):
        key = row["model"], row["dataset"]
        identity = (*key, row["source_hash"])
        require(key[0] in plot.MODELS and key[1] in plot.STYLES and identity not in seen,
                f"Unknown or duplicate document in {path}")
        seen.add(identity)
        original, inner = int(row["original_bytes"]), int(row["inner_bytes"])
        require(original > 0 and inner >= 0, f"Invalid byte counts in {path}")
        groups[key].append((original / 1000, 100 * inner / original))
    require({m for m, ds in groups} == set(plot.MODELS), "Missing Figure 3b models")
    return {key: np.array(values) for key, values in groups.items()}


def draw(panel, data, output):
    output.mkdir(parents=True, exist_ok=True)
    if panel == "3a":
        plot = module("accuracy", UTILITY / "task-accuracy-compression-row/plot_accuracy_retained_scatter.py")
        plot.plot(data / "qa-relative.csv", output, by_dataset=True, lengths=input_lengths(data / "source-lengths.csv"))
    elif panel == "3b":
        plot = module("retention", UTILITY / "document-length-bubbles/plot_length_retention.py")
        plot.draw(retention(plot, data / "verified-lengths.csv"), output)
    elif panel == "3c":
        script(UTILITY / "plot_reasoning_tokens.py", "--data", data, "--output", output, "--highlight-changes")
    elif panel in ("3d", "3e"):
        name = "plot_hiddenbench.py" if panel == "3d" else "plot_cross_model.py"
        module("agents_" + panel, UTILITY / name).draw(data / "summary.csv", output)
    elif panel in ("4b", "4c"):
        plot = module("mechanism_" + panel, MECHANISM / "plot_mechanism.py")
        plot.configure()
        (plot.changes if panel == "4b" else plot.references)(data, output)
    elif panel == "4d":
        module("similarity", MECHANISM / "plot_similarity_distributions.py").render_run(data, output)
    elif panel == "5a":
        module("language", FORMATION / "plot_nonenglish_response_incidence.py").render(data, output)
    elif panel == "5b":
        module("symbols", FORMATION / "plot_whole_output_symbol_probability.py").render(data, output)
    elif panel == "5c":
        plot = representation_plot()
        coords = plot.coordinates(output, vector_file=data / "visual-vectors.npz",
                                  manifest_file=data / "visual-manifest.json")
        plot.render(*coords, output=output)
    elif panel in ("5d", "5e"):
        plot = module("posttraining_" + panel, FORMATION / "plot_posttraining_pairs.py")
        if panel == "5d":
            plot.news(data / "news.csv", output)
        else:
            plot.semantic(data / "figure-source-data.csv", output)
    elif panel in ("6a", "6b"):
        script(HERE / "fig06-safety/plot_safety_panels.py", "--data-dir", data,
               "--output", output, "--panel", panel)
    else:
        raise ValueError(f"No fresh plot for {panel}")


def render(run, panels, *, appendix=False):
    require((run / "status.json").is_file(), f"No experiment at {run}")
    status = read(run / "status.json")
    require(status["status"] == "complete", f"Finish run {run.name} before plotting.")
    manifest = read(run / "run.json")
    completed = {p for group in status["completed"] for p in group.split(",")}
    wanted = [p for p in panels if p not in {"1b", "4a"}]
    require(set(wanted) <= completed.intersection(manifest["panels"]), f"Missing selected panels in {run}")
    require(not manifest["subset"] or (not appendix and all(p.startswith("2") for p in wanted)),
            "This plot needs the complete model and dataset cohort. Select an unfiltered run.")
    out = run / "plots"
    print(f"Plotting run {run.name} from {run}", flush=True)
    if appendix:
        script(HERE / "fig02-composition/plot_s1.py", "--data", run / "fig02/2c/figure-s1.csv",
               "--out", out / "s1")
    else:
        import matplotlib as mpl

        if "2a" in wanted:
            with mpl.rc_context():
                module("fig02_run", HERE / "fig02-composition/plot_run.py").render(run)
        for panel in wanted:
            if not panel.startswith("2"):
                with mpl.rc_context():
                    draw(panel, run / f"fig0{panel[0]}" / panel, out / f"fig0{panel}")
    print(f"Plots saved to {out}")
