"""Rebuild and check manuscript statistics offline. Optionally render the panels and Figure S1."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("fig01-concept", "fig02-composition", "fig03-utility",
           "fig04-mechanism", "fig05-formation", "fig06-safety")
GROUPS = {folder[:5]: folder for folder in FOLDERS}
CALC = ROOT / "build/calculations"
PLOTS = ROOT / "build/plots"


def run(*cmd):
    env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(ROOT / "build/.mpl"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, *cmd], env=env, cwd=ROOT, check=True)


def check_csv(actual, expected, keys, columns=None):
    """Preserve strings, ignore row ordering and allow only roundoff in numeric values."""
    frames = []
    for path in (actual, expected):
        df = pd.read_csv(path, keep_default_na=False)
        if columns is not None:
            df = df[columns]
        if df.empty or df.duplicated(keys).any():
            raise ValueError(f"Missing or duplicate identities in {path}")
        frames.append(df.set_index(keys).sort_index().sort_index(axis=1))
    try:
        pd.testing.assert_frame_equal(*frames, check_exact=False, check_dtype=False, atol=1e-8, rtol=1e-9)
    except AssertionError as e:
        raise ValueError(f"Recalculation disagrees with {expected.name}: {str(e)[:550]}") from e
    print(f"    {str(expected.relative_to(ROOT))}  [{len(frames[0])} rows]", flush=True)


def check_json(actual, expected):
    def matches(a, b):
        if isinstance(b, dict):
            return isinstance(a, dict) and a.keys() == b.keys() and all(matches(a[k], b[k]) for k in b)
        if isinstance(b, list):
            return isinstance(a, list) and len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
        if isinstance(b, float):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
        return a == b
    if not matches(json.loads(actual.read_text()), json.loads(expected.read_text())):
        raise ValueError(f"Recalculation disagrees with {expected}")
    print("   ", expected.relative_to(ROOT), flush=True)


def check_index():
    with (ROOT / "results/panels.csv").open(encoding="utf-8-sig") as handle:
        panels = list(csv.DictReader(handle))
    expected = ["1b"] + [f"{i}{letter}" for i, n in enumerate([4, 5, 4, 5, 2], 2) for letter in "abcde"[:n]]
    if [r["panel"] for r in panels] != expected + ["S1"]:
        raise ValueError("Manuscript panel list changed")
    for row in panels:
        is_supplement = row["panel"] == "S1"
        figure = "s1" if is_supplement else "fig0" + row["panel"][0]
        group = GROUPS["fig02" if is_supplement else figure]
        if row["figure"] != figure or not row["data"].startswith(f"results/{group}/"):
            raise ValueError(f"Bad panel mapping for {row['panel']}")
        fields = ["data", "analysis_code", "plotting_code"]
        if row["panel"] not in ("1b", "4a"):
            fields.append("fresh_code")
        for field in fields:
            if not (ROOT / row[field]).is_file():
                raise FileNotFoundError(row[field])
    outputs = [ROOT / row["rendered_file"] for row in panels]
    if len(set(outputs)) != len(panels) or any(PLOTS not in p.parents for p in outputs):
        raise ValueError("Expected a distinct build/plots output for each panel")
    return panels


def verify_plots(targets):
    """Check the files written by this invocation, including the two HTML examples."""
    from PIL import Image

    for panel, (path, previous) in targets.items():
        if not path.is_file() or not path.stat().st_size or path.stat().st_mtime_ns == previous:
            raise ValueError(f"Panel {panel} was not regenerated at {path}")
        if path.suffix == ".html":
            if "<!doctype html>" not in path.read_text(encoding="utf-8").lower():
                raise ValueError(f"Invalid HTML for {panel}")
        else:
            with Image.open(path) as image:
                image.verify()
        print(f"  {panel:>2}  {path.relative_to(ROOT)}")
    print(f"Verified {len(targets)} newly rendered panel{'s' if len(targets) != 1 else ''}.")


def reproduce(key, plots):
    folder = GROUPS[key]
    data = ROOT / "results" / folder
    out = CALC / key
    source = ROOT / "src/experiments" / folder.replace("-", "_")
    def analyze(name, *args):
        run(source / name, *args)
    def plot(name, *args):
        if plots:
            run(ROOT / "plotting" / folder / name, *args)
    def compare(file, columns, target=None, fields=None):
        check_csv(out / file, data / (target or file), columns.split(), fields)
    print(f"\n{folder}", flush=True)
    if key == "fig01":
        analyze("export_examples.py")
        plot("plot_examples.py")
    elif key == "fig02":
        analyze("summarize_composition.py")
        compare("category-shares.csv", "panel category", "writing-marks/category-shares.csv")
        compare("language-preference.csv", "input_language model_family")
        compare("notation-by-model.csv", "model")
        plot("writing-marks/category_panels.py", "--data", data / "writing-marks", "--output", PLOTS / "fig02ab")
        plot("fig2a-stacked-composition/plot_mirrored_language_preferences.py", out / "language-long.csv",
             PLOTS / "fig02c", "--fig4d")
        plot("fig2a-stacked-composition/plot_compact_symbol_emoji.py", out / "notation-by-model.csv", PLOTS / "fig02d")
    elif key == "fig03":
        analyze("summarize_utility.py")
        for file in ("qa-and-retention.csv", "qa-relative.csv", "qa-counts.csv"):
            compare(file, "model dataset")
        compare("length-bin-medians.csv", "model dataset length_bin")
        analyze("summarize_reasoning_tokens.py")
        compare("reasoning-boxplot-statistics.csv", "model dataset condition")
        analyze("summarize_agents.py")
        compare("hiddenbench-qwen3.8-flash.csv", "agents condition", "hiddenbench/summary.csv")
        compare("cross-model.csv", "dataset condition", "cross-model/summary.csv")
        plot("task-accuracy-compression-row/plot_accuracy_retained_scatter.py", out / "qa-and-retention.csv",
             PLOTS / "fig03a", "--by-dataset")
        plot("document-length-bubbles/plot_length_retention.py",
             data / "document-length-bubbles/records-001.tar.gz", PLOTS / "fig03b")
        plot("plot_reasoning_tokens.py", "--highlight-changes")
        plot("plot_hiddenbench.py")
        plot("plot_cross_model.py")
    elif key == "fig04":
        analyze("summarize_mechanism.py")
        compare("examples.csv", "language condition")
        compare("word-class-changes.csv", "dataset model")
        compare("source-lengths.csv", "dataset")
        compare("relative-references.csv", "dataset model")
        compare("minilm/thresholds.csv", "dataset")
        compare("minilm/source-scores.csv.gz", "dataset source_id proposition_position_1based")
        compare("minilm/model-summary.csv", "dataset representation")
        compare("minilm/per-text.csv", "dataset representation source_id")
        compare("quartiles.csv", "dataset model", "minilm/quartiles.csv")
        plot("plot_mechanism.py")
        plot("plot_similarity_distributions.py", "--all-minilm", "--focus")
        if plots:
            check_csv(PLOTS / "fig04d-reference-question-similarity/quartiles.csv",
                      data / "minilm/quartiles.csv", ["dataset", "model"])
    elif key == "fig05":
        analyze("summarize_training.py")
        compare("language-rates.csv", "branch additional_tokens", "training/checkpoint-language-rates.csv",
                ["branch", "additional_tokens", "n_outputs", "positive", "percent"])
        compare("symbol-rates.csv", "branch additional_tokens family", "training/checkpoint-symbol-rates.csv")
        compare("representation-cases.csv", "experiment stage concept_id form")
        compare("news.csv", "model_key language", "posttraining-news-extension/figure-source-data.csv")
        analyze("analyze_semantic_pairs.py")
        compare("semantic-reading/figure-source-data.csv", "key")
        check_json(out / "semantic-reading/relationship.json", data / "semantic-reading/relationship.json")
        plot("plot_nonenglish_response_incidence.py")
        plot("plot_whole_output_symbol_probability.py")
        plot("plot_labeled_representation_cases_3d.py")
        plot("plot_posttraining_pairs.py")
    elif key == "fig06":
        analyze("summarize_safety.py")
        compare("defense-rates.csv", "reader dataset subset condition")
        compare("attack-agreement.csv", "model dataset condition")
        plot("plot_safety_panels.py", "--data-dir", out)


def appendix(plots):
    """One appendix figure, derived from the Fig. 2c population."""
    run("-m", "src.appendix.composition")
    if plots:
        run("plotting/fig02-composition/plot_s1.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=(*GROUPS, "s1", "all"), default="all")
    parser.add_argument("--plots", action="store_true", help="Also render figures in build/plots")
    parser.add_argument("--appendix", action="store_true", help="Include Figure S1 with selected main figures")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that the original analysis assertions remain enabled")
    panels = check_index()
    targets = {}
    if args.plots:
        for row in panels:
            if row["figure"] == "s1":
                selected = args.figure == "s1" or args.appendix
            else:
                selected = args.figure in ("all", row["figure"])
            if selected:
                path = ROOT / row["rendered_file"]
                targets[row["panel"]] = (path, path.stat().st_mtime_ns if path.exists() else None)
    if args.figure != "s1":
        for group in GROUPS if args.figure == "all" else [args.figure]:
            reproduce(group, args.plots)
    if args.figure == "s1" or args.appendix:
        appendix(args.plots)
    if args.plots:
        verify_plots(targets)
    print("\nAll selected checks passed. No inference or network requests were made.")


if __name__ == "__main__":
    main()
