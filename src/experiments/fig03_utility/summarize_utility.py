"""Reproduce the available-pair QA analysis and length bins in Figures 3a and 3b."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/fig03-utility"
OUT = ROOT / "build/calculations/fig03"
sys.path.insert(0, str(ROOT / "plotting/fig03-utility/document-length-bubbles"))
from plot_length_retention import length_bins, STYLES, MODELS, load_documents

NAMES = {"quality": "QuALITY", "syncontextqa": "SynContextQA",
         "locomo": "LoCoMo", "longbench-v2": "LongBench v2"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scored_pairs(sizes):
    """Compute 13 paired accuracy estimates without retaining questions or model text."""
    groups = defaultdict(dict)
    for r in read(DATA / "qa-paired-scores.csv"):
        key = r["model"], r["dataset"]
        pos = int(r["question_index"])
        pair = int(r["natural_correct"]), int(r["inner_correct"])
        if pos in groups[key] or not 1 <= pos <= sizes[key] or not set(pair) <= {0, 1}:
            raise ValueError(f"Invalid or repeated QA observation for {key}, item {pos}")
        groups[key][pos] = pair
    if len(groups) != 13 or sum(map(len, groups.values())) != 5882:
        raise ValueError("Expected 5,882 paired answers across 13 cells")
    return {key: (len(group), *np.mean(list(group.values()), axis=0) * 100, "paired answers")
            for key, group in groups.items()}


def qa():
    retained = read(DATA / "qa-retention-inputs.csv")
    sizes = {(r["model"], r["dataset"]): int(r["selected_questions"]) for r in retained}
    if len(sizes) != 28 or any(n < 1 for n in sizes.values()):
        raise ValueError("Expected 28 unique model and dataset pairs")
    scores = scored_pairs(sizes)
    # The other 15 groups have published summaries. Check each against the paired counts below.
    for r in read(DATA / "qa-summary-inputs.csv"):
        key = r["model"], r["dataset"]
        if key in scores:
            raise ValueError(f"Duplicate source for {key}")
        scores[key] = (int(r["paired_questions"]), float(r["natural_accuracy_pct"]),
                       float(r["inner_accuracy_pct"]), r["source"])
    columns = ("both_correct", "natural_only", "inner_only", "both_incorrect")
    pairs = read(DATA / "qa-paired-counts.csv")
    joint = {(r["model"], r["dataset"]): tuple(int(r[k]) for k in columns) for r in pairs}
    if len(pairs) != 28 or joint.keys() != scores.keys() or sum(map(sum, joint.values())) != 21028:
        raise ValueError("Incomplete paired outcome table")
    points, counts = [], []
    if len(retained) != 28 or len(scores) != 28:
        raise ValueError("Expected 7 models × 4 datasets")
    for r in retained:
        key = model, dataset = r["model"], r["dataset"]
        recorded_n, recorded_nl, recorded_inner, source = scores.pop(key)
        if not 0 < recorded_n <= sizes[key] or not 0 < recorded_nl <= 100 or not 0 <= recorded_inner <= 100:
            raise ValueError(f"Invalid scores for {key}")
        both, nl_only, inner_only, neither = joint[key]
        n = sum(joint[key])
        correct = both + nl_only, both + inner_only
        if (min(joint[key]) < 0 or n != recorded_n or not correct[0]
                or any(abs(hits - n * pct / 100) > 1e-7
                       for hits, pct in zip(correct, (recorded_nl, recorded_inner)))):
            raise ValueError(f"Recorded accuracies disagree with paired outcomes for {key}")
        # Recalculate both plotted rates from the four paired outcome counts in every group.
        nl, inner = (100 * hits / n for hits in correct)
        points.append(dict(model=model, dataset=dataset, selected_questions=sizes[key],
                           paired_questions=n, natural_accuracy_pct=nl, inner_accuracy_pct=inner,
                           retained_bytes_pct=float(r["retained_bytes_pct"])))
        counts.append(dict(model=model, dataset=dataset, paired_questions=n,
                           natural_correct=correct[0], inner_correct=correct[1], source=source))
    write("qa-and-retention.csv", points)
    write("qa-counts.csv", counts)
    for r in points:
        r["relative_accuracy_pct"] = 100 * r["inner_accuracy_pct"] / r["natural_accuracy_pct"]
    write("qa-relative.csv", points)


def bins():
    groups = load_documents(DATA / "document-length-bubbles/records-001.tar.gz")
    reduced = defaultdict(list)
    for r in read(DATA / "verified-lengths.csv"):
        x, y = int(r["original_bytes"]), int(r["inner_bytes"])
        reduced[r["model"], r["dataset"]].append((x / 1000, 100 * y / x))
    if reduced.keys() != groups.keys():
        raise ValueError("Source series changed")
    records = []
    for model in MODELS:
        for dataset, (label, _, _) in STYLES.items():
            if (model, dataset) not in groups:
                continue
            points = groups[model, dataset]
            np.testing.assert_allclose(points, reduced[model, dataset])
            for i, batch in enumerate(length_bins(points), 1):
                x, y = np.median(batch, axis=0)
                records.append(dict(model=model, dataset=label, length_bin=i, documents=len(batch),
                                    min_input_kB=batch[0, 0], max_input_kB=batch[-1, 0],
                                    median_input_kB=x, median_byte_retention_pct=y))
    write("length-bin-medians.csv", records)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    qa()
    bins()
