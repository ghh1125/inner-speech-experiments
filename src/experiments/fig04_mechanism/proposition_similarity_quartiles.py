"""Compare retained propositions to source quartiles using the measured MiniLM scores."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

from recompute_proposition_composition import DATASETS, MODELS, OBSERVATIONS, ROOT, load_inputs, write_csv


def calculate(cohort, scores, output):
    datasets = tuple(DATASETS)
    encoder = "paraphrase-multilingual-MiniLM-L12-v2"
    output.mkdir(parents=True, exist_ok=True)
    cutoffs, per_text = [], []
    groups = defaultdict(list)
    for dataset in datasets:
        keys = sorted(k for k in scores if k[0] == dataset)
        # Each source position enters the reference distribution exactly once.
        pooled = np.concatenate([scores[k] for k in keys]).astype(np.float64)
        q1, q3 = np.quantile(pooled, [0.25, 0.75], method="linear")
        cutoffs.append(dict(dataset=DATASETS[dataset], sources=len(keys), source_propositions=len(pooled),
                            encoder=encoder, q1=q1, q3=q3))
        for key in keys:
            values = scores[key].astype(np.float64)
            low, high = values < q1, values > q3
            for model, label in MODELS.items():
                mask, _ = cohort[key][model]
                n = int(mask.sum())
                high_count = int((mask & high).sum())
                low_count = int((mask & low).sum())
                middle_count = n - high_count - low_count
                row = dict(dataset=DATASETS[dataset], representation=label, source_id=key[1],
                           propositions=n, high_count=high_count, middle_count=middle_count, low_count=low_count)
                for category in ("high", "middle", "low"):
                    row[category+"_pct"] = 100 * row[category+"_count"] / n if n else None
                per_text.append(row)
                groups[dataset, label].append(row)
    summary = []
    for (dataset, label), rows in groups.items():
        n = sum(r["propositions"] for r in rows)
        valid = [r for r in rows if r["propositions"]]
        result = dict(dataset=DATASETS[dataset], representation=label, texts_used=len(valid),
                      texts_total=len(rows), propositions=n)
        for category in ("high", "middle", "low"):
            count = sum(r[category+"_count"] for r in rows)
            result[category+"_count"] = count
            result[category+"_pooled_pct"] = 100 * count / n if n else None
            result[category+"_median_text_pct"] = float(np.median([r[category+"_pct"] for r in valid])) if valid else None
        summary.append(result)
    write_csv(output/"thresholds.csv", cutoffs)
    write_csv(output/"per-text.csv", per_text)
    write_csv(output/"model-summary.csv", summary)
    with gzip.open(output/"source-scores.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("dataset", "source_id", "proposition_position_1based", "highest_question_cosine"))
        for (dataset, source_id), values in sorted(scores.items()):
            writer.writerows((DATASETS[dataset], source_id, pos, float(value))
                             for pos, value in enumerate(values, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OBSERVATIONS)
    parser.add_argument("--output", type=Path, default=ROOT / "build/calculations/fig04/minilm")
    args = parser.parse_args()
    calculate(*load_inputs(args.input), args.output)
