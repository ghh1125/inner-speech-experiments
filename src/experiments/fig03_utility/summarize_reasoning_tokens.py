"""Calculate reasoning-token statistics from paired, recorded API usage."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/fig03-utility/reasoning-per-question.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "build/calculations/fig03/reasoning-boxplot-statistics.csv")
    args = parser.parse_args()
    groups = defaultdict(list)
    seen = set()
    with args.input.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["in_five_model_figure"] != "True":
                continue
            identity = tuple(row[k] for k in ("dataset", "question_id", "model"))
            if identity in seen:
                raise ValueError(f"Duplicate paired observation: {identity}")
            seen.add(identity)
            for field, label in (("natural_language", "Natural language"), ("inner_speech", "Inner speech")):
                value = int(row[field])  # Missing usage is never converted into zero.
                if value < 0:
                    raise ValueError("Negative reasoning-token count")
                groups[row["model"], row["dataset"], label].append(value)
    rows = []
    for (model, dataset, condition), values in groups.items():
        v = np.asarray(values)
        q1, median, q3 = np.percentile(v, [25, 50, 75])
        # The whiskers span all recorded counts, including zeros and the long tail.
        rows.append(dict(model=model, dataset=dataset, condition=condition,
                         paired_questions=len(v), mean=v.mean(), q1=q1, median=median, q3=q3,
                         lower_whisker=int(v.min()), upper_whisker=int(v.max()),
                         maximum=int(v.max()), zero_count=int((v == 0).sum())))
    if not rows:
        raise ValueError("No paired observations selected")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} groups from {len(seen)} paired questions to {args.output}")


if __name__ == "__main__":
    main()
