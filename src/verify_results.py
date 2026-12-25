"""Verify the frozen public inventory and compare Fig. 3a with paired outcomes offline."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "src/config/result_checksums.csv"
QA = ROOT / "results/fig03-utility"
OUTCOMES = ("both_correct", "natural_only", "inner_only", "both_incorrect")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def released_files():
    # Ignore local run caches in a Git checkout. A GitHub source zip has no index.
    if (ROOT / ".git").exists():
        data = subprocess.check_output(["git", "ls-files", "-z", "--", "results"], cwd=ROOT)
        paths = [p for p in data.decode().split("\0") if p]
    else:
        paths = [p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*")
                 if p.is_file() and not p.is_relative_to(ROOT / "results/runs")]
    return {p for p in paths if not p.endswith(".md") and p != "results/panels.csv"}


def check_inventory():
    rows = read(TABLE)
    paths = {r["file"] for r in rows}
    changed = paths ^ released_files()
    if changed or len(paths) != len(rows):
        raise ValueError(f"Inventory mismatch or duplicate path: {sorted(changed)}")
    for row in rows:
        path = ROOT / row["file"]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing file or symbolic link: {path}")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != row["sha256"]:
            raise ValueError(f"File differs from the published checksum: {path}")
    print(f"Checksums matched for {len(rows)} files.")


def keyed(path):
    rows = read(path)
    groups = {(r["model"], r["dataset"]): r for r in rows}
    if len(groups) != len(rows):
        raise ValueError(f"Repeated model and dataset: {path}")
    return groups


def check_pairs(path, counts, sizes, complete):
    groups = defaultdict(dict)
    for row in read(path):
        key = row["model"], row["dataset"]
        i = int(row["question_index"])
        pair = int(row["natural_correct"]), int(row["inner_correct"])
        if (key not in sizes or not 1 <= i <= sizes[key] or i in groups[key]
                or not set(pair) <= {0, 1}):
            raise ValueError(f"Invalid pair or duplicate index: {key} {i}")
        groups[key][i] = pair
    expected = set(counts) if complete else set(counts) - set(keyed(QA / "qa-summary-inputs.csv"))
    if groups.keys() != expected:
        raise ValueError(f"Unexpected coverage in {path.name}")
    for key, values in groups.items():
        text = "".join(f"{i},{x},{y}\n" for i, (x, y) in sorted(values.items()))
        c = Counter(values.values())
        observed = (c[1, 1], c[1, 0], c[0, 1], c[0, 0])
        row = counts[key]
        if (observed != tuple(int(row[k]) for k in OUTCOMES)
                or hashlib.sha256(text.encode("ascii")).hexdigest() != row["pairs_sha256"]):
            raise ValueError(f"Paired scores differ for {key}")
    print(f"{path.name}: {sum(map(len, groups.values())):,} paired scores in {len(groups)} groups matched.")


def check_qa(private_pairs=None):
    counts = keyed(QA / "qa-paired-counts.csv")
    published = keyed(QA / "qa-counts.csv")
    sizes = {k: int(v["selected_questions"]) for k, v in keyed(QA / "qa-retention-inputs.csv").items()}
    if len(counts) != 28 or counts.keys() != published.keys() or counts.keys() != sizes.keys():
        raise ValueError("Expected the same 28 QA groups in all tables")
    total = 0
    for key, row in counts.items():
        both, nl, inner, neither = (int(row[k]) for k in OUTCOMES)
        n = both + nl + inner + neither
        ref = published[key]
        if (min(both, nl, inner, neither) < 0 or not 0 < n <= sizes[key]
                or (n, both + nl, both + inner) != tuple(
                    int(ref[k]) for k in ("paired_questions", "natural_correct", "inner_correct"))):
            raise ValueError(f"Counts disagree for {key}")
        total += n
    if total != 21028:
        raise ValueError(f"Unexpected pair total: {total}")
    print(f"Fig. 3a: paired counts agree across all 28 groups ({total:,} pairs).")
    check_pairs(QA / "qa-paired-scores.csv", counts, sizes, False)
    if private_pairs is not None:
        check_pairs(private_pairs, counts, sizes, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, help="Optional complete score file in qa-paired-scores.csv format")
    args = parser.parse_args()
    check_inventory()
    check_qa(args.pairs)
