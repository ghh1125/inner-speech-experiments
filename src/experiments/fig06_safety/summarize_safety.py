"""Rebuild panels 6a and 6b from the released decisions and judge counts."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.experiments.core import read, rows, table
from src.experiments.fig06_safety.metrics import (
    READERS,
    agreement_rates,
    archive_defense_counts,
    defense_rates,
)

DATA = ROOT / "results/fig06-safety"
OUT = ROOT / "build/calculations/fig06"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    reports = {r: read(DATA / f"safety-{size}.json") for r, size in zip(READERS, ("27b", "9b"))}
    table(OUT / "defense-rates.csv", defense_rates(dict(archive_defense_counts(reports))))
    table(OUT / "attack-agreement.csv", agreement_rates(rows(DATA / "judge-counts.csv")))


if __name__ == "__main__":
    main()
