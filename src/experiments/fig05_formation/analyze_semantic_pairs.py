"""Produce Figure 5e using only measured RACE and QuALITY records for each checkpoint."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/experiments/fig05_formation"))
import recompute_plot_tables as original

DATA = ROOT / "results/fig05-formation"
ADDED = {"q35-9b-base": "Qwen3.5-9B Base", "llama32-3b-base": "Llama 3.2-3B Base",
         "llama32-3b-it": "Llama 3.2-3B Post-training"}
CHECKPOINTS = {**original.MODELS, "q9": "Qwen3.5-9B Post-training", **ADDED}
PAIR_ORDER = ("q06-base", "q06-it", "q4-base", "q4-it", "g4-base", "g4-it",
              "q35-9b-base", "q9", "llama32-3b-base", "llama32-3b-it")
MODELS = {key: CHECKPOINTS[key] for key in PAIR_ORDER}
T975 = {8: 2.306004135204166, 9: 2.2621571628540993}


def validate_items(questions, notes, expected):
    """Match every question ID, answer key, article ID and dataset to the archived cohort."""
    q_ref = {(r["dataset"], r["doc"], r["qid"]): int(r["gold"])
             for r in questions if r["model"] == "q06-base"}
    y_ref = {(r["dataset"], r["doc"]) for r in notes if r["model"] == "q06-base"}
    if (len(q_ref) != 1690 or len(y_ref) != 500
            or Counter(k[0] for k in q_ref) != {"RACE": 479, "QuALITY": 1211}
            or Counter(ds for ds, _ in {k[:2] for k in q_ref}) != {"RACE": 144, "QuALITY": 72}
            or Counter(ds for ds, _ in y_ref) != {"RACE": 400, "QuALITY": 100}):
        raise ValueError("The original RACE/QuALITY cohort is incomplete")
    if set(k[1] for k in q_ref) & set(k[1] for k in y_ref):
        raise ValueError("An article appears on both axes")
    if {r["model"] for r in questions} != set(expected) or {r["model"] for r in notes} != set(expected):
        raise ValueError("Both axes must contain all specified checkpoints")
    for key in expected:
        qs = [r for r in questions if r["model"] == key]
        ys = [r for r in notes if r["model"] == key]
        if ({(r["dataset"], r["doc"], r["qid"]): int(r["gold"]) for r in qs} != q_ref
                or len(qs) != len(q_ref) or {(r["dataset"], r["doc"]) for r in ys} != y_ref or len(ys) != len(y_ref)):
            raise ValueError(f"Different questions, gold answers, or writing articles for {key}")
        for row in qs:
            pred, gold = int(row["pred"]), int(row["gold"])
            if pred not in range(4) or gold not in range(4) or (pred == gold) != original.boolean(row["correct"]):
                raise ValueError(f"Incorrect answer scoring: {key} {row['qid']}")
        categories = {"none", "symbols", "language_mixing", "shorthand", "telegraphic"}
        for row in ys:
            adopted = original.boolean(row["adopted"])
            empty = original.boolean(row["empty"])
            category, evidence_line = row["evidence_category"], int(row["evidence_line"])
            if (category not in categories or adopted != (category != "none") or adopted != (evidence_line > 0)
                    or evidence_line < 0 or (adopted and empty)):
                raise ValueError(f"Inconsistent recorded style evidence: {key} {row['doc']}")


def correlation(x, y):
    a, b = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    return (a * b).sum(axis=-1) / np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))


def midranks(values):
    # Round off numerical noise before assigning tied ranks to equal percentages.
    values = np.round(values, 12)
    ordered = np.sort(values, axis=-1)
    return (np.sum(ordered[..., None, :] < values[..., :, None], axis=-1)
            + .5 * np.sum(ordered[..., None, :] == values[..., :, None], axis=-1) + .5)


def fits(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(x.min() - 1, x.max() + 1, 200)
    df = len(x) - 2
    residual_sd = np.sqrt(np.sum((y - (slope * x + intercept)) ** 2) / df)
    half_width = T975[df] * residual_sd * np.sqrt(1 / len(x) + (grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    return grid, slope * grid + intercept, half_width, float(slope), float(intercept)


def analyze(questions, notes, models):
    validate_items(questions, notes, models)
    rows, (x_boot, y_boot) = original.summarize_propensity(questions, notes, models)
    x = np.array([r["semantic_pct"] for r in rows])
    y = np.array([r["inner_speech_label_pct"] for r in rows])
    _, _, _, slope, intercept = fits(x, y)
    for row in rows:
        key = row["key"]
        qs = [item for item in questions if item["model"] == key]
        ys = [item for item in notes if item["model"] == key]
        articles = defaultdict(list)
        for item in qs:
            articles[item["dataset"], item["doc"]].append(original.boolean(item["correct"]))
        for dataset in original.DATASETS:
            row[f"{dataset}_semantic_pct"] = float(100 * np.mean([np.mean(correct) for (ds, _), correct in articles.items() if ds == dataset]))
        row["reasoning_reached_token_limit"] = sum(item["reasoning_finish"] == "length" for item in qs)
        row["writing_reached_token_limit"] = sum(item["finish"] == "length" for item in ys)
        row["empty_writing_outputs"] = sum(original.boolean(item["empty"]) for item in ys)
    return rows, {"model_count": len(x), "pearson_r": float(correlation(x, y)),
                  "spearman_rho": float(correlation(midranks(x), midranks(y))),
                  "pearson_article_bootstrap_95": np.quantile(correlation(x_boot, y_boot), [.025, .975]).tolist(),
                  "spearman_article_bootstrap_95": np.quantile(correlation(midranks(x_boot), midranks(y_boot)), [.025, .975]).tolist(),
                  "x_questions": 1690, "x_articles": 216, "y_articles": 500,
                  "bootstrap_scope": "5,000 stratified article resamples per axis, shared across checkpoints in a fixed model set.",
                  "slope": slope, "intercept": intercept, "fit_band": "95% OLS mean-response t interval across checkpoints",
                  "fit_df": len(x) - 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/calculations/fig05/semantic-reading")
    args = parser.parse_args()
    questions = original.read_csv(DATA / "semantic-reading/semantic-items.csv")
    notes = original.read_csv(DATA / "semantic-reading/adoption-articles.csv")
    rows, stats = analyze(questions, notes, MODELS)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    original.write_csv(out / "figure-source-data.csv", rows)
    (out / "relationship.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
