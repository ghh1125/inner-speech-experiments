"""Recompute token composition, matched reference counts, density and quartiles."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from proposition_similarity_quartiles import calculate
from recompute_proposition_composition import DATASETS, MODELS, load_inputs, write_csv

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/fig04-mechanism"
OUT = ROOT / "build/calculations/fig04"


def word_shares():
    counts = pd.read_csv(DATA / "word-class-per-document.csv")
    identity = ["dataset", "source_id_sha256"]
    if counts.duplicated(identity + ["model"]).any():
        raise ValueError("Duplicate per-document word counts")
    records = []
    for dataset, label in DATASETS.items():
        subset = counts[counts.dataset == dataset]
        ref = set(subset.loc[subset.model == "NL", "source_id_sha256"])
        shares = {}
        for key in MODELS:
            group = subset[subset.model == key]
            if not ref or set(group.source_id_sha256) != ref:
                raise ValueError(f"Incomplete word-class pairs for {dataset}/{key}")
            # Counts are pooled first. Punctuation does not enter this denominator.
            totals = group[["word_content", "word_function", "emoji", "other_symbol"]].sum()
            values = np.array([totals.word_content + totals.emoji, totals.word_function, totals.other_symbol])
            shares[key] = 100 * values / values.sum()
            if key == "NL":
                continue
            row = dict(dataset=label, model=MODELS[key], documents=len(ref))
            for prefix, vector, unit in [("natural", shares["NL"], "pct"), ("inner_speech", shares[key], "pct"),
                                         ("change", shares[key] - shares["NL"], "pp")]:
                for kind, value in zip(("content_words_plus_emoji", "function_words", "other_symbols"), vector):
                    row[f"{prefix}_{kind}_{unit}"] = round(value, 6)
            records.append(row)
    return records


def references():
    masks, maxima = load_inputs()
    calculate(masks, maxima, OUT / "minilm")
    scores = pd.read_csv(OUT / "minilm/source-scores.csv.gz")
    groups = scores.groupby(["dataset", "source_id"])
    expected = {(DATASETS[ds], source) for (ds, source), group in masks.items() if len(group["NL"][0])}
    if set(groups.groups) != expected:
        raise ValueError("Question score and source cohorts differ")
    relative, quartiles, lengths = [], [], []
    for ds, label in DATASETS.items():
        by_doc = {source: data for (d, source), data in masks.items() if d == ds}
        source_bytes = [data["NL"][1] / 8 for data in by_doc.values()]
        lengths.append(dict(dataset=label, documents=len(by_doc), mean_input_kB=np.mean(source_bytes) / 1000))
        by_model = {model: [] for model in MODELS}
        for source, data in by_doc.items():
            if not len(data["NL"][0]):
                continue
            items = groups.get_group((label, source)).sort_values("proposition_position_1based")
            values = items.highest_question_cosine.to_numpy()
            if (not np.array_equal(items.proposition_position_1based, np.arange(1, len(data["NL"][0]) + 1))
                    or not np.isfinite(values).all() or np.max(np.abs(values)) > 1):
                raise ValueError(f"Bad order or scores for {source}")
            for model in MODELS:
                by_model[model].append(values[data[model][0]])
        for model, name in MODELS.items():
            # Mean of within-text densities. Each document receives equal weight.
            counts, density = zip(*[(mask.sum(), 1000 * mask.sum() / bits)
                                    for mask, bits in (data[model] for data in by_doc.values())])
            q, d = np.mean(counts), np.mean(density)
            x = np.concatenate(by_model[model])
            if model == "NL":
                baseline_q, baseline_d = q, d
                bandwidth = np.std(x, ddof=1) * len(x) ** (-.2)
            relative.append(dict(dataset=label, model=name, mean_propositions_per_context=q,
                                 mean_propositions_per_kbit=d, source_mean_propositions_per_context=baseline_q,
                                 source_mean_propositions_per_kbit=baseline_d, count_percent_of_source=100*q/baseline_q,
                                 density_multiple_of_source=d/baseline_d))
            lo, hi = np.quantile(x, [.25, .75], method="linear")
            quartiles.append(dict(dataset=label, model=name, propositions=len(x), p25=lo, p75=hi,
                                  kde_bandwidth=bandwidth))
    return relative, quartiles, lengths


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    examples = json.loads((DATA / "illustrative-word-units.json").read_text(encoding="utf-8"))
    totals = []
    for ex in examples:
        counts = Counter(kind for _, kind in ex["units"])
        totals.append(dict(language=ex["language"], condition=ex["condition"],
                           content=counts["content"], function=counts["function"]))
    write_csv(OUT / "examples.csv", totals)
    write_csv(OUT / "word-class-changes.csv", word_shares())
    relative, quartiles, lengths = references()
    write_csv(OUT / "relative-references.csv", relative)
    write_csv(OUT / "quartiles.csv", quartiles)
    write_csv(OUT / "source-lengths.csv", lengths)


if __name__ == "__main__":
    main()
