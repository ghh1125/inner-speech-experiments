"""Shared item aggregation and paired bootstrap calculations for Figure 5e."""
import csv
from collections import defaultdict

import numpy as np

MODELS = {
    "q06-base": "Qwen3-0.6B Base", "q06-it": "Qwen3-0.6B Post-training",
    "q4-base": "Qwen3-4B Base", "q4-it": "Qwen3-4B Post-training",
    "g4-base": "Gemma 3-4B Base", "g4-it": "Gemma 3-4B Post-training",
    "q9": "Qwen3.5-9B", "q27": "Qwen3.8-27B",
}
DATASETS = ("RACE", "QuALITY")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def boolean(value):
    if value not in ("True", "False"):
        raise ValueError(f"Invalid boolean: {value!r}")
    return value == "True"


def article_matrix(records, value_field, question_level=False, models=MODELS):
    """Preserve released article order to reproduce the original bootstrap draws."""
    grouped = defaultdict(list)
    seen = set()
    order = {}
    first_model = next(iter(models))
    for record in records:
        model, dataset, doc = (record[k] for k in ("model", "dataset", "doc"))
        if model not in models or dataset not in DATASETS:
            raise ValueError("Unknown model or dataset")
        identity = (model, dataset, record["qid"] if question_level else doc)
        if identity in seen:
            raise ValueError(f"Duplicate observation: {identity}")
        seen.add(identity)
        grouped[model, dataset, doc].append(boolean(record[value_field]))
        if model == first_model:
            order.setdefault((dataset, doc), None)
    docs = list(order)
    expected = {(m, ds, doc) for m in models for ds, doc in docs}
    if set(grouped) != expected:
        raise ValueError("The model cohorts do not contain the same articles")
    matrix = np.array([[np.mean(grouped[m, ds, doc]) for ds, doc in docs] for m in models])
    return docs, matrix


def summarize_propensity(questions, labels, models):
    """Return model scores and the original shared article-bootstrap draws for each axis."""
    for model in models:
        if sum(r["model"] == model for r in questions) != 1690:
            raise ValueError(f"Expected 1,690 semantic questions for {model}")
        for dataset, n in (("RACE", 400), ("QuALITY", 100)):
            if sum(r["model"] == model and r["dataset"] == dataset for r in labels) != n:
                raise ValueError(f"Incomplete generation cohort: {model}/{dataset}")
    xdocs, x = article_matrix(questions, "correct", question_level=True, models=models)
    ydocs, y = article_matrix(labels, "adopted", models=models)
    if {doc for _, doc in xdocs} & {doc for _, doc in ydocs}:
        raise ValueError("Semantic and generation articles overlap")

    # First average questions within an article, then articles within a dataset.
    # The final score gives RACE and QuALITY equal weight on each axis.
    means = []
    intervals = []
    bootstrap = []
    rng = np.random.default_rng(20261127)
    for docs, matrix in ((xdocs, x), (ydocs, y)):
        by_dataset = {}
        boot = np.zeros((5000, len(models)))
        for dataset in DATASETS:
            indices = np.array([i for i, (ds, _) in enumerate(docs) if ds == dataset])
            by_dataset[dataset] = matrix[:, indices].mean(axis=1)*100
            draws = rng.choice(indices, size=(len(boot), len(indices)), replace=True)
            boot += matrix[:, draws].mean(axis=-1).T*100/len(DATASETS)
        means.append(sum(by_dataset.values())/len(DATASETS))
        intervals.append(np.quantile(boot, [.025, .975], axis=0))
        bootstrap.append(boot)
    rows = []
    for m, (key, model) in enumerate(models.items()):
        entry = dict(key=key, model=model, semantic_pct=means[0][m],
                     inner_speech_label_pct=means[1][m], labeled_notes=len(ydocs),
                     positive_labels=int(y[m].sum()), unparsed_notes=0,
                     label_ci_low=intervals[1][0, m], label_ci_high=intervals[1][1, m],
                     semantic_ci_low=intervals[0][0, m], semantic_ci_high=intervals[0][1, m])
        for dataset in DATASETS:
            indices = [i for i, (ds, _) in enumerate(ydocs) if ds == dataset]
            entry.update({f"{dataset}_adoption_pct": y[m, indices].mean()*100,
                          f"{dataset}_positive_labels": int(y[m, indices].sum()),
                          f"{dataset}_labeled_notes": len(indices)})
        rows.append(entry)
    return rows, bootstrap
