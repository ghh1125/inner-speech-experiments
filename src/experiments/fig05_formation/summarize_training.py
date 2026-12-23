"""Verify the checkpoint event indicators, paired news labels and hidden vectors for 5a–d."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/fig05-formation"
OUT = ROOT / "build/calculations/fig05"
sys.path.insert(0, str(ROOT / "plotting/fig05-formation"))
from plot_nonenglish_response_incidence import read_observations, checkpoint_rates
from plot_representation_cases_3d import coordinates
from analyze_semantic_pairs import MODELS


def incidences():
    source = DATA / "training"
    observations = read_observations(source, matched=False)
    rates = checkpoint_rates(observations).rename(columns={"responses": "n_outputs"})
    rates.to_csv(OUT / "language-rates.csv", index=False)
    marks = pd.read_csv(source / "output-symbol-indicators.csv.gz")
    key = ["branch", "additional_tokens"]
    if marks.duplicated(key + ["concept_id"]).any() or len(marks) != 1378 * 18:
        raise ValueError("Expected 18 complete symbol checkpoints")
    result = []
    for (branch, tokens), group in marks.groupby(key):
        if len(group) != 1378 or set(group.concept_id) != set(observations.index):
            raise ValueError("The symbol cohort changed across checkpoints")
        for family in ("emoji", "math"):
            labels = group[[f"{family}_observed", f"{family}_unresolved"]]
            if not labels.isin([0, 1]).all().all() or (labels.sum(axis=1) > 1).any():
                raise ValueError("Invalid event indicator")
            pos, unresolved = labels.sum()
            result.append(dict(branch=branch, additional_tokens=tokens, family=family,
                               n_outputs=len(group), n_positive=pos, n_unresolved=unresolved,
                               observed_pct=100*pos/len(group), upper_pct=100*(pos+unresolved)/len(group)))
    pd.DataFrame(result).to_csv(OUT / "symbol-rates.csv", index=False)


def paired_news():
    table = pd.read_csv(DATA / "posttraining-news-extension/paired-article-labels.csv")
    if (table.source_sha256.nunique() != 1500 or table.case_id.nunique() != 1500
            or table.language.value_counts().to_dict() != {"en": 500, "zh": 500, "ja": 500}
            or not table[list(MODELS)].isin([0, 1]).all().all()):
        raise ValueError("News comparison requires paired binary labels on 1,500 distinct articles")
    if len(table) != 1500 or table[list(MODELS)].isna().any().any():
        raise ValueError("Expected all ten labels for each of the 1,500 articles")
    rows = []
    for key, label in MODELS.items():
        model, stage = label.rsplit(" ", 1)
        for lang in ("all", "en", "zh", "ja"):
            labels = table[key] if lang == "all" else table.loc[table.language == lang, key]
            rows.append(dict(model=model, stage=stage, model_key=key, language=lang,
                             n=len(labels), adopted_n=labels.sum(), percent=100*labels.mean()))
    pd.DataFrame(rows).to_csv(OUT / "news.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    incidences()
    paired_news()
    # The underlying distances use all twelve layers. PCA only supplies display coordinates.
    concepts, panels = coordinates(OUT)
    if len(concepts) != 8 or not np.isfinite([p[2] for p in panels]).all():
        raise ValueError("Incomplete representation pairs")
