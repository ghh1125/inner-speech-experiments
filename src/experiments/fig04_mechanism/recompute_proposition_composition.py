"""Read the paired reference flags and MiniLM scores used for Figure 4c–d."""
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATASETS = {"quality": "QuALITY", "syncontextqa": "SynContextQA", "locomo": "LoCoMo", "longbench-v2": "LongBench v2"}
MODELS = {"NL": "Natural language", "gpt-5.6-luna": "GPT 5.6 Luna",
          "deepseek-v4.1-flash": "DeepSeek V4.1 Flash", "qwen3.8-flash": "Qwen3.8-Flash",
          "glm-5.3-flash": "GLM 5.3 Flash", "minimax-m3": "MiniMax M3",
          "Doubao-Seed-2.1": "Doubao Seed 2.1 Pro", "gpt-6.1-terra": "GPT 6.1 Terra"}
OBSERVATIONS = ROOT / "results/fig04-mechanism/minilm/observations.npz"


def load_inputs(path=OBSERVATIONS):
    """Align each text's model masks with its per-proposition cosine scores."""
    with np.load(path, allow_pickle=False) as data:
        keys = list(zip(data["dataset"].tolist(), data["source_id"].tolist(), strict=True))
        names = data["models"].tolist()
        sizes, bits = data["lengths"], data["bits"]
        retained, maxima = data["retained"], data["cosine"]
    if (names != list(MODELS) or len(set(keys)) != len(keys)
            or {ds for ds, _ in keys} != set(DATASETS)
            or sizes.shape != (len(keys),) or sizes.dtype.kind not in "iu"
            or np.any(sizes < 0) or bits.shape != (len(keys), len(names))
            or bits.dtype.kind not in "iu" or np.any(bits <= 0)):
        raise ValueError("Invalid text cohort, reference lengths or bit counts")
    n = int(sizes.sum())
    if (maxima.shape != (n,) or not np.isfinite(maxima).all() or np.any(np.abs(maxima) > 1)
            or retained.shape != (len(names), n) or retained.dtype != bool
            or not retained[names.index("NL")].all()):
        raise ValueError("Misaligned reference masks or invalid MiniLM maxima")
    masks, scores = {}, {}
    start = 0
    for i, key in enumerate(keys):
        end = start + int(sizes[i])
        masks[key] = {m: (retained[j, start:end], int(bits[i, j])) for j, m in enumerate(names)}
        scores[key] = maxima[start:end]
        start = end
    return masks, scores


def write_csv(path, rows, compressed=False):
    opener = gzip.open if compressed else open
    with opener(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
