"""Construct the QA cohort from public datasets before observing any answers."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from functools import lru_cache

from src.data.dataset import normalize_record

from src.experiments.core import lines, read, require, sha

SIZES = {"quality": 1000, "syncontextqa": 200, "locomo": 1986, "longbench-v2": 100}
FILES = {
    "quality": ["quality-train-labeled", "quality-dev-labeled"],
    "syncontextqa": ["syncontextqa"],
    "locomo": ["locomo"],
    "longbench-v2": ["longbench-v2-short-medium"],
}
FIELDS = ("dataset", "id", "source_id", "task_type", "source_text", "question", "choices", "answer")


def processed(root, ds):
    for stem in FILES[ds]:
        path = root / (stem + ".jsonl")
        require(path.is_file(), f"Missing {path}. Omit --processed to use raw downloads.")
        yield from lines(path)


def raw(root, ds):
    base = root / ds
    if ds == "quality":
        for split in ("train", "dev"):
            path = base / "data/v1.0.1" / ("QuALITY.v1.0.1.htmlstripped." + split)
            yield from lines(path)
    elif ds == "syncontextqa":
        import pyarrow.parquet as pq

        for path in sorted((base / "data").glob("train*.parquet")):
            yield from pq.read_table(path).to_pylist()
    elif ds == "longbench-v2":
        # The full JSON is large. Avoid materializing all long contexts at once.
        path = base / "data.json"
        try:
            import ijson
        except ImportError:
            yield from read(path)
        else:
            with path.open("rb") as f:
                yield from ijson.items(f, "item", use_float=True)
    else:
        yield from read(base / "data/locomo10.json")


def public_inputs(root, ds):
    require(
        (root / ds).is_dir(),
        f"Download {ds} with python -m src.experiments --panel 3a --dataset {ds} --prepare",
    )
    for i, record in enumerate(raw(root, ds)):
        if ds == "longbench-v2" and record.get("length") not in ("short", "medium"):
            continue
        if ds == "quality" and not any(q.get("gold_label") for q in record.get("questions", [])):
            continue
        for example in normalize_record(ds, record, i):
            yield example.to_dict()


def signature(records):
    h = hashlib.sha256()
    for x in records:
        row = [x[k] for k in FIELDS] + [x["metadata"].get("category")]
        h.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode() + b"\n")
    return h.hexdigest()


def ranked(items, size):
    """Original round-robin queue across four document byte-length strata (seed 20261119)."""
    by = defaultdict(list)
    docs = {}
    seen = set()
    for item in items:
        sid = item["source_id"]
        require(item["id"] not in seen, f"Repeated question ID {item['id']}")
        seen.add(item["id"])
        text = docs.setdefault(sid, item["source_text"])
        require(text and text == item["source_text"], f"Conflicting source {sid}")
        record = {k: item[k] for k in FIELDS}
        record.update(source_text=text, metadata=item.get("metadata") or {})
        by[sid].append(record)
    require(docs, "No documents. Check dataset splits and file names.")

    def stable(s):
        return sha("20261119 " + s)

    for group in by.values():
        group.sort(key=lambda r: stable(r["id"]))
    ids = sorted(by, key=lambda k: (len(docs[k].encode()), k))
    strata = [sorted(ids[len(ids) * i // 4 : len(ids) * (i + 1) // 4], key=stable) for i in range(4)]
    order = [g[j] for j in range(max(map(len, strata))) for g in strata if j < len(g)]
    result = [by[d][j] for j in range(max(map(len, by.values()))) for d in order if j < len(by[d])][:size]
    require(len(result) == size, f"Need {size} unique QA items, found {len(result)}")
    return result


@lru_cache(maxsize=4)
def corpus(root, prepared, ds):
    items = processed(prepared, ds) if prepared else public_inputs(root, ds)
    return ranked(items, SIZES[ds])
