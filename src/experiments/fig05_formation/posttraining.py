"""Recover the two independent article cohorts and run the paired local evaluations."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from collections import Counter
from pathlib import Path

from src.experiments.core import (
    PROMPT, atomic, dump, lines, module, read, require, require_modules, rows, sha, table,
)
from .formation import EXP
from src.data.inputs import long_texts, xlsum
from src.experiments.native import check_hashes, check_model, cuda, files, gpu_env, launch

STUDY = EXP / "semantic-ability-inner-speech/measured"
NEWS = EXP / "pawsx-neutral-news"
MODELS = {
    "q06-base": "qwen3-0.6b-base",
    "q06-it": "qwen3-0.6b",
    "q4-base": "qwen3-4b-base",
    "q4-it": "qwen3-4b",
    "g4-base": "gemma-3-4b-pt",
    "g4-it": "gemma-3-4b-it",
    "q9": "Qwen3.5-9B",
    "q35-9b-base": "qwen3.5-9b-base",
    "llama32-3b-base": "llama-3.2-3b-base",
    "llama32-3b-it": "llama-3.2-3b-it",
}
JUDGE = "Qwen3.5-4B"


def serialize(data, sort=True):
    return "".join(json.dumps(d, ensure_ascii=False, sort_keys=sort) + "\n" for d in data)


def news(ctx):
    articles = []
    inputs = []
    for lang, name, records in [
        ("en", "cnn-dailymail", long_texts(ctx.raw, "cnn-dailymail", 500)),
        ("zh", "xlsum", xlsum(ctx.raw, "Chinese", 500)),
        ("ja", "xlsum", xlsum(ctx.raw, "Japanese", 500)),
    ]:
        require(len(records) == 500, f"Wrong news cohort for {lang}")
        for uid, source in records.items():
            case = f"{name}-{lang}-{uid}"
            identity = dict(case_id=case, language=lang, dataset=name, source_id=uid)
            articles.append(
                dict(identity, source=source, source_sha256=sha(source), case_id_sha256=sha(case))
            )
            inputs.append(
                dict(identity, text=source, text_sha256=sha(source), user_content=PROMPT + "\\n\\n" + source)
            )
    require(len({r["case_id"] for r in articles}) == 1500, "Duplicate news cases")
    return serialize(articles), serialize(inputs)


def reading(ctx):
    """Select the disjoint reading and writing articles from RACE and QuALITY."""
    with tempfile.TemporaryDirectory() as work:
        prep = module("read_sources", STUDY / "prepare_study.py")
        prep.ROOT = Path(work)
        prep.DATA = ctx.raw / "race"
        prep.QUALITY = ctx.raw / "quality/data/v1.0.1"
        with contextlib.redirect_stdout(io.StringIO()):
            prep.main()
        return expand(prep)


def expand(prep):
    archive = prep.ROOT
    xfile = archive / "study/test-x.jsonl"
    check_hashes({xfile: "16ddc6f0829c259709fff987a2d93ebb7ee2ec39cafe79abe03c632d600edb46"})
    x = list(lines(xfile))
    require(len(x) == 216 and sum(len(r["questions"]) for r in x) == 1690, "Wrong reading cohort")
    used = {
        d["doc"]
        for s in ("dev-x", "test-x", "dev-y", "test-y")
        for d in lines(archive / "study" / (s + ".jsonl"))
    }
    y = list(lines(archive / "study/test-y.jsonl"))
    for ds, split, target in [("RACE", "test", 400), ("QuALITY", "dev", 100)]:
        candidates = [r for r in prep.load(ds, split, Counter()) if r["doc"] not in used]
        candidates.sort(key=lambda d: sha("fig5g-adoption-expand-v1" + d["doc"]))
        added = candidates[: target - sum(r["dataset"] == ds for r in y)]
        y.extend(added)
        used.update(d["doc"] for d in added)
    data = serialize(y)
    require(
        sha(data) == "bb1ad9875239ef27cb8724188f7d7ff9f12011b1af9b25afb0e0283e0da3d6b6",
        "Expanded writing cohort does not match the 500 frozen articles",
    )
    require(len({d["doc"] for d in x + y}) == 716, "An article appears on both axes")
    return xfile.read_text(encoding="utf-8"), data


def check_host_memory():
    """Mirror the measured worker's load-time guard before preparing either cohort."""
    path = Path("/proc/meminfo")
    require(path.is_file(), "Panels 5d and 5e need a Linux GPU host with /proc/meminfo")
    available = next(
        (int(line.split()[1]) for line in path.read_text().splitlines() if line.startswith("MemAvailable:")),
        None,
    )
    require(available is not None, "Cannot read MemAvailable from /proc/meminfo")
    require(
        available >= 64 * 1024**2,
        f"Need 64 GiB of available host RAM, found {available / 1024**2:.1f} GiB",
    )


def prepare(ctx, panel):
    require(not ctx.limit, f"{panel} requires the full paired cohort. Omit --limit.")
    require_modules("pyarrow", "torch", "vllm", "transformers", "tokenizers")
    check_host_memory()
    cuda(ctx, free_fraction=0.62 if panel == "5d" else 0.52 + 0.025)
    if panel == "5d":
        data = news(ctx)
        title = "1,500 paired news articles × 10 checkpoints"
    else:
        data = reading(ctx)
        title = "1,690 questions and 500 disjoint writing articles × 10 checkpoints"
    models = ctx.models.resolve()
    dirs = [models / m for m in [*MODELS.values(), JUDGE]]
    files([m / name for m in dirs for name in ("config.json", "tokenizer.json")])
    for path in dirs:
        check_model(path)
    import vllm  # noqa: F401

    def run():
        out = ctx.out(panel)

        def child(action, key="all"):
            launch(
                "-m",
                "src.experiments.fig05_formation.paired_worker",
                out,
                models,
                action,
                key,
                extra={**gpu_env(), "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "FIG5G_FAST": "1"},
            )

        if panel == "5d":
            atomic(out / "news.jsonl", data[0])
            atomic(out / "inputs.jsonl", data[1])
            for key in MODELS:
                child("news", key)
            child("news-judge")
            return aggregate_news(out)
        atomic(out / "study/test-x.jsonl", data[0])
        atomic(out / "study/test-y.jsonl", data[1])
        for key in MODELS:
            child("answer", key)
            child("write", key)
        child("judge")
        child("export")
        return aggregate_reading(out)

    return ctx.job(panel, title, [], None, run)


def aggregate_news(out):
    indexed = {
        r["case_id"]: dict(case_id=r["case_id"], language=r["language"], source_sha256=r["source_sha256"])
        for r in lines(out / "news.jsonl")
    }
    stats = []
    for k in MODELS:
        labels = list(lines(out / "labels" / (k + ".jsonl")))
        require(
            len(labels) == len(indexed) == 1500 and {r["case_id"] for r in labels} == set(indexed),
            f"Missing or duplicate articles for {k}",
        )
        for r in labels:
            row = indexed[r["case_id"]]
            require(
                r["model_key"] == k
                and type(r["adopted"]) == bool
                and all(r[f] == row[f] for f in ("language", "source_sha256")),
                "Invalid paired label",
            )
            row[k] = int(r["adopted"])
        for lang in ("all", "en", "zh", "ja"):
            values = [r[k] for r in indexed.values() if lang == "all" or r["language"] == lang]
            stats.append(
                dict(
                    model_key=k,
                    language=lang,
                    n=len(values),
                    adopted_n=sum(values),
                    percent=100 * sum(values) / len(values),
                )
            )
    table(out / "paired-article-labels.csv", indexed.values())
    table(out / "news.csv", stats)
    return dict(articles=len(indexed), checkpoints=len(MODELS))


def aggregate_reading(out):
    analysis = module("reading_inference", EXP / "analyze_semantic_pairs.py")
    questions = []
    x = list(lines(out / "study/test-x.jsonl"))
    for key in MODELS:
        for doc in x:
            for q in doc["questions"]:
                r = read(out / "reasoned-native/readout/test" / key / (q["qid"] + ".json"))
                require(
                    (r["model"], r["dataset"], r["doc"], r["gold"], r["qid"])
                    == (key, doc["dataset"], doc["doc"], q["gold"], q["qid"]),
                    "Wrong reading answer",
                )
                questions.append(
                    {
                        k: r[k]
                        for k in (
                            "model",
                            "dataset",
                            "doc",
                            "qid",
                            "gold",
                            "pred",
                            "correct",
                            "reasoning_finish",
                        )
                    }
                )
    table(out / "semantic-items.csv", questions)
    items = rows(out / "semantic-items.csv")
    notes = rows(out / "adoption-articles.csv")
    data, stats = analysis.analyze(items, notes, analysis.MODELS)
    table(out / "figure-source-data.csv", data)
    dump(out / "relationship.json", stats)
    return dict(checkpoints=len(MODELS), questions=len(items), notes=len(notes))
