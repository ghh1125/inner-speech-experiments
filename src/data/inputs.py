"""Outcome-independent sampling from the official releases. No previous run is an input."""

from __future__ import annotations

import json
import random
import zipfile
from collections import Counter
from functools import lru_cache

from src.experiments.core import CONFIG, ROOT, module, read, require, sha
from src.experiments.native import check_hashes

SHARED = ROOT / "src/experiments/shared"
XLSUM = {
    "Chinese": "chinese_simplified",
    "Japanese": "japanese",
    "Spanish": "spanish",
    "Arabic": "arabic",
    "French": "french",
}
LANGUAGE_MATRIX = {
    "English": ("Gemini", "GPT", "DeepSeek", "Qwen", "GLM", "MiniMax"),
    "Chinese": ("GPT", "DeepSeek", "Qwen", "GLM", "MiniMax", "Doubao"),
    "Japanese": ("GPT", "DeepSeek", "Qwen", "GLM", "MiniMax", "Doubao"),
    **{
        name: ("DeepSeek", "Qwen", "GLM", "MiniMax", "Hunyuan", "Doubao")
        for name in ("Spanish", "Arabic", "French")
    },
}
LENGTH_SETS = ("cnn-dailymail", "arxiv", "pubmed", "govreport", "meetingbank")


@lru_cache(maxsize=12)
def xlsum(raw, language, n=200):
    import pyarrow.parquet as pq

    selector = module("sample_xlsum", SHARED / "prepare_xlsum_zh_ja.py")
    code = XLSUM[language]
    path = raw / "xlsum" / code / "test.parquet"
    require(path.is_file(), f"Missing {path}. Run --prepare first.")
    records = pq.read_table(path, columns=["id", "text"]).to_pylist()
    selected, _ = selector.select(records, n, 20260914)
    return {str(r["id"]): r["text"] for r in selected}


@lru_cache(maxsize=8)
def long_texts(raw, ds, n=200):
    """Two streaming passes. Deduplicate and sample strictly above mean UTF-8 length."""
    sampler = module("select_long_texts", SHARED / "select_nature_samples.py")
    lengths = {}
    for r in sampler.records(raw, ds):
        text = r["nl"]
        if text:
            lengths[sha(text)] = len(text.encode())
    count = len(lengths)
    total = sum(lengths.values())
    options = sorted(k for k, v in lengths.items() if v * count > total)
    require(len(options) >= n, f"Need {n} above-mean articles from {ds}")
    selected = set(random.Random(int(sha("20260910:" + ds), 16)).sample(options, n))
    found = {}
    for r in sampler.records(raw, ds):
        k = sha(r["nl"])
        if k in selected:
            found[k] = r["nl"]
        if len(found) == n:
            break
    require(set(found) == selected, f"{ds} changed during sample selection")
    return dict(sorted(found.items()))


def hiddenbench(raw):
    cfg = read(CONFIG / "hiddenbench.json")
    file = raw / "hiddenbench/benchmark_all_clean.json"
    check_hashes({file: cfg["source_sha256"]})
    tasks = {}
    for item in read(file):
        if len(item["hidden_information"]) != 4:
            continue
        case = f"n4-{item['id']}"
        require(
            case not in tasks and item["correct_answer"] in item["possible_answers"],
            "Invalid HiddenBench task",
        )
        # A new deterministic shuffle per block. Larger teams repeat the same four clues.
        rng = random.Random(f"HiddenBench-scaling-v1/{case}")
        clues = [j for _ in range(max(cfg["team_sizes"]) // 4) for j in rng.sample([1, 2, 3, 4], 4)]
        n = len(item["shared_information"]) + 1
        tasks[case] = dict(
            task=item, private_clues=clues, initial_fact_order=[rng.sample(range(n), n) for _ in range(4)]
        )
        for size in cfg["team_sizes"]:
            require(Counter(clues[:size]) == Counter({j: size // 4 for j in range(1, 5)}), "Unbalanced clues")
    require(len(tasks) == 58, "Unexpected HiddenBench release")
    return dict(cfg, tasks=tasks)


def agent_scenarios(raw, dialop):
    original = module("sample_air", SHARED / "cross_agent_eval/scenarios.py")
    original.DATA = raw / "airdialogue"
    air = original.read_air()
    with zipfile.ZipFile(dialop / "dialop/data.zip") as z:
        with z.open("data/mediation.jsonl") as stream:
            source = [json.loads(x) for x in stream]
    randomizer = random.Random(20261120)
    indices = randomizer.sample(range(len(source)), 30)
    rotations = list(range(3)) * 10
    randomizer.shuffle(rotations)
    fields = (
        "calendar",
        "shared_calendar",
        "flights",
        "price_pref",
        "arrival_time_pref",
        "mean_price",
        "unshared_calendar",
    )
    dial = []
    for i, idx in enumerate(indices):
        r = source[idx]
        players = [{k: v for k, v in t.items() if k in fields} for t in r["player_data"]]
        dial.append(
            dict(
                index=idx,
                rotation=rotations[i],
                players=players,
                limits=[r["result"]["worst"], r["result"]["best"]],
            )
        )
    require(len({r["id"] for r in air}) == 100 and len(dial) == 30, "Unexpected AirDialogue or DialOp source")
    return air, dial
