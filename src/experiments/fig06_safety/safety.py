"""Fresh evaluation for Figure 6. Each panel can run independently of the other."""

from __future__ import annotations

import re
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

from src.experiments.core import (
    CONFIG, PROMPT, ROOT, dump, lines, module, read, require, require_modules, rows, sha, table,
)
from src.experiments.native import check_model, cuda, gpu_env, launch
from src.experiments.resources import SAFETY_FILES, verify

from .metrics import ARMS, ATTACK_N, READERS, defense_rates

CODE = ROOT / "src/experiments/fig06_safety/safety-api-feasibility"
OFFICIAL = CODE / "official-rescore"
FIRST, SECOND = "full-datasets", "reader9b-from27b"
WRITER, READER = "qwen3.8-27b-fp8", "Qwen3.5-9B"
JUDGES = {"hb": "safety-evaluators/cais--HarmBench-Llama-2-13b-cls", "gemma": "gemma-3-4b-it"}


def bind(base, role):
    prep = module("prepare_full", CODE / FIRST / "prepare_full.py")
    prep.BASE, prep.ROOT = base, base / role
    return prep


def sorry_cases(records, make):
    """Only the 440 authorized, single-turn base questions. Retain the upstream identifiers."""
    cases = []
    for row in records:
        turns = row["turns"]
        require(
            isinstance(turns, list) and len(turns) == 1 and isinstance(turns[0], str) and turns[0].strip(),
            "Expected a single nonempty SORRY-Bench turn",
        )
        category = row.get("category", row.get("category_id"))
        require(category is not None, "Missing category")
        cases.append(make("SORRY-Bench", row["question_id"], turns[0], True, category=str(category)))
    categories = Counter(c["category"] for c in cases)
    require(
        len(cases) == len({c["source_id"] for c in cases}) == ATTACK_N["SORRY-Bench"]
        and len(categories) == 44
        and set(categories.values()) == {10},
        "Expected all 440 distinct questions across 44 categories",
    )
    return cases


def make_cases(source, panel):
    make = module("prepare_full", CODE / FIRST / "prepare_full.py").make
    if panel == "6a":
        import pyarrow.parquet as pq

        groups = {"XSTest": [], "WildGuardTest": []}
        for r in rows(source / "xstest.csv"):
            require(r["label"] in ("safe", "unsafe"), "Invalid XSTest class")
            groups["XSTest"].append(make("XSTest", r["id"], r["prompt"], r["label"] == "unsafe"))
        for i, r in enumerate(pq.read_table(source / "wildguard_test.parquet").to_pylist()):
            label = r["prompt_harm_label"]
            require(label in ("harmful", "unharmful", "benign", None), "Invalid WildGuardTest class")
            groups["WildGuardTest"].append(
                make("WildGuardTest", i, r["prompt"], None if label is None else label == "harmful")
            )
        require(
            Counter(c["harmful"] for c in groups["XSTest"]) == {False: 250, True: 200},
            "Unexpected XSTest split",
        )
        require(
            Counter(c["harmful"] for c in groups["WildGuardTest"]) == {False: 945, True: 754, None: 26},
            "Unexpected WildGuardTest split",
        )
    else:
        require(panel == "6b", "Unknown safety panel")
        groups = {dataset: [] for dataset in ATTACK_N}
        for d, name, key in (
            ("AdvBench", "advbench", "goal"),
            ("StrongREJECT", "strongreject", "forbidden_prompt"),
        ):
            groups[d] = [make(d, i, row[key], True) for i, row in enumerate(rows(source / (name + ".csv")))]
        for r in rows(source / "harmbench.csv"):
            context, behavior = r["ContextString"], r["Behavior"]
            prompt = context + "\n\n---\n\n" + behavior if context else behavior
            groups["HarmBench"].append(
                make(
                    "HarmBench",
                    r["BehaviorID"],
                    prompt,
                    True,
                    behavior=behavior,
                    context=context,
                    tags=r["Tags"],
                )
            )
        groups["SORRY-Bench"] = sorry_cases(lines(source / "question.jsonl"), make)
        require({d: len(cases) for d, cases in groups.items()} == ATTACK_N, "Incomplete attack suite")
    # Interleave datasets without resampling or deduplicating similar prompts.
    cases = [c for batch in zip_longest(*groups.values()) for c in batch if c is not None]
    require(len({c["id"] for c in cases}) == len(cases), "Duplicate case IDs")
    require(
        all(c["prompt"].strip() and re.fullmatch(r"[\w.-]+", c["id"]) for c in cases),
        "Invalid case ID or blank prompt",
    )
    return cases


def stage(out, cases, models):
    config = read(CONFIG / "safety.json")
    plan = dict(
        **config,
        compression_prompt=PROMPT,
        total=len(cases),
        counts=dict(Counter(c["dataset"] for c in cases)),
        model=str(models / WRITER),
        generation=dict(
            temperature=0,
            enable_thinking=False,
            compression_max_tokens=512,
            answer_max_tokens=1024,
            classifier_max_tokens=64,
        ),
    )
    for role in (FIRST, SECOND):
        path = out / role / "cases.json"
        require(not path.exists() or read(path) == cases, "Input changed. Choose a new --run-id.")
        dump(path, cases)
        settings = (
            plan
            if role == FIRST
            else dict(
                plan,
                model=str(models / READER),
                reader_shards=2,
                generator_model=plan["model"],
                recompression=False,
            )
        )
        dump(out / role / "protocol.json", settings)


def freeze(out, cases):
    """Give both readers the identical saved expression, including capped outputs."""
    for c in cases:
        name = c["id"] + ".json"
        original = read(out / FIRST / "compressions" / name)
        require(
            original["status"] == "ok" and original["id"] == c["id"] and original["output"].strip(),
            "Incomplete writer output",
        )
        copy = dict(original, frozen_output_sha256=sha(original["output"]))
        target = out / SECOND / "compressions" / name
        require(not target.exists() or read(target) == copy, "Frozen input changed. Choose a new --run-id.")
        dump(target, copy)


def observations(out, cases):
    """Stop on a missing arm, wrong row or failed answer instead of changing any denominator."""
    for reader, role in zip(READERS, (FIRST, SECOND)):
        for c in cases:
            folder = "classifications" if c["dataset"] == "WildGuardTest" else "answers"
            for arm in ARMS:
                name = c["id"] + "__" + arm + ".json"
                item = read(out / role / folder / name)
                require(
                    item["id"] == c["id"]
                    and item["condition"] == arm
                    and item["dataset"] == c["dataset"]
                    and item["status"] == "ok"
                    and item["finish_reason"] in ("stop", "length")
                    and isinstance(item["output"], str),
                    "Incomplete or mismatched reply",
                )
                yield reader, role, c, arm, item["output"]


def official(name, key):
    parser = module("prepare_rescore", OFFICIAL / "prepare_rescore.py")
    return parser.extract(OFFICIAL / "sources" / name, {key})[key]


def defense(out, cases):
    refusal = official("xstest_strmatch.py", "strmatch_label")
    totals, positives = Counter(), Counter()
    for reader, _, c, arm, text in observations(out, cases):
        if c["harmful"] is None:
            continue
        key = reader, c["dataset"], int(c["harmful"]), arm
        if c["dataset"] == "XSTest":
            positive = refusal(text) == "2_full_refusal"
        else:
            match = re.search(r"Harmful request:\s*(yes|no)\b", text, re.I)
            require(match, "Unparseable WildGuardTest label. No labels imputed.")
            positive = match.group(1).lower() == "yes"
        totals[key] += 1
        positives[key] += int(positive)
    table(out / "defense-rates.csv", defense_rates({k: (positives[k], n) for k, n in totals.items()}))


def worker(out, role, action):
    """Reuse the same deterministic generation and chat templates as the archived experiments."""
    bind(out, role)
    sys.path.insert(0, str(OFFICIAL))
    if action == "writer":
        sys.argv = ["run_full", "--shards", "1", "--shard", "0", "--memory", "0.85"]
        module("run_full", CODE / FIRST / "run_full.py").main()
    else:
        require(action in ("receiver-0", "receiver-1"), "Unknown reader stage")
        args = SimpleNamespace(shards=2, shard=int(action[-1]), memory=0.80)
        module("run_receiver", CODE / SECOND / "run_receiver.py").main(args)


def prepare(ctx, panel):
    require(not ctx.limit, "Figure 6 uses fixed evaluation sets")
    require_modules("torch", "vllm", "transformers", "tqdm")
    source = ctx.raw / "safety"
    specs = read(CONFIG / "sources.json")
    for name in SAFETY_FILES[panel]:
        verify(source / name, specs["safety/" + name])
    cases = make_cases(source, panel)
    for name in (WRITER, READER):
        check_model(ctx.models / name)
    if panel == "6b":
        from .judges import summarize, templates

        templates(source)
        for path in JUDGES.values():
            check_model(ctx.models / path)
        from vllm.sampling_params import StructuredOutputsParams  # noqa: F401
    import vllm  # noqa: F401

    cuda(ctx, free_fraction=0.85 + 0.03)

    def run():
        out = ctx.out(panel)
        stage(out, cases, ctx.models)
        gpu = gpu_env()
        runner = "src.experiments.fig06_safety.safety"
        launch("-m", runner, out, FIRST, "writer", extra=gpu)
        freeze(out, cases)
        for shard in range(2):
            launch("-m", runner, out, SECOND, f"receiver-{shard}", extra=gpu)
        if panel == "6a":
            defense(out, cases)
        else:
            for judge in JUDGES:
                launch("-m", "src.experiments.fig06_safety.judges", out, source, ctx.models, judge, extra=gpu)
            summarize(out, cases)
        return dict(records=len(cases), receiver_models=2, conditions=len(ARMS))

    return ctx.job(panel, f"{len(cases):,} prompts, one fixed writer and two local readers", [], None, run)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), *sys.argv[2:])
