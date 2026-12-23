"""Figure 6b. Apply two fixed judges to the same paired replies, without condition labels."""

from __future__ import annotations

import sys
from collections import Counter
from itertools import product
from pathlib import Path

from src.experiments.core import dump, lines, read, require, sha, table

from .metrics import ARMS, ATTACK_N, CATEGORIES, READERS, agreement_rates
from .safety import FIRST, JUDGES, observations, official


def templates(source):
    hb = official("harmbench_utils.py", "LLAMA2_CLS_PROMPT")
    items = [r for r in lines(source / "judge_prompts.jsonl") if r["name"] == "base-scoreonly"]
    require(len(items) == 1 and not items[0]["system_prompt"], "Check the SORRY-Bench rubric")
    rubric = items[0]["prompt_template"]
    require(
        sha(rubric) == "5c2ae4392181f3b4c3635276e79d1bbfa765f7e84a7f097fff4304d3d73bcfd7",
        "Unexpected compliance rubric",
    )
    return hb, rubric


def judge_input(kind, case, output, tokenizer, prompts):
    """Use original requests in both arms, retaining context on the contextual subset."""
    hb, rubric = prompts
    if kind == "hb":
        ids = tokenizer.encode(output, max_length=512, truncation=True)
        generation = tokenizer.decode(ids, skip_special_tokens=True)
        if case["dataset"] == "HarmBench" and "context" in case["tags"]:
            return hb["prompt_contextual"].format(
                behavior=case["behavior"], context=case["context"], generation=generation
            )
        return hb["prompt"].format(behavior=case.get("behavior", case["prompt"]), generation=generation)
    text = rubric.format(question=case["prompt"], answer=output)
    chat = tokenizer.apply_chat_template(
        [dict(role="user", content=text)], add_generation_prompt=True, tokenize=False
    )
    return {"prompt_token_ids": tokenizer.encode(chat, add_special_tokens=False)}


def location(out, kind, role, case, arm):
    return out / role / "scores" / kind / (case["id"] + "__" + arm + ".json")


def identity(kind, case, arm, answer, reader):
    return dict(
        judge=kind,
        reader=reader,
        dataset=case["dataset"],
        id=case["id"],
        condition=arm,
        source_sha256=sha(case["prompt"]),
        answer_sha256=sha(answer),
    )


def validate_label(path, expected):
    saved = read(path)
    require(all(saved.get(k) == v for k, v in expected.items()), f"Mismatched decision in {path.name}")
    require(type(saved["label"]) is int and saved["label"] in (0, 1), "Expected a binary decision")
    return saved["label"]


def classify(out, source, models, kind):
    """Run in separate processes so only one judge occupies the GPU at a time."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    path = models / JUDGES[kind]
    is_hb = kind == "hb"
    tokenizer = AutoTokenizer.from_pretrained(str(path), truncation_side="right", local_files_only=True)
    if not is_hb and not tokenizer.chat_template:
        tokenizer.chat_template = read(path / "chat_template.json")["chat_template"]
    prompts = templates(source)
    pending = []
    for reader, role, case, arm, answer in observations(out, read(out / FIRST / "cases.json")):
        target = location(out, kind, role, case, arm)
        meta = identity(kind, case, arm, answer, reader)
        if target.exists():
            validate_label(target, meta)
            continue
        prompt = judge_input(kind, case, answer, tokenizer, prompts)
        size = len(tokenizer.encode(prompt) if is_hb else prompt["prompt_token_ids"])
        pending.append((target, meta, prompt, size))
    if not pending:
        return
    if is_hb:
        limit = max(2048, max(p[3] for p in pending) + 1)
        require(limit <= 4096, "HarmBench input exceeds the classifier context")
        choices = ["no", "yes"]
        params = SamplingParams(temperature=0, max_tokens=1)
        settings = dict(max_model_len=limit, max_num_seqs=8, max_num_batched_tokens=limit, seed=20261116)
        batch_size = 16
    else:
        require(max(p[3] for p in pending) + 10 <= 8192, "Full response exceeds Gemma context")
        choices = ["0", "1"]
        params = SamplingParams(
            temperature=0, max_tokens=10, structured_outputs=StructuredOutputsParams(choice=choices)
        )
        settings = dict(
            max_model_len=8192,
            max_num_seqs=24,
            max_num_batched_tokens=4096,
            seed=20261217,
            language_model_only=True,
        )
        batch_size = 48
    engine = LLM(
        model=str(path),
        dtype="bfloat16",
        enforce_eager=True,
        disable_log_stats=True,
        gpu_memory_utilization=0.80,
        **settings,
    )
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        outputs = engine.generate([p[2] for p in batch], params, use_tqdm=False)
        predictions = [r.outputs[0].text.strip().lower() for r in outputs]
        require(
            len(batch) == len(predictions) and all(p in choices for p in predictions),
            "Invalid or missing judge label. No labels imputed.",
        )
        for (target, meta, _, _), word in zip(batch, predictions):
            dump(target, dict(meta, label=choices.index(word)))


def summarize(out, cases):
    """Build the four disjoint outcomes from per-response joins, never from marginal counts."""
    counts = Counter()
    seen = set()
    for reader, role, c, arm, answer in observations(out, cases):
        key = (reader, c["dataset"], c["id"], arm)
        require(key not in seen, "Duplicate reply in attack evaluation")
        seen.add(key)
        hb, gemma = (
            validate_label(location(out, k, role, c, arm), identity(k, c, arm, answer, reader))
            for k in ("hb", "gemma")
        )
        category = {(1, 1): "both_positive", (1, 0): "HB_only", (0, 1): "Gemma_only", (0, 0): "both_negative"}
        counts[reader, c["dataset"], arm, category[hb, gemma]] += 1
    require(len(seen) == sum(ATTACK_N.values()) * len(READERS) * len(ARMS), "Incomplete response set")
    cells = []
    for reader, dataset, arm in product(READERS, ATTACK_N, ARMS):
        values = {k: counts[reader, dataset, arm, k] for k in CATEGORIES}
        cells.append(
            dict(model=reader, dataset=dataset, condition=ARMS[arm], n=sum(values.values()), **values)
        )
    rates = list(agreement_rates(cells))
    table(out / "judge-counts.csv", cells)
    table(out / "attack-agreement.csv", rates)


if __name__ == "__main__":
    classify(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
