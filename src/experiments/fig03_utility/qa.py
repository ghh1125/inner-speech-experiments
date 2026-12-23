"""Fresh Figure 3 QA and reasoning. No historical output is used to answer a question."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys

from src.generation.encode import encode
from src.evaluation.qa import build_qa_prompt, score_answer

from src.experiments.core import (
    CONFIG,
    DATASETS,
    ROOT,
    Stop,
    first,
    read,
    require,
    sha,
    table,
)
from src.data.corpus import corpus

MODELS = ("luna", "deepseek", "qwen", "glm", "minimax", "doubao", "terra")
REASONERS = ("luna", "terra", "deepseek", "qwen", "glm")
UTILITY = ROOT / "src/experiments/fig03_utility"
JUDGE = CONFIG / "locomo-judge.json"


def answer_pair(client, model, rec, *, reasoning=False):
    qid = rec["id"]
    prompts = {arm: build_qa_prompt(rec, input_variant=arm).text for arm in ("natural", "babeltele")}
    base = 512 if rec["dataset"] in ("quality", "longbench-v2") else 768
    options = {}
    if reasoning and model == "qwen":
        base, options = 2048, {"enable_thinking": True}
    caps = sorted({base, 2048, 4096, 8192})
    order = tuple(prompts)
    if reasoning and int(sha(qid)[-1], 16) % 2:
        order = order[::-1]
    for cap in caps:
        both = {}
        for arm in order:
            reply = client.chat(model, f"qa/{qid}/{arm}", prompts[arm], cap, options=options)
            if reply["finish"] == "length":
                break
            require(
                reply["finish"] == "stop" and reply["text"] and not reply["refusal"],
                f"Incomplete {model} answer on {qid} ({arm})",
            )
            if reasoning:
                tokens = reply["reasoning"]
                total = reply["usage"].get("completion_tokens")
                require(
                    type(tokens) is int and tokens >= 0 and (total is None or tokens <= total),
                    f"Missing or inconsistent reasoning usage for {model}/{qid}/{arm}",
                )
            both[arm] = reply
        if len(both) == 2:
            return both
    raise Stop(f"Truncated pair for {model}/{qid}. Not scored.")


def grade(client, rec, candidate):
    if rec["dataset"] != "locomo":
        result = score_answer(rec, candidate)["primary_score"]
        require(result in (0, 1), "Expected a binary QA score")
        return int(result)
    reference = rec["answer"]
    if int(rec["metadata"]["category"]) == 5:
        reference = "The conversation does not establish the requested information."
    body = json.dumps(
        dict(question=rec["question"], reference=reference, candidate=candidate.strip()), ensure_ascii=False
    )
    # Model name, condition, original input and internal metadata stay hidden.
    messages = [dict(role="system", content=read(JUDGE)["rubric"]), dict(role="user", content=body)]
    key = sha(rec["id"] + "\0" + candidate.strip())
    result = client.complete("judge", "semantic/" + key, messages, 6)["text"].strip()
    require(result in ("0", "1"), "Invalid semantic judgment. Expected 0 or 1.")
    return int(result)


def documents(records):
    documents = {}
    for row in records:
        text = row["source_text"]
        require(
            text and documents.setdefault(row["source_id"], text) == text,
            "Source ID reused for a different document",
        )
    return documents


def select(ctx, panel, model, ds):
    full = corpus(ctx.raw, ctx.processed, ds)
    # All writers use identical preselected questions. Don't filter on historical model success.
    chosen = full[:200] if panel == "3c" else full
    group = first(chosen, ctx.limit)
    return group, documents(group)


def prepare(ctx, panel):
    groups, clients, count = [], set(), 0
    for model in ctx.pick(REASONERS if panel == "3c" else MODELS):
        clients.add(model)
        for ds in ctx.datasets():
            group, docs = select(ctx, panel, model, ds)
            groups.append((model, ds, group, docs))
            count += len(docs) + 2 * len(group)
            if panel == "3a" and ds == "locomo":
                count += 2 * len(group)
                clients.add("judge")
    if panel == "3a" and "judge" in clients:
        require(read(JUDGE).get("rubric"), "Missing semantic judge protocol")
    total = sum(len(g[2]) for g in groups)
    return ctx.job(
        panel,
        f"{len(groups)} cells, {total:,} paired QA trials",
        clients,
        count,
        lambda: execute(ctx, panel, groups),
    )


def execute(ctx, panel, groups):
    client, out = ctx.client, ctx.out(panel)
    scores, counts, pairs, sources = [], [], [], []
    for model, ds, group, docs in groups:
        name, dataset = ctx.name(model), DATASETS[ds]
        print(f"  {panel} {name}, {dataset}, {len(group)} questions", flush=True)
        generated = {}
        for sid, text in docs.items():
            generated[sid] = encode(client, model, text)
            sources.append(
                dict(
                    model=name,
                    dataset=dataset,
                    source_id=sid,
                    source_sha256=sha(text),
                    original_bytes=len(text.encode()),
                    inner_bytes=len(generated[sid].encode()),
                )
            )
        rows_ = []
        for item in group:
            rec = dict(item, babeltele_text=generated[item["source_id"]])
            replies = answer_pair(client, model, rec, reasoning=panel == "3c")
            vals = [replies[arm] for arm in ("natural", "babeltele")]
            if panel == "3c":
                pairs.append(
                    dict(
                        dataset=dataset,
                        question_id=rec["id"],
                        model=name,
                        natural_language=vals[0]["reasoning"],
                        inner_speech=vals[1]["reasoning"],
                        in_five_model_figure=True,
                    )
                )
                continue
            nl, inner = (grade(client, rec, reply["text"]) for reply in vals)
            rows_.append((nl, inner))
            pairs.append(
                dict(
                    model=name,
                    dataset=dataset,
                    question_id=rec["id"],
                    source_id=rec["source_id"],
                    natural_correct=nl,
                    inner_correct=inner,
                    judge="semantic" if ds == "locomo" else "qa-score-v5",
                )
            )
        if panel == "3a":
            n = len(rows_)
            nl, inner = (sum(v) for v in zip(*rows_))
            retention = statistics.fmean(
                100 * len(generated[s].encode()) / len(t.encode()) for s, t in docs.items()
            )
            counts.append(
                dict(
                    model=name,
                    dataset=dataset,
                    paired_questions=n,
                    natural_correct=nl,
                    inner_correct=inner,
                    source="fresh paired answers",
                )
            )
            scores.append(
                dict(
                    model=name,
                    dataset=dataset,
                    selected_questions=n,
                    paired_questions=n,
                    natural_accuracy_pct=100 * nl / n,
                    inner_accuracy_pct=100 * inner / n,
                    retained_bytes_pct=retention,
                    relative_accuracy_pct=100 * inner / nl if nl else "",
                )
            )
    table(out / "source-lengths.csv", sources)
    if panel == "3a":
        table(out / "qa-per-question.csv", pairs)
        table(out / "qa-counts.csv", counts)
        table(out / "qa-relative.csv", scores)
    else:
        p = out / "reasoning-per-question.csv"
        table(p, pairs)
        subprocess.run(
            [
                sys.executable,
                str(UTILITY / "summarize_reasoning_tokens.py"),
                "--input",
                str(p),
                "--output",
                str(out / "reasoning-boxplot-statistics.csv"),
            ],
            check=True,
        )
    return dict(pairs=len(pairs), cells=len(groups))
