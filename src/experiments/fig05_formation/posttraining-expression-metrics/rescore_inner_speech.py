"""Reclassify the original Figure 5f outputs with the fixed Figure 5g judge.

Execute on the project server. Sources and generated outputs remain unchanged.
"""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

NAMES = {"06b": "Qwen3-0.6B", "4b": "Qwen3-4B", "gemma": "Gemma 3-4B"}
LANGUAGES = ("en", "zh", "ja")
JUDGE_DIGEST = "3288cec85c281e558ea104ecc63c14a620926c3514c40c6f14f5a9c72f0e5498"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load(args):
    sys.path.insert(0, str(args.reference))
    import measure_adoption as ad
    # The released reference code contains the full rubric; a private run log
    # is not required to reproduce the classification.
    frozen = dict(prompt_sha256=JUDGE_DIGEST, schema=ad.schema(),
                  checkpoint=str(ad.MODELS["style-judge"]), temperature=0, max_new_tokens=768)
    assert digest(ad.JUDGE) == JUDGE_DIGEST
    recorded = args.reference / "expanded-adoption/propensity-native/protocols/judge.json"
    if recorded.exists():
        previous = json.loads(recorded.read_text())
        assert all(previous[key] == value for key, value in frozen.items())
    rows = []
    for path in (args.qwen_cases, args.gemma_cases):
        with path.open() as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    assert len(rows) == 9000 == len({r["id"] for r in rows})
    counts = Counter((r["size"], r["stage"], r["language"]) for r in rows)
    assert counts == Counter({(s, t, l): 500 for s in NAMES for t in ("base", "post") for l in LANGUAGES})
    sources, groups = {}, {}
    for row in rows:
        assert isinstance(row["output"], str) and isinstance(row["source"], str)
        case, fingerprint = row["case_id"], digest(row["source"])
        assert sources.setdefault(case, fingerprint) == fingerprint
        groups.setdefault((row["size"], row["stage"]), set()).add(case)
    assert len(sources) == 1500 and all(group == set(sources) for group in groups.values())
    return ad, frozen, sorted(rows, key=lambda r: digest(r["id"]))


def body_for(row, ad):
    numbered = "\n".join(f"[{i}] {line}" for i, line in enumerate(ad.note_lines(row["output"]), 1))
    return ("SOURCE (reference only; do not classify it):\n" + row["source"]
        + "\n\nNOTE TO CLASSIFY (numbers in square brackets are added identifiers, not part of the note):\n"
        + numbered + "\n\nChoose the clearest actual instance in NOTE, or none. "
          "Full sentences in lists and headings/formatting alone are none. "
          "evidence_line must identify an actual qualifying NOTE line; use 0 for none.")


def render(row, ad, native, correction=""):
    return native.apply_chat_template(
        [{"role": "system", "content": ad.JUDGE}, {"role": "user", "content": body_for(row, ad) + correction}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def identity(row, ad):
    return dict(id=row["id"], case_id=row["case_id"], size=row["size"], stage=row["stage"],
        language=row["language"], source_sha256=digest(row["source"]), output_sha256=digest(row["output"]),
        judge_prompt_sha256=digest(ad.JUDGE))


def validate(row, record, ad):
    assert all(record[k] == v for k, v in identity(row, ad).items())
    adopted = ad.validate_label(record["labels"], row["output"])
    assert adopted == record["adopted"]
    evidence = ad.note_lines(row["output"])[record["labels"]["evidence_line"]-1] if adopted else ""
    assert evidence == record["evidence_quote"]
    return adopted


def prepare(args, ad, frozen, rows):
    protocol = dict(task="Figure 5f original-output reclassification", records=9000,
        paired_sources=1500, conditions=6, languages={l: 500 for l in LANGUAGES},
        reference_figure="5g", checkpoint=frozen["checkpoint"], rubric=ad.JUDGE,
        judge_prompt_sha256=frozen["prompt_sha256"], schema=frozen["schema"],
        temperature=0, max_new_tokens=768, enable_thinking=False, seed=20261127,
        input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.qwen_cases, args.gemma_cases)},
        metric="At least one interpretable source-related instance of telegraphic omission, lexical shorthand, language mixing, or semantic symbols/emoji.",
        aggregation="Equal mean of English, Chinese and Japanese proportions; identical to pooling the balanced 1500 outputs.",
        original_outputs_unchanged=True, full_inputs=True,
        blank_outputs=sum(not r["output"].strip() for r in rows),
        outputs_with_think_tags=sum("<think>" in r["output"] or "</think>" in r["output"] for r in rows))
    ad.atomic(args.out / "protocol.json", protocol)
    print(json.dumps({k:v for k,v in protocol.items() if k not in ("rubric", "schema", "input_sha256")}), flush=True)


def judge(args, ad, frozen, rows):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    protocol = json.loads((args.out / "protocol.json").read_text())
    assert protocol["judge_prompt_sha256"] == frozen["prompt_sha256"]
    for path in (args.qwen_cases, args.gemma_cases):
        assert protocol["input_sha256"][str(path)] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert 0 <= args.shard < args.shards
    assigned = rows[args.shard::args.shards]
    pending = []
    for row in assigned:
        path = args.out / "labels" / (row["id"] + ".json")
        if path.exists():
            validate(row, json.loads(path.read_text()), ad)
        else:
            pending.append(row)
    print("START", args.shard, "pending", len(pending), "of", len(assigned), flush=True)
    if not pending:
        return
    ad.OUT = args.out / "workers" / f"shard-{args.shard}"
    worker = ad.make_worker("style-judge")
    native = ad.native_tokenizer("style-judge")[0]
    params = SamplingParams(temperature=0, max_tokens=768, seed=20261127,
        stop_token_ids=worker.stop, detokenize=False,
        structured_outputs=StructuredOutputsParams(json=ad.schema()))
    jobs = [(row, worker.encode(render(row, ad, native))) for row in pending]
    assert max(len(job[-1]) for job in jobs) + 768 <= ad.measure.WINDOW
    errors, start = [], time.monotonic()

    def save_answer(row, answer, method, attempt=0):
        raw = worker.tok.decode(list(answer.token_ids), skip_special_tokens=True)
        record = dict(identity(row, ad), raw_judgment=raw, generated_tokens=len(answer.token_ids),
                      finish=answer.finish_reason, classification_method=method, attempt=attempt)
        try:
            label = json.loads(raw)
            adopted = ad.validate_label(label, row["output"])
        except (ValueError, TypeError, KeyError) as error:
            ad.atomic(args.out / "errors" / f"{row['id']}-{attempt}.json", dict(record, error=str(error)))
            return False
        quote = ad.note_lines(row["output"])[label["evidence_line"]-1] if adopted else ""
        ad.atomic(args.out / "labels" / (row["id"] + ".json"),
                  dict(record, labels=label, adopted=adopted, evidence_quote=quote))
        return True

    for done, ((row, _), answer) in enumerate(ad.completed_jobs(worker, jobs, params, window=96), 1):
        if not save_answer(row, answer, "same_as_figure_5g"):
            errors.append(row)
        if done % 48 == 0 or done == len(pending):
            progress = dict(shard=args.shard, completed=done, total=len(pending), invalid=len(errors),
                            elapsed_seconds=time.monotonic()-start)
            ad.atomic(args.out / f"progress-{args.shard}.json", progress)
            print("PROGRESS", json.dumps(progress), flush=True)
    # Match the existing Figure 5g parser-repair policy; never score parse failures as negatives.
    for row in errors:
        lines = ad.note_lines(row["output"])
        if not lines:
            label = dict(category="none", evidence_line=0, rationale="The note is blank.")
            ad.atomic(args.out / "labels" / (row["id"] + ".json"), dict(identity(row, ad),
                labels=label, adopted=False, evidence_quote="", classification_method="fixed_blank_rule"))
            continue
        for attempt in range(1, 4):
            correction = (f"\n\nOutput-format retry {attempt}: return valid JSON. "
                f"The NOTE has {len(lines)} numbered lines. Keep the rationale "
                "under 240 characters and describe the feature without quoting text. "
                "Use the original classification rules above.")
            fixed = ad.schema()
            fixed["properties"]["evidence_line"]["maximum"] = len(lines)
            fixed["properties"]["rationale"]["maxLength"] = 240
            repair_params = SamplingParams(temperature=0, max_tokens=768, seed=20261127,
                stop_token_ids=worker.stop, detokenize=False,
                structured_outputs=StructuredOutputsParams(json=fixed))
            answer = worker.call([worker.encode(render(row, ad, native, correction))], repair_params)[0]
            if save_answer(row, answer, "same_judge_format_retry", attempt):
                break
        else:
            raise RuntimeError(f"Invalid judgment remains: {row['id']}")
    for row in assigned:
        validate(row, json.loads((args.out / "labels" / (row["id"] + ".json")).read_text()), ad)
    ad.atomic(args.out / f"complete-{args.shard}.json", dict(records=len(assigned), completed=True))
    print("COMPLETE", args.shard, len(assigned), flush=True)


def summarize(args, ad, rows):
    records = []
    for row in rows:
        label = json.loads((args.out / "labels" / (row["id"] + ".json")).read_text())
        adopted = validate(row, label, ad)
        records.append(dict(id=row["id"], case_id=row["case_id"], model=NAMES[row["size"]],
            size=row["size"], stage=row["stage"], language=row["language"], adopted=adopted,
            evidence_category=label["labels"]["category"], evidence_line=label["labels"]["evidence_line"],
            empty=not row["output"].strip()))
    summary = []
    for size, model in NAMES.items():
        for stage in ("base", "post"):
            for language in ("all", *LANGUAGES):
                subset = [r for r in records if r["size"] == size and r["stage"] == stage
                          and (language == "all" or r["language"] == language)]
                assert len(subset) == (1500 if language == "all" else 500)
                positive = sum(r["adopted"] for r in subset)
                summary.append(dict(model=model, size=size, stage=stage, language=language,
                    n=len(subset), adopted_n=positive, inner_speech_pct=100*positive/len(subset),
                    empty_n=sum(r["empty"] for r in subset)))
    for name, data in (("inner-speech-adoption.csv", summary), ("inner-speech-labels.csv", records)):
        with (args.out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print(json.dumps([r for r in summary if r["language"] == "all"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "judge", "summarize"))
    for name in ("reference", "qwen-cases", "gemma-cases", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ad, frozen, rows = load(args)
    if args.task == "prepare":
        prepare(args, ad, frozen, rows)
    elif args.task == "summarize":
        summarize(args, ad, rows)
    else:
        with (args.out / f"worker-{args.shard}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            judge(args, ad, frozen, rows)


if __name__ == "__main__":
    main()
