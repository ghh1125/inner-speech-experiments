"""Apply the frozen Figure 5d writer-blind adoption judge to the neutral pilot."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "semantic-ability-inner-speech/measured"
FIGURE_D = HERE.parent / "posttraining-expression-metrics/rescore_inner_speech.py"
KEYS = ("q06-base", "q06-it", "q4-base", "q4-it", "g4-base", "g4-it", "q9", "q27")
from cohort import LANGUAGES, PER_LANGUAGE
JUDGE_SHA = "3288cec85c281e558ea104ecc63c14a620926c3514c40c6f14f5a9c72f0e5498"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
        tmp = Path(stream.name)
    tmp.replace(path)


def read_notes(directory, keys):
    rows = []
    cohort = None
    for key in keys:
        with (directory/f"{key}.jsonl").open(encoding="utf-8") as stream:
            notes = [json.loads(line) for line in stream if line.strip()]
        if Counter(r["language"] for r in notes) != Counter(dict.fromkeys(LANGUAGES, PER_LANGUAGE)):
            raise ValueError(f"Expected {PER_LANGUAGE} full records per language for {key}")
        this_cohort = {}
        for r in notes:
            case = r.get("case_id") or r.get("doc_id")
            if not case or case in this_cohort or not isinstance(r["output"], str) or not r["source"].strip():
                raise ValueError(f"Invalid or duplicate source: {key} {case}")
            if r.get("model_key", key) != key:
                raise ValueError(f"Model key mismatch for {case}")
            this_cohort[case] = (r["language"], sha(r["source"]))
            rows.append({**r, "model_key": key, "case_id": case})
        if cohort is not None and this_cohort != cohort:
            raise ValueError(f"{key} uses different source articles or languages")
        cohort = this_cohort
    return sorted(rows, key=lambda r: sha(r["model_key"]+"/"+r["case_id"]))


def identity(row):
    return dict(model_key=row["model_key"], case_id=row["case_id"], language=row["language"],
                source_sha256=sha(row["source"]), output_sha256=sha(row["output"]),
                judge_prompt_sha256=JUDGE_SHA)


def verify(record, row, ad):
    if any(record.get(k) != v for k,v in identity(row).items()):
        raise ValueError(f"Stale or mismatched judgment at {row['case_id']}")
    adopted = ad.validate_label(record["labels"], row["output"])
    evidence = ad.note_lines(row["output"])[record["labels"]["evidence_line"]-1] if adopted else ""
    if record["adopted"] is not adopted or record["evidence_quote"] != evidence:
        raise ValueError(f"Judgment evidence mismatch at {row['case_id']}")


def load_reference(args):
    sys.path.insert(0, str(args.reference.resolve()))
    import measure_adoption as ad
    spec = importlib.util.spec_from_file_location("fig_d_frozen", args.figure_d_code)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    if sha(ad.JUDGE) != JUDGE_SHA or frozen.JUDGE_DIGEST != JUDGE_SHA:
        raise ValueError("The adoption rubric does not match the frozen Figure 5d judge")
    if args.checkpoint is not None:
        ad.MODELS["style-judge"] = args.checkpoint.resolve()
    return ad, frozen


def judge(args):
    rows = read_notes(args.notes, args.models)
    ad, frozen = load_reference(args)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output/".items"
    paths = {(r["model_key"], r["case_id"]): cache/r["model_key"]/(sha(r["case_id"])+".json") for r in rows}
    checkpoint = ad.MODELS["style-judge"]
    protocol = dict(judge="Qwen3.5-4B", checkpoint=str(checkpoint),
                    config_sha256=hashlib.sha256((checkpoint/"config.json").read_bytes()).hexdigest(),
                    tokenizer_sha256=hashlib.sha256((checkpoint/"tokenizer.json").read_bytes()).hexdigest(),
                    rubric=ad.JUDGE, judge_prompt_sha256=JUDGE_SHA, schema=ad.schema(),
                    temperature=0, seed=20261127, max_new_tokens=768, enable_thinking=False)
    protocol_path = args.output/"judge-protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Protocol or checkpoint changed; supply a new output directory")
    ad.atomic(protocol_path, protocol)
    jobs = []
    for row in rows:
        path = paths[row["model_key"], row["case_id"]]
        if path.exists():
            verify(json.loads(path.read_text()), row, ad)
        elif not row["output"].strip():
            ad.atomic(path, dict(identity(row), labels=dict(category="none", evidence_line=0,
                      rationale="The visible note is blank."), adopted=False, evidence_quote="",
                      method="fixed_blank_rule", attempt=0))
        else:
            jobs.append((row,path))
    if jobs:
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        ad.OUT = args.output/".worker"
        worker = ad.make_worker("style-judge")
        tok = ad.native_tokenizer("style-judge")[0]
        def params(schema):
            return SamplingParams(temperature=0, max_tokens=768, seed=20261127, stop_token_ids=worker.stop,
                                  detokenize=False, structured_outputs=StructuredOutputsParams(json=schema))
        def save(row, path, answer, attempt):
            raw = worker.tok.decode(list(answer.token_ids), skip_special_tokens=True)
            base = dict(identity(row), raw_judgment=raw, generated_tokens=len(answer.token_ids),
                        finish=answer.finish_reason, attempt=attempt)
            try:
                labels = json.loads(raw)
                adopted = ad.validate_label(labels, row["output"])
            except (ValueError, TypeError, KeyError) as exc:
                ad.atomic(args.output/".errors"/row["model_key"]/(sha(row["case_id"])+f"-{attempt}.json"),
                          dict(base,error=str(exc)))
                return False
            quote = ad.note_lines(row["output"])[labels["evidence_line"]-1] if adopted else ""
            ad.atomic(path, dict(base, labels=labels, adopted=adopted, evidence_quote=quote,
                                 method="frozen_judge" if not attempt else "format_retry"))
            return True
        prepared = ((r, p, worker.encode(frozen.render(r, ad, tok))) for r, p in jobs)
        retry = []
        for i, ((r,p,_),answer) in enumerate(ad.completed_jobs(worker, prepared, params(ad.schema())), 1):
            if not save(r,p,answer,0):
                retry.append((r,p))
            if i % 12 == 0 or i == len(jobs):
                print("Judged", i, "/", len(jobs), "format repairs", len(retry), flush=True)
        for r,p in retry:
            n = len(ad.note_lines(r["output"]))
            schema = ad.schema()
            schema["properties"]["evidence_line"]["maximum"] = n
            schema["properties"]["rationale"]["maxLength"] = 240
            for attempt in range(1,4):
                correction = (f"\n\nOutput-format retry {attempt}: return valid JSON. "
                              f"The NOTE has {n} numbered lines. Keep the rationale under 240 characters "
                              "and describe the feature without quoting text. Use the original classification rules above.")
                result = worker.call([worker.encode(frozen.render(r,ad,tok,correction))],params(schema))[0]
                if save(r,p,result,attempt):
                    break
            else:
                raise RuntimeError(f"Unresolved judge output for {r['model_key']} {r['case_id']}")
    for key in args.models:
        items = []
        for r in sorted((r for r in rows if r["model_key"] == key), key=lambda r:r["case_id"]):
            saved = json.loads(paths[key,r["case_id"]].read_text())
            verify(saved, r, ad)
            items.append(saved)
        atomic_text(args.output/f"{key}.jsonl", "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items))
        print(key, len(items), "labels verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notes",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--models",nargs="+",choices=KEYS,default=KEYS)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--figure-d-code",type=Path,default=FIGURE_D)
    p.add_argument("--checkpoint",type=Path,help="Local path to the frozen Qwen3.5-4B judge")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/".judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        judge(args)
