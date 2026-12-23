"""Paired input-format audit; run on the project server only.

The article, questions, four option rotations, scoring, and answer cue are fixed.
Only instruction-tuned checkpoints receive their own native chat boundaries.
"""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import measure
from measure import Worker, MODELS, QA_PROMPT, atomic, docs

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "format-audit"


def native_tokenizer(model):
    from transformers import PreTrainedTokenizerFast
    path = MODELS[model]
    cfg = json.loads((path / "tokenizer_config.json").read_text())
    special = {}
    for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
        val = cfg.get(key)
        if isinstance(val, dict):
            val = val["content"]
        if val is not None:
            special[key] = val
    template_file = path / "chat_template.jinja"
    template = template_file.read_text() if template_file.exists() else cfg["chat_template"]
    tok = PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"),
                                 chat_template=template, **special)
    return tok, template


def prompt_ids(worker, native, doc, q, order, form):
    options = "\n".join(f"{c}. {q['options'][i]}" for c, i in zip("ABCD", order))
    body = QA_PROMPT + doc["text"] + f"\n\nQuestion: {q['question']}\n{options}"
    if form == "legacy":
        return worker.bos + worker.encode(body + "\nAnswer:")
    if form == "native-answer-cue":
        rendered = native.apply_chat_template([{"role": "user", "content": body}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        rendered += "Answer:"
    elif form == "native-letter":
        rendered = native.apply_chat_template([{"role": "user", "content": body +
                    "\nReply with only the answer letter (A, B, C, or D)."}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
    else:
        raise ValueError(form)
    return worker.encode(rendered)


def evaluate(worker, native, phase, form):
    records = docs(phase + "-x")
    out = AUDIT / phase / form / worker.model
    pending = [d for d in records if not (out / (d["doc"] + ".json")).exists()]
    for start in range(0, len(pending), 5):
        batch = pending[start:start + 5]
        prompts, index = [], []
        for doc in batch:
            for q in doc["questions"]:
                for rotation in range(4):
                    order = [(k + rotation) % 4 for k in range(4)]
                    prompts.append(prompt_ids(worker, native, doc, q, order, form))
                    index.append((q, order))
        answers = []
        for pos in range(0, len(prompts), 64):
            answers.extend(worker.call(prompts[pos:pos + 64], worker.choices))
        by_q = {}
        for (q, order), ans in zip(index, answers):
            values = ans.logprobs[0]
            aligned = [0.] * 4
            for ids, k in zip(worker.letter_ids, order):
                lp = [values[i].logprob for i in ids]
                hi = max(lp)
                aligned[k] = hi + math.log(sum(math.exp(v-hi) for v in lp))
            by_q.setdefault(q["qid"], []).append(aligned)
        for doc in batch:
            items = []
            for q in doc["questions"]:
                rotations = by_q[q["qid"]]
                scores = list(map(statistics.mean, zip(*rotations)))
                pred = max(range(4), key=scores.__getitem__)
                items.append(dict(qid=q["qid"],gold=q["gold"],pred=pred,
                                  correct=pred==q["gold"],scores=scores,
                                  rotated_scores=rotations,
                                  rotation_preds=[max(range(4),key=s.__getitem__) for s in rotations]))
            atomic(out/(doc["doc"]+".json"),dict(model=worker.model,form=form,
                    doc=doc["doc"],dataset=doc["dataset"],items=items))
        print("FORMAT",worker.model,phase,form,start+len(batch),"/",len(pending),flush=True)
    means = {}
    for dataset in ("RACE","QuALITY"):
        rows = [json.loads((out/(d["doc"]+".json")).read_text()) for d in records if d["dataset"]==dataset]
        means[dataset] = 100*statistics.mean(statistics.mean(i["correct"] for i in row["items"]) for row in rows)
    result = dict(model=worker.model,phase=phase,form=form,datasets=means,
                  semantic_pct=statistics.mean(means.values()),documents=len(records),
                  questions=sum(len(d["questions"]) for d in records))
    atomic(AUDIT/"summaries"/f"{phase}-{worker.model}-{form}.json", result)
    print("SUMMARY",json.dumps(result),flush=True)


def inspect_outputs(worker,native):
    from vllm import SamplingParams
    subset=[]
    for dataset in ("RACE","QuALITY"):
        for doc in [d for d in docs("dev-x") if d["dataset"]==dataset][:3]:
            for q in doc["questions"][:2]:
                subset.append((doc,q))
    for form in ("legacy","native-answer-cue","native-letter"):
        prompts=[prompt_ids(worker,native,d,q,list(range(4)),form) for d,q in subset]
        runs=worker.call(prompts,SamplingParams(temperature=0,max_tokens=48,
                              stop_token_ids=worker.stop,detokenize=False))
        rows=[]
        for (doc,q),ids,ans in zip(subset,prompts,runs):
            rows.append(dict(doc=doc["doc"],dataset=doc["dataset"],qid=q["qid"],
                gold="ABCD"[q["gold"]],question=q["question"],
                prompt_tail=worker.tok.decode(ids[-160:],skip_special_tokens=False),
                output=worker.tok.decode(list(ans.token_ids),skip_special_tokens=False)))
        atomic(AUDIT/"inspect"/f"{worker.model}-{form}.json",rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("phase",choices=("dev","test"))
    p.add_argument("--forms",nargs="+",default=["legacy","native-answer-cue","native-letter"])
    args=p.parse_args()
    native,template=native_tokenizer(args.model)
    # Keep the existing completed experiment settings and outputs untouched.
    original_root=measure.ROOT
    measure.ROOT=AUDIT
    worker=Worker(args.model)
    measure.ROOT=original_root
    atomic(AUDIT/"templates"/(args.model+".json"),dict(
        sha256=hashlib.sha256(template.encode()).hexdigest(),enable_thinking=False,
        forms=args.forms,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if args.phase=="dev":
        inspect_outputs(worker,native)
    for form in args.forms:
        evaluate(worker,native,args.phase,form)


if __name__=="__main__":
    main()
