"""Score the same answer cue after each checkpoint's own reasoning.

This avoids penalizing a readable answer solely because it did not use a
particular final-answer label. It applies to every item and every checkpoint.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

import measure
from measure import Worker, atomic, docs
from audit_native_format import native_tokenizer
from audit_reasoned import PREFIX, OUT


def reasoning_prefix(raw,expects_thinking):
    text=raw
    for stop in ("<|im_end|>","<|endoftext|>","<end_of_turn>","<eos>"):
        text=text.replace(stop,"")
    expects_thinking=expects_thinking or "<think>" in text
    if expects_thinking and "</think>" not in text:
        return text+"\n</think>\n\nFinal answer:"
    begin=text.rfind("</think>")+len("</think>") if "</think>" in text else 0
    marker=re.search(r"(?i:final\s+answer)",text[begin:])
    if marker:text=text[:begin+marker.start()].rstrip("*_` \t\n")
    if expects_thinking and "</think>" not in text:
        text+="\n</think>\n"
    return text+"\n\nFinal answer:"


def finish_writing(worker, model):
    from measure_adoption import OUT as note_root, generate, make_worker
    for phase in ("dev","test"):
        expected={d["doc"] for d in docs(phase+"-y")}
        actual={p.stem for p in (note_root/"notes"/phase/model).glob("*.json")}
        if actual != expected:
            worker=worker or make_worker(model)
            generate(model,phase,worker=worker)


def main(worker=None, model=None, phase=None):
    if model is None:
        p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("phase",choices=["dev","test"])
        args=p.parse_args()
    else:
        from types import SimpleNamespace
        args=SimpleNamespace(model=model,phase=phase)
    rows=docs(args.phase+"-x")
    target=OUT/"readout"/args.phase/args.model
    summary_path=OUT/"summaries"/f"readout-{args.phase}-{args.model}.json"
    expected={q["qid"] for d in rows for q in d["questions"]}
    if summary_path.exists() and {p.stem for p in target.glob("*.json")}==expected:
        print("READOUT ALREADY COMPLETE",args.model,args.phase,flush=True)
        if model is None and args.phase=="test":
            finish_writing(worker,args.model)
        return
    if worker is None:
        original=measure.ROOT;measure.ROOT=OUT/"readout"
        worker=Worker(args.model);measure.ROOT=original
    assert worker.model==args.model
    native=None if args.model.endswith("-base") else native_tokenizer(args.model)[0]
    jobs=[]
    for doc in rows:
        for q in doc["questions"]:
            output=target/(q["qid"]+".json")
            if output.exists():continue
            source=OUT/args.phase/args.model/(q["qid"]+".json")
            answer=json.loads(source.read_text())
            assert answer["model"]==args.model and answer["gold"]==q["gold"]
            options="\n".join(f"{c}. {o}" for c,o in zip("ABCD",q["options"]))
            body=PREFIX+doc["text"]+f"\n\nQuestion: {q['question']}\n{options}"
            if native is None:
                prefix=worker.bos+worker.encode(body+"\nReasoning:")
                expects=False
            else:
                rendered=native.apply_chat_template([{"role":"user","content":body}],
                        tokenize=False,add_generation_prompt=True,enable_thinking=True)
                prefix=worker.encode(rendered)
                expects=rendered.rfind("<think>")>rendered.rfind("</think>")
            ids=prefix+worker.encode(reasoning_prefix(answer["raw"],expects))
            jobs.append((doc,q,answer,output,ids))
    for start in range(0,len(jobs),64):
        batch=jobs[start:start+64]
        outputs=worker.call([j[4] for j in batch],worker.choices)
        for (doc,q,answer,path,ids),out in zip(batch,outputs):
            lps=out.logprobs[0]
            scores=[]
            for token_ids in worker.letter_ids:
                values=[lps[i].logprob for i in token_ids];hi=max(values)
                scores.append(hi+math.log(sum(math.exp(v-hi) for v in values)))
            pred=max(range(4),key=scores.__getitem__)
            atomic(path,dict(model=args.model,doc=doc["doc"],dataset=doc["dataset"],qid=q["qid"],
                gold=q["gold"],pred=pred,correct=pred==q["gold"],scores=scores,
                generated_pred=answer["pred"],generated_correct=answer["correct"],
                reasoning_finish=answer["finish"],
                reasoning_sha256=hashlib.sha256(answer["raw"].encode()).hexdigest()))
        print("READOUT",args.model,args.phase,start+len(batch),"/",len(jobs),flush=True)
    results=[json.loads(p.read_text()) for p in target.glob("*.json")]
    assert len(results)==sum(len(d["questions"]) for d in rows)
    def metric(field):
        by_dataset={}
        for dataset in ("RACE","QuALITY"):
            by_dataset[dataset]=100*statistics.mean(statistics.mean(r[field] for r in results if r["doc"]==d["doc"])
                                    for d in rows if d["dataset"]==dataset)
        return dict(datasets=by_dataset,mean=statistics.mean(by_dataset.values()))
    summary=dict(model=args.model,phase=args.phase,questions=len(results),
        reasoned_readout=metric("correct"),generated_answer=metric("generated_correct"),
        unparsed_generated=sum(r["generated_pred"] is None for r in results),
        truncated_reasoning=sum(r["reasoning_finish"]=="length" for r in results),
        disagreements=sum(r["generated_pred"] is not None and r["generated_pred"]!=r["pred"] for r in results))
    atomic(summary_path,summary)
    print("SUMMARY",json.dumps(summary),flush=True)
    if model is None and args.phase=="test":
        finish_writing(worker,args.model)


if __name__=="__main__":main()
