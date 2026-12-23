"""Semantic-comprehension scoring from complete answers, with native inference format."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import measure
from measure import Worker, MODELS, QA_PROMPT, atomic, docs
from audit_native_format import native_tokenizer

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"reasoned-native"
INSTRUCTION="Read the material and select the best answer to each question. Explain your reasoning briefly, then end with 'Final answer: X', where X is A, B, C, or D."
PREFIX=QA_PROMPT.replace("Read the material and select the best answer to each question.",INSTRUCTION).replace(
    "Answer: B\n", "Reasoning: The storm closed the hillside road, so Lina had to take a longer route.\nFinal answer: B\n")


def parse_answer(text,options,expect_thinking=False):
    if expect_thinking and "</think>" not in text:
        return None,"unfinished_thinking"
    final=text.rsplit("</think>",1)[-1]
    clean=re.sub(r"[*_`{}]","",final)
    patterns=[r"(?i:final\s+answer)\s*(?i:is\s*)?[:：=]?\s*\(?([ABCD])\b",
              r"(?i:correct\s+(?:answer|option)|answer)\s*(?i:is\s*)?[:：=]?\s*\(?([ABCD])\b",
              r"\\boxed\s*\(?([ABCD])\b"]
    for pattern in patterns:
        matches=list(re.finditer(pattern,clean))
        if matches:
            return "ABCD".index(matches[0].group(1)),"answer_marker"
    m=re.search(r"(?:^|\n)\s*\(?([ABCD])\)?[.。]?\s*$",clean)
    if m:return "ABCD".index(m.group(1)),"standalone_letter"
    return None,"unparsed"


def stream_answers(worker,jobs,params):
    """Keep the engine queue full and stop after an explicit final answer.

    Checking after </think> preserves the native reasoning phase. Stopping at
    the first final answer prevents base-model continuation into another item.
    The same first-final-answer rule is used by the full-output parser.
    """
    from vllm.sampling_params import RequestOutputKind
    params.output_kind=RequestOutputKind.CUMULATIVE
    engine=worker.llm.llm_engine
    pending={}
    for index,job in enumerate(jobs):
        doc,q,path,ids,expects_thinking=job
        if len(ids)+params.max_tokens>measure.WINDOW:
            raise ValueError("Input exceeds context without truncation")
        request_id=f"audit-{index}-{q['qid']}"
        engine.add_request(request_id,{"prompt_token_ids":ids},params)
        pending[request_id]=dict(job=job,checked=0,closed=not expects_thinking,
                                 observed_thinking=expects_thinking)
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.request_id not in pending:continue
            state=pending[output.request_id]
            ans=output.outputs[0]
            ids=list(ans.token_ids)
            if not output.finished and len(ids)-state["checked"]<8:continue
            state["checked"]=len(ids)
            tail=worker.tok.decode(ids[-90:],skip_special_tokens=False)
            # Qwen3 emits its opening <think> itself, unlike templates that
            # already append it to the prompt. Track generated tags as well.
            opened=tail.rfind("<think>");closed=tail.rfind("</think>")
            if opened>=0 or closed>=0:
                state["observed_thinking"]=True
                state["closed"]=closed>opened
            final_marker=state["closed"] and re.search(
                r"(?i:final\s+answer)\s*(?i:is\s*)?[:：=]?\s*\(?[ABCD]\b",
                re.sub(r"[*_`{}]","",tail))
            if not output.finished and not final_marker:continue
            job=state["job"]
            text=worker.tok.decode(ids,skip_special_tokens=False)
            pred,rule=parse_answer(text,job[1]["options"],state["observed_thinking"])
            if final_marker and pred is None and not output.finished:continue
            finish=ans.finish_reason
            if not output.finished:
                engine.abort_request([output.request_id])
                finish="final_answer"
            del pending[output.request_id]
            yield job,ids,text,pred,rule,finish
    assert not pending, len(pending)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("model",choices=MODELS)
    ap.add_argument("phase",choices=["dev","test"]);ap.add_argument("--budget",type=int,default=4096)
    args=ap.parse_args()
    from vllm import SamplingParams
    original=measure.ROOT;measure.ROOT=OUT
    worker=Worker(args.model);measure.ROOT=original
    native=None if args.model.endswith("-base") else native_tokenizer(args.model)[0]
    rows=docs(args.phase+"-x")
    out=OUT/args.phase/args.model
    jobs=[]
    for doc in rows:
        for q in doc["questions"]:
            path=out/(q["qid"]+".json")
            if path.exists():continue
            options="\n".join(f"{c}. {o}" for c,o in zip("ABCD",q["options"]))
            body=PREFIX+doc["text"]+f"\n\nQuestion: {q['question']}\n{options}"
            if native is None:
                ids=worker.bos+worker.encode(body+"\nReasoning:")
                expects_thinking=False
            else:
                rendered=native.apply_chat_template([{"role":"user","content":body}],
                            tokenize=False,add_generation_prompt=True,enable_thinking=True)
                ids=worker.encode(rendered)
                expects_thinking=rendered.rfind("<think>")>rendered.rfind("</think>")
            jobs.append((doc,q,path,ids,expects_thinking))
    generation_path=MODELS[args.model]/"generation_config.json"
    generation=json.loads(generation_path.read_text()) if generation_path.exists() else {}
    do_sample=generation.get("do_sample",False)
    sampling=dict(temperature=generation.get("temperature",1.0) if do_sample else 0,
                  top_p=generation.get("top_p",1.0),top_k=generation.get("top_k",-1),
                  repetition_penalty=1.0,seed=20261127)
    if args.model=="q9":
        # The checkpoint README supplies these general-task thinking settings;
        # this local checkpoint has no generation_config.json.
        sampling.update(temperature=1.0,top_p=.95,top_k=20,presence_penalty=1.5)
    params=SamplingParams(**sampling,max_tokens=args.budget,
                          stop_token_ids=worker.stop,detokenize=False)
    atomic(OUT/"protocols"/(args.model+".json"),dict(prompt_prefix=PREFIX,max_new_tokens=args.budget,
            thinking="enabled for checkpoints with a native thinking template",
            sampling=sampling,choice_order="original dataset order",
            score="final answer; unparsed answers remain in denominator",
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for index,(job,tokens,text,pred,rule,finish) in enumerate(stream_answers(worker,jobs,params)):
        doc,q,path,ids,expects_thinking=job
        atomic(path,dict(doc=doc["doc"],dataset=doc["dataset"],qid=q["qid"],model=args.model,
            gold=q["gold"],pred=pred,correct=pred==q["gold"],parse_rule=rule,
            expects_thinking=expects_thinking or "<think>" in text,
            raw=text,generated_tokens=len(tokens),finish=finish,
            input_tokens=len(ids),prompt_sha256=hashlib.sha256(bytes(str(ids),"utf8")).hexdigest()))
        if (index+1)%16==0 or index+1==len(jobs):
            print("REASONED",args.model,args.phase,index+1,"/",len(jobs),flush=True)
    allrows=[json.loads(p.read_text()) for p in out.glob("*.json")]
    means={}
    for dataset in ("RACE","QuALITY"):
        means[dataset]=100*statistics.mean(statistics.mean(r["correct"] for r in allrows if r["doc"]==d["doc"])
                           for d in rows if d["dataset"]==dataset)
    result=dict(model=args.model,phase=args.phase,semantic_pct=statistics.mean(means.values()),
            datasets=means,questions=len(allrows),unparsed=sum(r["pred"] is None for r in allrows),
            truncated=sum(r["finish"]=="length" for r in allrows),
            mean_tokens=statistics.mean(r["generated_tokens"] for r in allrows))
    atomic(OUT/"summaries"/f"{args.phase}-{args.model}.json",result)
    print("SUMMARY",json.dumps(result),flush=True)
    # Reuse the loaded checkpoint for its uniform readout and writing task.
    # The following standalone readout command in older launch queues becomes
    # an inexpensive completeness check, rather than another weight load.
    from score_reasoned_choices import main as score_with_reasoning
    score_with_reasoning(worker=worker,model=args.model,phase=args.phase)
    if args.phase=="test":
        from measure_adoption import generate
        generate(args.model,"dev",worker=worker)
        generate(args.model,"test",worker=worker)


if __name__=="__main__":main()
