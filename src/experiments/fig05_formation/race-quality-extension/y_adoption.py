"""Apply the archived, frozen Figure 5e writing and judging protocol to three checkpoints."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(os.environ.get("FIGURE_WORK", Path(__file__).resolve().parents[4] / "build/workspace"))
ARCHIVE = PROJECT / "outputs/nature-output/fig5g-semantic-ability-pawsx-20261126/measured-reading"
MATERIALS = ARCHIVE / "expanded-adoption"
RUN = PROJECT / "outputs/nature-output/fig5e-eleven-race-quality-20261208/y"
MODELS = {"llama32-3b-it": "llama-3.2-3b-instruct", "llama32-3b-base": "llama-3.2-3b-base",
          "q35-9b-base": "qwen3.5-9b-base"}
FROZEN = {
    "measure.py": "8a6211415d2b8ac4e6ffc973245d900750bd49f28103ca6e0fa0a2403e92cd3e",
    "measure_adoption.py": "16e46231aec421102d582891f2ac02d61ae2f70bb3547c2bba26deff93c516a1",
    "repair_adoption_labels.py": "156363d44f166c642eb5aec783d1d81fb15dea102c763388c1bb08a34ccb87b0",
    "audit_native_format.py": "5800336edf5843df1eaab3d2265e0e87866e94b4a1d3ed591052f4b206bd6940",
    "expanded-adoption/revised-results/adoption-articles.csv": "d9649160c0d9659a3214a8128e0c98f05e53b24d70441d415b084d73ca56d93c",
    "expanded-adoption/study/test-y.jsonl": "bb1ad9875239ef27cb8724188f7d7ff9f12011b1af9b25afb0e0283e0da3d6b6",
}
DATE = "08 Dec 2026"


def read(path):
    return json.loads(path.read_text())


def setup():
    for fname, digest in FROZEN.items():
        if hashlib.sha256((ARCHIVE / fname).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen source mismatch: {fname}")
    sys.path.insert(0, str(ARCHIVE))
    import measure
    import measure_adoption as adoption
    measure.ROOT = adoption.ROOT = MATERIALS
    adoption.OUT = RUN / "propensity-native"
    measure.MODELS.update({key: PROJECT / "models" / directory for key, directory in MODELS.items()})
    source = measure.docs("test-y")
    with (MATERIALS / "revised-results/adoption-articles.csv").open() as stream:
        historical = {(r["doc"], r["dataset"]) for r in csv.DictReader(stream) if r["model"] == "q06-base"}
    check = {(d["doc"], d["dataset"]) for d in source}
    if check != historical or len(check) != 500 or Counter(d['dataset'] for d in source) != {"RACE":400, "QuALITY":100}:
        raise ValueError("Current and archived writing articles differ")
    judge_protocol = read(MATERIALS / "propensity-native/protocols/judge.json")
    if judge_protocol["prompt_sha256"] != adoption.sha(adoption.JUDGE) or judge_protocol["schema"] != adoption.schema():
        raise ValueError("Current style rubric differs from the archived final rubric")
    return measure, adoption, source


def generate(key, measure, adoption):
    worker = adoption.make_worker(key)
    if key.startswith("llama"):
        expected = [128001] if key.endswith("-base") else [128001,128008,128009]
        if worker.stop != expected:
            raise ValueError(f"Llama stop tokens differ from official configuration: {worker.stop}")
        if key.endswith("-base"):
            bos = worker.tok.token_to_id("<|begin_of_text|>")
            if bos != 128000 or worker.tok.encode("example").ids != [bos]+worker.encode("example"):
                raise ValueError("Llama base tokenizer BOS mismatch")
            worker.bos = [bos]
        else:
            native, template = adoption.native_tokenizer(key)
            render = native.apply_chat_template
            def fixed_render(*args, **kwargs):
                return render(*args, date_string=DATE, **kwargs)
            native.apply_chat_template = fixed_render
            adoption.native_tokenizer = lambda _: (native, template)
        clean = adoption.clean_note
        def strip_llama_terminator(raw):
            for marker in ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"):
                raw = raw.removesuffix(marker)
            return clean(raw)
        adoption.clean_note = strip_llama_terminator
    adoption.generate(key, "test", worker=worker)


def export(measure, adoption, docs):
    fields = ["model", "dataset", "doc", "adopted", "empty", "finish", "evidence_category", "evidence_line"]
    table = RUN/"adoption-articles.csv"
    rows = []
    for key in MODELS:
        hashes = {}
        for d in docs:
            name = d["doc"] + ".json"
            n = read(adoption.OUT/"notes/test"/key/name)
            j = read(adoption.OUT/"labels/test"/key/name)
            for r in (n,j):
                if (r["model"], r["doc"], r["dataset"], r["source_sha256"], r["note_sha256"]) != (
                    key,d["doc"],d["dataset"],adoption.sha(d["text"]),adoption.sha(n["note"])):
                    raise ValueError(f"Evidence join mismatch: {key}/{name}")
            label = j["labels"]
            positive = adoption.validate_label(label,n["note"])
            quote = adoption.note_lines(n["note"])[label["evidence_line"]-1] if positive else ""
            if (j["evidence_quote"],j["adopted"],j["judge_prompt_sha256"]) != (quote,positive,adoption.sha(adoption.JUDGE)):
                raise ValueError(f"Invalid style judgment: {key}/{name}")
            rows.append(dict(model=key,dataset=d["dataset"],doc=d["doc"],adopted=positive,empty=not n["note"].strip(),
                             finish=n["finish"],evidence_category=label["category"],evidence_line=label["evidence_line"]))
            hashes[d["doc"]] = n["source_sha256"]
    with table.with_suffix(".tmp").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    table.with_suffix(".tmp").replace(table)
    summary = {key: {ds: dict(count=len(group), positive=sum(r["adopted"] for r in group))
                     for ds in ("RACE","QuALITY")
                     for group in [[r for r in rows if r['model']==key and r['dataset']==ds]]} for key in MODELS}
    measure.atomic(RUN/"validation.json",dict(count=len(rows),results=summary,judge_sha256=adoption.sha(adoption.JUDGE),frozen_files=FROZEN,
                 archive=str(ARCHIVE),format_notes="Base uses raw completion with native BOS. Instruct uses native chat. Llama terminal control tokens are removed from its visible note."))
    print("EXPORTED",summary,flush=True)


def free_cards():
    def query(arg):
        result=subprocess.check_output(["nvidia-smi",arg,"--format=csv,noheader,nounits"],text=True)
        return csv.reader(result.splitlines(),skipinitialspace=True)
    busy={row[0] for row in query("--query-compute-apps=gpu_uuid,pid") if row}
    cards=[idx for idx,uuid,mem,util in query("--query-gpu=index,uuid,memory.used,utilization.gpu")
           if uuid not in busy and int(mem)<1024 and int(util)==0]
    return sorted(cards,key=lambda idx:(idx!="2",int(idx)))


def queue():
    sys.path.insert(0,str(ARCHIVE))
    jobs=[("generate",m) for m in MODELS]+[("judge",""),("repair",""),("export","")]
    with (RUN/"y-lane.lock").open("a") as queue_lock:
        fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job,key in jobs:
            success=RUN/(job+(("-"+key) if key else "")+".success")
            if success.exists():
                continue
            if job=="export":
                subprocess.run([sys.executable,__file__,job],check=True)
            else:
                while True:
                    acquired=False
                    for card in free_cards():
                        with (RUN.parent/f"gpu-{card}.lock").open("a") as lock:
                            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            except BlockingIOError: continue
                            if card not in free_cards(): continue
                            acquired=True
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,FIG5G_FAST="1")
                            print("START",job,key,card,flush=True)
                            cmd=[sys.executable,"-u",__file__,job]+([key] if key else [])
                            with (RUN/(job+("-"+key if key else "")+".log")).open("a") as log:
                                result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                            if result.returncode:
                                if job != "judge": raise SystemExit(result.returncode)
                                docs=[json.loads(r) for r in (MATERIALS/"study/test-y.jsonl").read_text().splitlines()]
                                for model in MODELS:
                                    for d in docs:
                                        if not any((RUN/"propensity-native"/kind/"test"/model/(d["doc"]+".json")).exists()
                                                   for kind in ("labels","errors")):
                                            raise SystemExit(result.returncode)
                            break
                    if acquired: break
                    time.sleep(10)
            success.touch()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["check","generate","judge","repair","export","queue"])
    p.add_argument("key",nargs="?",choices=MODELS)
    args=p.parse_args()
    if args.task=="queue":
        queue()
    else:
        measure,adoption,docs=setup()
        if args.task=="generate": generate(args.key,measure,adoption)
        elif args.task=="judge": adoption.judge("test",list(MODELS))
        elif args.task=="repair":
            import repair_adoption_labels as repair
            repair.OUT=adoption.OUT
            repair.KEYS=tuple(MODELS)
            sys.argv=[sys.argv[0],"--phase","test","--models",*MODELS]
            repair.main()
        elif args.task=="export": export(measure,adoption,docs)
        else: print("Frozen article IDs, generation code and final rubric verified",flush=True)
