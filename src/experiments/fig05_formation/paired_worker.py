"""One GPU worker per model and task. No scheduler, remote calls or historical predictions."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from src.experiments.core import module, read, require, sha
from .formation import EXP
from .posttraining import JUDGE, MODELS, NEWS, STUDY


def generate_news(out, models, key):
    import generate_notes

    from src.experiments.native import digest

    generate_notes.NEWS_DIGEST = digest(out / "news.jsonl")
    generate_notes.FIG_D_DIGEST = digest(out / "inputs.jsonl")
    generate_notes.MODELS.update({k: models / v for k, v in MODELS.items()})
    worker = module("extended_news", EXP / "posttraining-news-extension/worker.py")
    args = SimpleNamespace(
        model=key,
        input=out / "news.jsonl",
        figure_d_inputs=out / "inputs.jsonl",
        output=out / "notes" / (key + ".jsonl"),
        pawsx_items=None,
        gpu_memory=None,
    )
    if key not in worker.KEYS:
        generate_notes.run(args)
        return
    args.check_only = False
    args.checkpoint = models / MODELS[key]
    args.formatter = models / MODELS["q9" if key == "q35-9b-base" else "llama32-3b-it"]
    args.q9_notes = out / "notes/q9.jsonl" if key == "q35-9b-base" else None
    args.gpu_memory = 0.62
    worker.generate(args)


def judge_news(out, models):
    import judge_notes

    judge_notes.judge(
        SimpleNamespace(
            models=list(MODELS),
            reference=STUDY,
            figure_d_code=EXP / "posttraining-expression-metrics/rescore_inner_speech.py",
            notes=out / "notes",
            output=out / "labels",
            checkpoint=models / JUDGE,
        )
    )


def answer(out, key, measure):
    """Reuse the registered reasoning generator and the post-reasoning choice log-probability readout."""
    import audit_native_format as formats
    import audit_reasoned as task
    import score_reasoned_choices as readout
    from vllm import SamplingParams

    task.OUT = readout.OUT = out / "reasoned-native"
    docs = measure.docs("test-x")
    target = task.OUT / "readout/test" / key
    if {p.stem for p in target.glob("*.json")} == {q["qid"] for d in docs for q in d["questions"]}:
        return
    measure.ROOT = task.OUT
    worker = measure.Worker(key)
    measure.ROOT = out
    if key.startswith("llama"):
        if key.endswith("-base"):
            bos = worker.tok.token_to_id("<|begin_of_text|>")
            require(
                bos == 128000 and worker.tok.encode("test").ids == [bos] + worker.encode("test"),
                "Wrong Llama BOS",
            )
            worker.bos = [bos]
        else:
            tok, template = formats.native_tokenizer(key)
            render = tok.apply_chat_template

            def fixed_date(*args, **kwargs):
                return render(*args, date_string="08 Dec 2026", **kwargs)

            tok.apply_chat_template = fixed_date
            readout.native_tokenizer = lambda _: (tok, template)
        prefix = readout.reasoning_prefix

        def clean(raw, expects):
            for marker in ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"):
                raw = raw.removesuffix(marker)
            return prefix(raw, expects)

        readout.reasoning_prefix = clean
    native = None if key.endswith("-base") else readout.native_tokenizer(key)[0]
    jobs = []
    for d in docs:
        for q in d["questions"]:
            path = task.OUT / "test" / key / (q["qid"] + ".json")
            options = "\n".join(f"{c}. {o}" for c, o in zip("ABCD", q["options"], strict=True))
            body = task.PREFIX + d["text"] + f"\n\nQuestion: {q['question']}\n{options}"
            if native is None:
                ids = worker.bos + worker.encode(body + "\nReasoning:")
                expects = False
            else:
                rendered = native.apply_chat_template(
                    [dict(role="user", content=body)],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                ids = worker.encode(rendered)
                expects = rendered.rfind("<think>") > rendered.rfind("</think>")
            require(len(ids) + 4096 <= measure.WINDOW, "Reading input would be truncated")
            if path.exists():
                stored = read(path)
                require(
                    stored["prompt_sha256"] == sha(str(ids)) and stored["model"] == key, "Stale native answer"
                )
            else:
                jobs.append((d, q, path, ids, expects))
    file = measure.MODELS[key] / "generation_config.json"
    cfg = read(file) if file.exists() else {}
    settings = dict(
        temperature=cfg.get("temperature", 1.0) if cfg.get("do_sample") else 0,
        top_p=cfg.get("top_p", 1.0),
        top_k=cfg.get("top_k", -1),
        repetition_penalty=1.0,
        seed=20261127,
    )
    if key == "q9":
        settings.update(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
    measure.atomic(
        task.OUT / "protocols" / (key + ".json"),
        dict(
            prompt_prefix=task.PREFIX, model=key, max_new_tokens=4096, sampling=settings, stop_ids=worker.stop
        ),
    )
    params = SamplingParams(**settings, max_tokens=4096, stop_token_ids=worker.stop, detokenize=False)
    if jobs:
        for i, (job, tokens, text, pred, rule, finish) in enumerate(
            task.stream_answers(worker, jobs, params), 1
        ):
            d, q, path, ids, expects = job
            measure.atomic(
                path,
                dict(
                    doc=d["doc"],
                    dataset=d["dataset"],
                    qid=q["qid"],
                    model=key,
                    gold=q["gold"],
                    pred=pred,
                    correct=pred == q["gold"],
                    parse_rule=rule,
                    expects_thinking=expects or "<think>" in text,
                    raw=text,
                    generated_tokens=len(tokens),
                    finish=finish,
                    input_tokens=len(ids),
                    prompt_sha256=sha(str(ids)),
                ),
            )
            if i % 50 == 0:
                print("Reading", key, i, "/", len(jobs), flush=True)
    readout.main(worker=worker, model=key, phase="test")


def run(out, models, action, key):
    sys.path[:0] = [str(STUDY), str(NEWS)]
    if action == "news":
        return generate_news(out, models, key)
    if action == "news-judge":
        return judge_news(out, models)
    import measure
    import measure_adoption as adoption

    measure.ROOT = adoption.ROOT = out
    measure.MODELS.update({k: models / v for k, v in MODELS.items()})
    measure.MODELS["style-judge"] = models / JUDGE
    adoption.OUT = out / "propensity-native"
    expansion = module("paired_writing", EXP / "race-quality-extension/y_adoption.py")
    if action == "answer":
        return answer(out, key, measure)
    if action == "write":
        target = adoption.OUT / "notes/test" / key
        if {p.stem for p in target.glob("*.json")} != {d["doc"] for d in measure.docs("test-y")}:
            expansion.generate(key, measure, adoption)
        return
    if action == "judge":
        if all(
            (adoption.OUT / "labels/test" / k / (d["doc"] + ".json")).is_file()
            for d in measure.docs("test-y")
            for k in MODELS
        ):
            return
        try:
            adoption.judge("test", list(MODELS))
        except RuntimeError as err:
            if "invalid judgments; do not treat them as negatives" not in str(err):
                raise
            print("Unresolved labels will go to the original format-repair step.")
        return
    require(action == "export", "Unknown local evaluation stage")
    import repair_adoption_labels as repair

    repair.KEYS = tuple(MODELS)
    sys.argv = ["repair_adoption_labels", "--phase", "test", "--models", *MODELS]
    repair.main()
    expansion.RUN = out
    expansion.MODELS = MODELS
    expansion.ARCHIVE = out
    expansion.FROZEN = {"study/test-y.jsonl": sha((out / "study/test-y.jsonl").read_text(encoding="utf-8"))}
    expansion.export(measure, adoption, measure.docs("test-y"))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
