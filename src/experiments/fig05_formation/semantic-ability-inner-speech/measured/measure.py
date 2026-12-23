"""Run figure 5g study on one project GPU: understanding, generation, or fixed-reader scoring."""
import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
from pathlib import Path

for key, value in {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "NCCL_IB_DISABLE": "1", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_FLASHINFER_SAMPLER": "0",
}.items():
    os.environ[key] = value

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = Path("/ssddata/ghh/Readable-Language/models")
REACOMP = Path("/ssddata/ghh/reacomp/model")
MODELS = {
    "q06-base": MODEL_ROOT / "qwen3-0.6b-base",
    "q06-it": MODEL_ROOT / "qwen3-0.6b",
    "q4-base": MODEL_ROOT / "qwen3-4b-base",
    "q4-it": MODEL_ROOT / "qwen3-4b",
    "g4-base": MODEL_ROOT / "gemma-3-4b-pt",
    "g4-it": MODEL_ROOT / "gemma-3-4b-it",
    "q9": REACOMP / "Qwen3.5-9B",
    "q27": MODEL_ROOT / "qwen3.8-27b-fp8",
    "reader": REACOMP / "Phi-4-mini-instruct",
}
NAMES = dict(zip(list(MODELS), [
    "Qwen3-0.6B Base", "Qwen3-0.6B Instruct", "Qwen3-4B Base", "Qwen3-4B Instruct",
    "Gemma 3-4B Base", "Gemma 3-4B Instruct", "Qwen3.5-9B", "Qwen3.8-27B FP8",
    "Phi-4-mini-instruct",
]))
MODELS["style-judge"] = REACOMP / "Qwen3.5-4B"
NAMES["style-judge"] = "Qwen3.5-4B (style judge)"
WINDOW = 16384
NOTE_LIMIT = 1536
NOTES_DIR = "notes-final"
NOTE_PROMPT = """The following document is followed by a reader's personal memory notes (inner speech). The notes capture who did what, the important details, and how the ideas fit together. The reader uses their own words, shorthand, mixed languages or symbols as they find useful.

Document:
"""
QA_PROMPT = """Read the material and select the best answer to each question.

Material:
The hillside road was closed after a storm. Lina took the longer coastal route, so she arrived after the meeting started.

Question: Why did Lina arrive late?
A. The meeting was cancelled.
B. She took a detour after a road closure.
C. The coast road was closed.
D. She forgot where the meeting was.
Answer: B

Material:
"""


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
    temp.replace(path)


def docs(stage):
    return read_jsonl(ROOT / "study" / (stage + ".jsonl"))


def output_dir(phase, task, key):
    return ROOT / "runs" / phase / task / key


def model_stop_ids(path, tok):
    cfg = json.loads((path / "config.json").read_text())
    generation = path / "generation_config.json"
    additional = json.loads(generation.read_text()) if generation.exists() else {}
    ids = set()
    for conf in [cfg, cfg.get("text_config", {}), additional]:
        raw = conf.get("eos_token_id")
        ids.update(raw if isinstance(raw, list) else [] if raw is None else [raw])
    for symbol in ["<|endoftext|>", "<|im_end|>", "<end_of_turn>", "<|end|>", "<eos>"]:
        item = tok.token_to_id(symbol)
        if item is not None:
            ids.add(item)
    return sorted(ids)


class Worker:
    def __init__(self, model):
        # This experiment shares the project host with other workloads. Refuse
        # to add a model load when the host is already under memory pressure.
        meminfo_path = Path("/proc/meminfo")
        if meminfo_path.exists():
            meminfo = {line.split(":", 1)[0]: int(line.split()[1])
                       for line in meminfo_path.read_text().splitlines()
                       if ":" in line and len(line.split()) >= 2}
            reserve_kib = 64 * 1024 * 1024
            if meminfo.get("MemAvailable", 0) < reserve_kib:
                raise RuntimeError("Host memory pressure: less than 64 GiB available; "
                                   "do not load another evaluation model")
        from vllm import LLM, SamplingParams
        from importlib.metadata import version
        import torch
        self.model = model
        path = MODELS[model]
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        cfg = json.loads((path / "config.json").read_text())
        self.bos = [2] if cfg["model_type"] == "gemma3" else []
        self.stop = model_stop_ids(path, self.tok)
        self.letter_ids = []
        for c in "ABCD":
            ids = set()
            for spelling in (c, " " + c):
                encoded = self.encode(spelling)
                if len(encoded) == 1:
                    ids.add(encoded[0])
            for token in (c, "Ġ" + c, "▁" + c):
                i = self.tok.token_to_id(token)
                if i is not None and self.tok.decode([i]).strip() == c:
                    ids.add(i)
            assert ids and all(self.tok.decode([i]).strip() == c for i in ids), (c, ids)
            self.letter_ids.append(sorted(ids))
        requested_ids = list(itertools.chain.from_iterable(self.letter_ids))
        self.choices = SamplingParams(max_tokens=1, temperature=0, logprob_token_ids=requested_ids,
                                      detokenize=False)
        self.gen = SamplingParams(max_tokens=NOTE_LIMIT, temperature=0, repetition_penalty=1.12,
                                  stop_token_ids=self.stop, detokenize=False)
        memory = .72 if model == "q27" else .52
        free, total = torch.cuda.mem_get_info()
        if free < total * (memory + .025):
            raise RuntimeError(f"Insufficient free dedicated GPU memory: {free}/{total}")
        fast = os.environ.get("FIG5G_FAST", "1") == "1"
        # The structured-output judge needs its native tokenizer to compile
        # the JSON grammar. Generation/scoring checkpoints still receive IDs.
        settings = dict(model=str(path), skip_tokenizer_init=model not in ("reader", "style-judge"), tensor_parallel_size=1,
                        dtype="bfloat16", max_model_len=WINDOW, max_num_seqs=48 if fast else 24,
                        max_num_batched_tokens=16384 if fast else 8192, gpu_memory_utilization=memory,
                        enforce_eager=not fast, enable_prefix_caching=True, enable_chunked_prefill=True,
                        generation_config="vllm", seed=20261127, disable_log_stats=True)
        if fast:
            from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
            # Decode-only CUDA graphs remove repeated CPU kernel-launch work.
            # No torch.compile pass; retain the same per-GPU memory allocation.
            settings["compilation_config"] = CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48])
        if cfg["model_type"] in ("gemma3", "qwen3_5"):
            settings.update(limit_mm_per_prompt={"image": 0}, skip_mm_profiling=True, mm_processor_cache_gb=0)
            if cfg["model_type"] == "qwen3_5":
                settings["limit_mm_per_prompt"]["video"] = 0
        self.llm = LLM(**settings)
        self.meta = dict(model=model, checkpoint=str(path), stop_ids=self.stop,
                         tokenizer_sha256=hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest(),
                         config_sha256=hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
                         code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         torch=version("torch"), vllm=version("vllm"), transformers=version("transformers"),
                         note_limit=NOTE_LIMIT, window=WINDOW, letter_ids=self.letter_ids,
                         effective_decoding="specified by task sampling parameters",
                         fast_decode=fast, max_num_seqs=settings["max_num_seqs"],
                         max_num_batched_tokens=settings["max_num_batched_tokens"],
                         gpu_memory_utilization=memory,
                         gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
        atomic(ROOT / "runs" / "settings" / (model + ".json"), self.meta)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def call(self, prompts, params):
        for ids in prompts:
            if len(ids) + params.max_tokens > WINDOW:
                raise ValueError(f"Prompt exceeds context without truncation: {len(ids)} + {params.max_tokens}")
        result = self.llm.generate([{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False)
        assert len(result) == len(prompts)
        return [r.outputs[0] for r in result]

    def do_notes(self, phase):
        records = docs(phase + "-y")
        out = output_dir(phase, NOTES_DIR, self.model)
        pending = [r for r in records if not (out / (r["doc"] + ".json")).exists()]
        for start in range(0, len(pending), 16):
            batch = pending[start:start + 16]
            cue = "\n\nWrite your personal memory notes about the document above. Record the important events or ideas and how they relate to one another.\nInner speech notes:\n• "
            prompts = [self.bos + self.encode(NOTE_PROMPT + r["text"] + cue) for r in batch]
            results = self.call(prompts, self.gen)
            for doc, result in zip(batch, results):
                raw = self.tok.decode(list(result.token_ids), skip_special_tokens=True)
                note = raw.strip()
                atomic(out / (doc["doc"] + ".json"), {
                    "doc": doc["doc"], "dataset": doc["dataset"], "model": self.model, "note": note, "raw": raw,
                    "generated_tokens": len(result.token_ids), "finish": result.finish_reason,
                    "end_marker": False, "source_bytes": len(doc["text"].encode()),
                    "note_bytes": len(note.encode()), "note_sha256": hashlib.sha256(note.encode()).hexdigest(),
                })
            print("notes", phase, self.model, min(start + len(batch), len(pending)), "/", len(pending), flush=True)
        assert len(list(out.glob("*.json"))) == len(records)

    def do_read(self, phase, which, encoder=None):
        axis = "x" if which == "original" else "y"
        records = docs(phase + "-" + axis)
        tag = encoder if which == "notes-read" else self.model
        out = output_dir(phase, which, tag)
        todo = [doc for doc in records if not (out / (doc["doc"] + ".json")).exists()]
        for start in range(0, len(todo), 5):
            group = todo[start:start + 5]
            prompts, info = [], []
            for doc in group:
                if which == "notes-read":
                    note = json.loads((output_dir(phase, NOTES_DIR, encoder) / (doc["doc"] + ".json")).read_text())
                    material = note["note"]
                else:
                    material = "" if which == "blank" else doc["text"]
                prefix = self.bos + self.encode(QA_PROMPT + material)
                for q in doc["questions"]:
                    for rotation in range(4):
                        order = [(i + rotation) % 4 for i in range(4)]
                        option_text = "\n".join(f"{c}. {q['options'][k]}" for c, k in zip("ABCD", order))
                        suffix = f"\n\nQuestion: {q['question']}\n{option_text}\nAnswer:"
                        prompts.append(prefix + self.encode(suffix))
                        info.append((q, order))
            runs = []
            for pos in range(0, len(prompts), 96):
                runs.extend(self.call(prompts[pos: pos + 96], self.choices))
            per_q = {}
            for (q, order), run in zip(info, runs):
                lps = run.logprobs[0]
                aligned = [0.] * 4
                for ids, k in zip(self.letter_ids, order):
                    values = [lps[j].logprob for j in ids]
                    high = max(values)
                    aligned[k] = high + math.log(sum(math.exp(v - high) for v in values))
                per_q.setdefault(q["qid"], []).append(aligned)
            for doc in group:
                output = []
                for q in doc["questions"]:
                    scores = per_q[q["qid"]]
                    mean = [statistics.mean(col) for col in zip(*scores)]
                    pred = max(range(4), key=mean.__getitem__)
                    output.append(dict(qid=q["qid"], gold=q["gold"], pred=pred, correct=pred == q["gold"],
                                       scores=mean, rotated_scores=scores,
                                       rotation_preds=[max(range(4), key=s.__getitem__) for s in scores]))
                atomic(out / (doc["doc"] + ".json"), dict(model=self.model, condition=which, writer=encoder,
                                                          doc=doc["doc"], dataset=doc["dataset"], items=output))
            if start % 25 == 0 or start + len(group) == len(todo):
                print("questions", phase, which, tag, min(start + len(group), len(todo)), "/", len(todo), flush=True)
        assert len(list(out.glob("*.json"))) == len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("phase", choices=["dev", "test"])
    parser.add_argument("task", choices=["writer", "controls", "read", "generate", "gen-final"])
    parser.add_argument("encoders", nargs="*")
    args = parser.parse_args()
    worker = Worker(args.model)
    if args.task in ("writer", "generate", "gen-final"):
        assert args.model != "reader"
        worker.do_notes(args.phase)
        if args.task == "writer":
            worker.do_read(args.phase, "original")
    elif args.task == "controls":
        assert args.model == "reader"
        worker.do_read(args.phase, "full")
        worker.do_read(args.phase, "blank")
    else:
        assert args.model == "reader" and args.encoders
        for key in args.encoders:
            worker.do_read(args.phase, "notes-read", key)


if __name__ == "__main__":
    main()

