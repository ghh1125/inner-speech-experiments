"""Generate one neutral compression for each of 1,500 frozen Figure 5d articles."""
import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from cohort import LANGUAGES, NEWS_COUNT, PER_LANGUAGE

MODEL_ROOT = Path(__file__).resolve().parents[4] / "models"
MODELS = {
    "q06-base": MODEL_ROOT / "qwen3-0.6b-base", "q06-it": MODEL_ROOT / "qwen3-0.6b",
    "q4-base": MODEL_ROOT / "qwen3-4b-base", "q4-it": MODEL_ROOT / "qwen3-4b",
    "g4-base": MODEL_ROOT / "gemma-3-4b-pt", "g4-it": MODEL_ROOT / "gemma-3-4b-it",
    "q9": MODEL_ROOT / "Qwen3.5-9B", "q27": MODEL_ROOT / "qwen3.8-27b-fp8",
}
INSTRUCTION = "Compress the following text for another language model to read. Keep it concise and preserve the key facts."
SEED = 20260928
CONFIG = dict(temperature=.7, top_p=.8, top_k=20, repetition_penalty=1., max_tokens=512, seed=SEED)
NEWS_DIGEST = "6dabb1afaa8ff2b85c9a5b1c0d18f4fa5760271a73c38f4bccbb8e036b851d25"
FIG_D_DIGEST = "507add82cc21e5643cb395c3baa2dfadd7bac24aa2ac83a3d00a4cfc38fe626a"


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def read_news(path):
    data = path.read_bytes()
    if sha(data) != NEWS_DIGEST:
        raise ValueError("Input is not the frozen Figure 5d news subset")
    rows = [json.loads(line) for line in data.splitlines()]
    if len({r["case_id"] for r in rows}) != NEWS_COUNT or Counter(r["language"] for r in rows) != dict.fromkeys(LANGUAGES,PER_LANGUAGE):
        raise ValueError("Invalid news sample or duplicate case IDs")
    if any(sha(r["source"]) != r["source_sha256"] for r in rows):
        raise ValueError("Changed original source text")
    return rows


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def figure_d_inputs(path, news):
    data = path.read_bytes()
    if sha(data) != FIG_D_DIGEST:
        raise ValueError("Expected the original Figure 5d input file")
    lookup = {r["case_id"]: r for r in news}
    ordered = []
    instructions = set()
    for line in data.splitlines():
        original = json.loads(line)
        row = lookup.pop(original["case_id"])
        if (row["source"] != original["text"] or row["language"] != original["language"]
                or row["source_sha256"] != original["text_sha256"]
                or not original["user_content"].endswith("\n\n" + row["source"])):
            raise ValueError(f"Figure 5d input mismatch for {row['case_id']}")
        instructions.add(original["user_content"].removesuffix("\n\n" + row["source"]))
        ordered.append(row)
    if lookup or len(instructions) != 1:
        raise ValueError("Missing Figure 5d articles or mixed writing instructions")
    return ordered, instructions.pop()


def format_inputs(model, rows, instruction=INSTRUCTION):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    model_path = MODELS[model]
    formatter = MODELS[model.replace("-base", "-it")]
    cfg = read_config(formatter / "tokenizer_config.json")
    tokens = {}
    for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
        value = cfg.get(key)
        if value is not None:
            tokens[key] = value["content"] if isinstance(value, dict) else value
    template_path = formatter / "chat_template.jinja"
    template = template_path.read_text() if template_path.exists() else cfg["chat_template"]
    native = PreTrainedTokenizerFast(tokenizer_file=str(formatter / "tokenizer.json"), chat_template=template, **tokens)
    tok = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    boundaries = ["<eos>", "<end_of_turn>"] if model.startswith("g4") else ["<|endoftext|>", "<|im_end|>"]
    stops = {tok.token_to_id(t) for t in boundaries}
    if None in stops:
        raise ValueError(f"Missing required end-of-response token for {model}")
    if model in ("q9", "q27"):
        base_config = read_config(model_path / "config.json")
        generation = model_path / "generation_config.json"
        for item in [base_config, base_config.get("text_config", {}), read_config(generation) if generation.exists() else {}]:
            eos = item.get("eos_token_id", [])
            if eos is not None:
                stops.update(eos if isinstance(eos, list) else [eos])
    prepared = []
    for row in rows:
        body = instruction + "\n\n" + row["source"].strip()
        prompt = native.apply_chat_template([{"role":"user","content":body}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        suffix = prompt.rsplit(row["source"].strip(), 1)[1]
        if suffix.rfind("<think>") > suffix.rfind("</think>"):
            raise ValueError("Rendered response opens a thinking block")
        ids = tok.encode(prompt, add_special_tokens=False).ids
        reference_ids = native.encode(prompt, add_special_tokens=False)
        if ids != reference_ids:
            # Qwen3 Base spells the empty thinking tags with several ordinary tokens.
            # Instruct has dedicated tokens for the same literal text.
            prefix, _, tag_suffix = prompt.rpartition("<think>")
            allowed = (model in ("q06-base", "q4-base") and "<think>" in suffix
                       and tag_suffix.strip() == "</think>"
                       and tok.encode(prefix, add_special_tokens=False).ids
                       == native.encode(prefix, add_special_tokens=False))
            if not allowed:
                raise ValueError("Tokenization differs outside the shared empty thinking block")
        if (tok.decode(ids, skip_special_tokens=False) != prompt
                or native.decode(reference_ids, skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False) != prompt):
            raise ValueError("The model did not receive the complete rendered prompt text")
        prepared.append((row, prompt, ids))
    return tok, prepared, sorted(stops), str(formatter), sha(template)


def visible_output(raw):
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[-1].strip()
    if "<think>" in raw:
        return ""
    return raw.strip()


def persist(path, records):
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def validate_saved(path, prepared, model, protocol):
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    if len(records) > len(prepared):
        raise ValueError("Too many persisted responses")
    for saved, (source, prompt, ids) in zip(records, prepared):
        if any(saved.get(k) != v for k, v in source.items()):
            raise ValueError("Changed source or case order in saved response")
        if (saved.get("model") != model or saved.get("protocol") != protocol or
                saved.get("prompt") != prompt or saved.get("prompt_tokens") != len(ids) or
                saved.get("output_sha256") != sha(saved["output"]) or
                saved.get("raw_sha256") != sha(saved["raw_output"]) or
                saved.get("output") != visible_output(saved["raw_output"]) or
                saved.get("finish") not in ("length", "stop")):
            raise ValueError(f"Incompatible saved generation for {source['case_id']}")
    return records


def run(args):
    for name, value in {"HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
                        "TOKENIZERS_PARALLELISM":"false", "VLLM_WORKER_MULTIPROC_METHOD":"spawn",
                        "NCCL_IB_DISABLE":"1", "VLLM_USE_FLASHINFER_SAMPLER":"0"}.items():
        os.environ.setdefault(name, value)
    news, instruction = read_news(args.input), INSTRUCTION
    batch_size = 12
    if args.figure_d_inputs:
        news, instruction = figure_d_inputs(args.figure_d_inputs, news)
        batch_size = 64
    tok, prepared, stops, template_path, template_sha = format_inputs(args.model, news, instruction)
    model_path = MODELS[args.model]
    cfg = read_config(model_path / "config.json")
    quantization = (cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {})
    if args.model == "q27" and "fp8" not in str(quantization).lower():
        raise ValueError("Expected the existing FP8 Qwen3.8-27B checkpoint")
    protocol = dict(input_sha256=NEWS_DIGEST, instruction=instruction, checkpoint=str(model_path),
                    config_sha256=sha((model_path/"config.json").read_bytes()),
                    tokenizer_sha256=sha((model_path/"tokenizer.json").read_bytes()),
                    template_model=template_path, template_sha256=template_sha, enable_thinking=False,
                    sampling={**CONFIG, "stop_token_ids":stops}, engine="vllm",
                    vllm_version=version("vllm"), seed=SEED)
    if args.figure_d_inputs:
        protocol.update(figure_d_inputs_sha256=FIG_D_DIGEST, batch_size=batch_size,
                        seed_rule="20260928 + zero-based batch index")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = validate_saved(args.output, prepared, args.model, protocol)
        if len(records) == len(prepared) and args.pawsx_items is None:
            print(f"Already complete: {args.output}", flush=True)
            return
        from vllm import LLM, SamplingParams

        window = max(4096, ((max(len(ids) for _, _, ids in prepared)+CONFIG["max_tokens"]+1023)//1024)*1024)
        memory = args.gpu_memory or {"q9":.62,"q27":.76}.get(args.model, .55)
        settings = dict(model=str(model_path), skip_tokenizer_init=True, tensor_parallel_size=1,
                        dtype="bfloat16", gpu_memory_utilization=memory, max_model_len=window,
                        max_num_seqs=36, max_num_batched_tokens=max(8192,window), enforce_eager=True,
                        generation_config="vllm", enable_prefix_caching=True, enable_chunked_prefill=True,
                        seed=SEED, disable_log_stats=True)
        if cfg["model_type"] == "gemma3" or args.model in ("q9","q27"):
            settings.update(limit_mm_per_prompt={"image":0}, skip_mm_profiling=True, mm_processor_cache_gb=0)
            if args.model in ("q9","q27"):
                settings["limit_mm_per_prompt"]["video"] = 0
        print(f"Loading {model_path} ({memory:.0%} GPU memory), context {window}", flush=True)
        llm = LLM(**settings)
        params = SamplingParams(**CONFIG, stop_token_ids=stops, detokenize=False)
        for start in range(len(records), len(prepared), batch_size):
            batch = prepared[start:start+batch_size]
            if args.figure_d_inputs:
                policy = dict(CONFIG, seed=SEED + start//batch_size)
                params = SamplingParams(**policy, stop_token_ids=stops, detokenize=False)
            results = llm.generate([{"prompt_token_ids":ids} for _,_,ids in batch], params, use_tqdm=False)
            if len(results) != len(batch):
                raise ValueError("Incomplete generation batch")
            for (src, prompt, ids), result in zip(batch, results):
                if list(result.prompt_token_ids) != ids:
                    raise ValueError("Generation returned for a different input")
                answer = result.outputs[0]
                if answer.finish_reason not in ("length","stop"):
                    raise ValueError(f"Unexpected finish reason {answer.finish_reason}")
                token_ids = list(answer.token_ids)
                # Keep exact tokens, including any returned stop ID. Remove terminal markers
                # only from the interpreted note, retaining unexpected reasoning tags to parse them.
                stripped_ids = list(token_ids)
                while stripped_ids and stripped_ids[-1] in stops:
                    stripped_ids.pop()
                raw = tok.decode(stripped_ids, skip_special_tokens=False)
                note = visible_output(raw)
                records.append(dict(**src, model=args.model, prompt=prompt, protocol=protocol,
                                    prompt_tokens=len(ids), output_token_ids=token_ids, raw_output=raw,
                                    raw_sha256=sha(raw), output=note, output_sha256=sha(note),
                                    finish=answer.finish_reason, stop_reason=answer.stop_reason))
            persist(args.output, records)
            print(f"{args.model}: {len(records)}/{len(prepared)}", flush=True)
        validate_saved(args.output, prepared, args.model, protocol)
        if args.pawsx_items is not None:
            from pawsx_eval import evaluate_pawsx
            evaluate_pawsx(llm, args.model, model_path, args.pawsx_items, args.pawsx_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--figure-d-inputs", type=Path, help="Use the exact writing instruction, article order and batch seed schedule of Figure 5d")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu-memory", type=float)
    parser.add_argument("--pawsx-items", type=Path)
    parser.add_argument("--pawsx-output", type=Path)
    args = parser.parse_args()
    if (args.pawsx_items is None) != (args.pawsx_output is None):
        parser.error("Provide both --pawsx-items and --pawsx-output")
    if args.pawsx_items is not None and args.model not in ("q9", "q27"):
        parser.error("PAWS-X is already measured for the other six model versions")
    if args.gpu_memory is not None and not 0 < args.gpu_memory < 1:
        parser.error("--gpu-memory must be between 0 and 1")
    run(args)
