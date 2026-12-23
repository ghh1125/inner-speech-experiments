"""Extend Figure 5d's frozen news generation protocol to the specified paired checkpoints."""
import argparse
import contextlib
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


KEYS = ("q35-9b-base", "llama32-3b-base", "llama32-3b-it")
BATCH_SIZE = 64
# Meta's template may insert today's date. Both checkpoints must see identical text.
LLAMA_DATE = "08 Dec 2026"
LEGACY_CODE = Path(__file__).resolve().parents[2] / "pawsx-neutral-news"


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def chat_template(formatter):
    config = json.loads((formatter / "tokenizer_config.json").read_text())
    path = formatter / "chat_template.jinja"
    template = path.read_text() if path.is_file() else config["chat_template"]
    if isinstance(template, list):
        template = next(item["template"] for item in template if item["name"] == "default")
    if isinstance(template, dict):
        template = template["default"]
    return template, config


def tokenizer_token(config, name):
    token = config.get(name)
    return token.get("content") if isinstance(token, dict) else token


def declared_stops(path):
    result = set()
    for name in ("config.json", "generation_config.json"):
        file = path / name
        if not file.is_file():
            continue
        cfg = json.loads(file.read_text())
        for part in (cfg, cfg.get("text_config", {})):
            eos = part.get("eos_token_id")
            if eos is not None:
                result.update(eos if isinstance(eos, list) else [eos])
    return result


def format_news(args, hist, news, instruction):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    template, config = chat_template(args.formatter)
    native = PreTrainedTokenizerFast(
        tokenizer_file=str(args.formatter / "tokenizer.json"), chat_template=template,
        **{name:tokenizer_token(config, name) for name in ("bos_token", "eos_token", "unk_token", "pad_token")
           if tokenizer_token(config, name) is not None},
    )
    target = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    qwen = args.model == "q35-9b-base"
    required_ends = ("<|endoftext|>", "<|im_end|>") if qwen else ("<|end_of_text|>", "<|eot_id|>")
    stops = declared_stops(args.formatter)
    for text in required_ends:
        token = target.token_to_id(text)
        if token is None or native.convert_tokens_to_ids(text) != token:
            raise ValueError(f"Unmatched end marker {text}")
        stops.add(token)
    for token in stops:
        if target.id_to_token(token) != native.convert_ids_to_tokens(token):
            raise ValueError(f"Paired checkpoints use different stop token {token}")

    prepared = []
    with contextlib.ExitStack() as opened:
        reference = opened.enter_context(args.q9_notes.open()) if qwen else None
        for item in news:
            body = instruction + "\n\n" + item["source"].strip()
            kwargs = {"enable_thinking": False} if qwen else {"date_string": LLAMA_DATE}
            prompt = native.apply_chat_template([{"role":"user", "content":body}], tokenize=False,
                                                add_generation_prompt=True, **kwargs)
            if body not in prompt:
                raise ValueError(f"Formatting changed source or instruction: {item['case_id']}")
            ids = target.encode(prompt, add_special_tokens=False).ids
            ref_ids = native.encode(prompt, add_special_tokens=False)
            if target.decode(ids, skip_special_tokens=False) != prompt:
                raise ValueError(f"Prompt roundtrip changed text: {item['case_id']}")
            if ids != ref_ids:
                # Base tokenizers can represent the empty thinking tag using ordinary tokens.
                # Accept only a difference inside the final assistant template suffix, and
                # only if both decoders recover the exact same Unicode text.
                cutoff = prompt.rindex(body) + len(body)
                prefix = prompt[:cutoff]
                if (not qwen or target.encode(prefix, add_special_tokens=False).ids != native.encode(prefix, add_special_tokens=False)
                        or native.decode(ref_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != prompt):
                    raise ValueError(f"Unexpected paired tokenizer difference: {item['case_id']}")
            if qwen:
                saved = json.loads(next(reference))
                protocol = saved["protocol"]
                if (saved["model"] != "q9" or saved["case_id"] != item["case_id"] or
                        saved["source_sha256"] != item["source_sha256"] or saved["prompt"] != prompt or
                        saved["prompt_tokens"] != len(ref_ids) or protocol["sampling"] != dict(hist.CONFIG, stop_token_ids=sorted(stops))
                        or protocol["instruction"] != instruction or protocol["template_sha256"] != hist.sha(template)
                        or protocol["figure_d_inputs_sha256"] != hist.FIG_D_DIGEST):
                    raise ValueError(f"Archived Qwen post-training prompt or settings differ: {item['case_id']}")
            prepared.append((item, prompt, ids))
        if qwen and reference.readline():
            raise ValueError("Archived Qwen notes have extra cases")
    return target, prepared, sorted(stops), hist.sha(template)


def generate(args):
    import generate_notes as hist

    if (args.model == "q35-9b-base") != bool(args.q9_notes):
        raise ValueError("Supply --q9-notes exactly when generating Qwen3.5-9B Base")
    model_config = hist.read_config(args.checkpoint / "config.json")
    expected_type = "qwen3_5" if args.model == "q35-9b-base" else "llama"
    if model_config["model_type"] != expected_type:
        raise ValueError(f"Expected {expected_type} at {args.checkpoint}")
    news, instruction = hist.figure_d_inputs(args.figure_d_inputs, hist.read_news(args.input))
    tok, prepared, stops, template_hash = format_news(args, hist, news, instruction)
    protocol = dict(input_sha256=hist.NEWS_DIGEST, instruction=instruction, checkpoint=str(args.checkpoint),
                    config_sha256=hist.sha((args.checkpoint / "config.json").read_bytes()),
                    tokenizer_sha256=hist.sha((args.checkpoint / "tokenizer.json").read_bytes()),
                    template_model=str(args.formatter), template_sha256=template_hash, enable_thinking=False,
                    sampling=dict(hist.CONFIG, stop_token_ids=stops), engine="vllm",
                    vllm_version=version("vllm"), seed=hist.SEED, figure_d_inputs_sha256=hist.FIG_D_DIGEST,
                    batch_size=BATCH_SIZE, seed_rule="20260928 + zero-based batch index")
    if expected_type == "llama":
        protocol["template_date_string"] = LLAMA_DATE
    if args.check_only:
        print(json.dumps(dict(model=args.model, cases=len(prepared), max_input_tokens=max(len(r[2]) for r in prepared),
                              protocol=protocol)), flush=True)
        return
    with lock(args.output.with_suffix(".lock")):
        records = hist.validate_saved(args.output, prepared, args.model, protocol)
        if len(records) == len(prepared):
            return
        if len(records) % BATCH_SIZE:
            raise ValueError("Incomplete stored batch; restart from the last complete batch.")
        from vllm import LLM, SamplingParams
        window = max(4096, ((max(len(ids) for _, _, ids in prepared) + hist.CONFIG["max_tokens"] + 1023)//1024)*1024)
        mm = dict(limit_mm_per_prompt={"image":0,"video":0}, skip_mm_profiling=True, mm_processor_cache_gb=0) if expected_type == "qwen3_5" else {}
        llm = LLM(model=str(args.checkpoint), skip_tokenizer_init=True, tensor_parallel_size=1, dtype="bfloat16",
                  gpu_memory_utilization=args.gpu_memory, max_model_len=window, max_num_seqs=36,
                  max_num_batched_tokens=max(8192,window), enforce_eager=True, generation_config="vllm",
                  enable_prefix_caching=True, enable_chunked_prefill=True, seed=hist.SEED, disable_log_stats=True, **mm)
        for start in range(len(records), len(prepared), BATCH_SIZE):
            batch = prepared[start:start+BATCH_SIZE]
            params = SamplingParams(**dict(hist.CONFIG, seed=hist.SEED+start//BATCH_SIZE),
                                    stop_token_ids=stops, detokenize=False)
            results = llm.generate([{"prompt_token_ids":ids} for _,_,ids in batch], params, use_tqdm=False)
            for (src,prompt,ids), result in zip(batch, results, strict=True):
                answer, = result.outputs
                if list(result.prompt_token_ids) != ids or answer.finish_reason not in ("stop", "length"):
                    raise ValueError(f"Unexpected response: {src['case_id']}")
                token_ids = list(answer.token_ids)
                end = len(token_ids)
                while end and token_ids[end-1] in stops:
                    end -= 1
                raw = tok.decode(token_ids[:end], skip_special_tokens=False)
                note = hist.visible_output(raw)
                records.append(dict(**src, model=args.model, prompt=prompt, protocol=protocol,
                                    prompt_tokens=len(ids), output_token_ids=token_ids, raw_output=raw, raw_sha256=hist.sha(raw),
                                    output=note, output_sha256=hist.sha(note), finish=answer.finish_reason, stop_reason=answer.stop_reason))
            hist.persist(args.output, records)
            print(f"{args.model}: {len(records)}/{len(prepared)}",flush=True)
        hist.validate_saved(args.output, prepared, args.model, protocol)


def judge(args):
    import judge_notes as hist
    args.reference = args.reference or args.legacy_code.parent / "semantic-ability-inner-speech/measured"
    args.figure_d_code = args.figure_d_code or args.legacy_code.parent / "posttraining-expression-metrics/rescore_inner_speech.py"
    with lock(args.output / ".judge.lock"):
        hist.judge(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--model", required=True, choices=KEYS)
    for name in ("checkpoint", "formatter", "input", "figure-d-inputs", "output"):
        gen.add_argument("--"+name, type=Path, required=True)
    gen.add_argument("--q9-notes", type=Path)
    gen.add_argument("--check-only", action="store_true", help="Validate all rendered prompts on CPU")
    gen.add_argument("--gpu-memory", type=float, default=.62)
    gen.set_defaults(run=generate)
    check = commands.add_parser("judge")
    check.add_argument("--models", nargs="+", required=True, choices=KEYS)
    for name in ("notes", "output"):
        check.add_argument("--"+name, type=Path, required=True)
    for name in ("reference", "figure-d-code", "checkpoint"):
        check.add_argument("--"+name, type=Path)
    check.set_defaults(run=judge)
    for p in (gen,check):
        p.add_argument("--legacy-code", type=Path, default=LEGACY_CODE)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy_code.resolve()))
    for k,v in {"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false",
                "VLLM_WORKER_MULTIPROC_METHOD":"spawn","NCCL_IB_DISABLE":"1","VLLM_USE_FLASHINFER_SAMPLER":"0"}.items():
        os.environ.setdefault(k,v)
    args.run(args)


if __name__ == "__main__":
    main()
