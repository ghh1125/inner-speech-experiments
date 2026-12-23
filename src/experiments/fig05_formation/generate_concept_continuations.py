"""Sample paired continuations from the 0.2B pretraining checkpoints for Fig. 5."""
import argparse
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM

from score_first_token_script_probability import PROMPT, select_checkpoints

MAX_NEW_TOKENS = 32
SEED = 20261204


def common_uniforms(concept_id, steps=MAX_NEW_TOKENS):
    seed_material = f"fig05-sequence-v1/{SEED}/{concept_id}".encode("utf8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:16], "little")
    return np.random.Generator(np.random.PCG64(seed)).random(steps)


def checkpoint_order(root):
    states = list(select_checkpoints(root))
    end = max(n for _, n, _ in states)
    first = min(n for _, n, _ in states if n > 0)
    return sorted(states, key=lambda s: (s[1] not in (0, first, end), s[1], s[0]))


def group_inputs(ids, size):
    lengths = defaultdict(list)
    for i, row in enumerate(ids):
        lengths[len(row)].append(i)
    return [group[k:k+size] for group in lengths.values() for k in range(0, len(group), size)]


@torch.inference_mode()
def sample_batch(model, prompts, uniforms, eos, check_cache=False):
    current = prompts
    cache = None
    sampled = []
    for step in range(MAX_NEW_TOKENS):
        result = model.model(input_ids=current, past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        logits = model.lm_head(result.last_hidden_state[:, -1, :]).float()
        probabilities = logits.softmax(-1)
        if check_cache and step == 1:
            full = torch.cat((prompts[:1], current[:1]), dim=1)
            check = model.model(input_ids=full, use_cache=False).last_hidden_state[:, -1, :]
            check = model.lm_head(check).float().softmax(-1)
            assert (check - probabilities[:1]).abs().max().item() < 3e-5
        # Preserve the full categorical distribution in token-ID order. Using a
        # shared uniform variate pairs equivalent stochastic draws across checkpoints.
        cdf = probabilities.cumsum(dim=-1, dtype=torch.float64)
        threshold = uniforms[:, step:step+1] * cdf[:, -1:]
        current = torch.searchsorted(cdf, threshold.contiguous(), right=True)
        sampled.append(current)
    ids = torch.cat(sampled, dim=-1).cpu().tolist()
    return [seq[:seq.index(eos)+1] if eos in seq else seq for seq in ids]


@torch.inference_mode()
def run(root, materials, out, batch_size, slot, workers):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_path = root / "prepared/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_path))
    settings = json.loads((root / "runs/stage-a/configuration.json").read_text())["model_config"]
    config = Qwen3Config(**settings)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).to("cuda").eval()
    assert config.eos_token_id == 2 and config.vocab_size == tok.get_vocab_size()
    records = [r for r in map(json.loads, materials.read_text().splitlines()) if r["domain"] != "formula"]
    prompts = [PROMPT.format(meaning=r["forms"]["en"]) for r in records]
    ids = [r.ids for r in tok.encode_batch(prompts)]
    assert len({r["id"] for r in records}) == len({tuple(row) for row in ids}) == 1378
    uniforms = np.stack([common_uniforms(r["id"]) for r in records])
    groups = group_inputs(ids, batch_size)
    batches = [(ix, torch.tensor([ids[j] for j in ix], device="cuda"),
                torch.as_tensor(uniforms[ix], device="cuda")) for ix in groups]
    meta = {"seed": SEED, "prompt": PROMPT, "n_concepts": len(records), "max_new_tokens": MAX_NEW_TOKENS,
            "sampling": "temperature 1, full 65536-token softmax, no top-k or top-p. Same per-step uniform per concept at all checkpoints; inverse CDF in token-ID order. EOS ends the recorded answer (including its token ID).",
            "sampling_rng": "NumPy PCG64 seeded for each concept by the first 128 bits of SHA256 of UTF-8 fig05-sequence-v1/{seed}/{concept_id}, interpreted as a little-endian unsigned integer.",
            "generated_text": "Decode only generated token IDs in one pass, skipping all special tokens (including EOS).",
            "dtype": "FP32 model/softmax, FP64 cumulative sum, CUDA SDPA, TF32 off; KV cache; unpadded equal-length batches.",
            "n_checkpoints": len(checkpoint_order(root)), "eos_id": 2, "special_ids": [0, 1, 2, 3],
            "materials_sha256": hashlib.sha256(materials.read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "uniforms_sha256": hashlib.sha256(uniforms.astype("<f8").tobytes()).hexdigest(),
            "torch_version": str(torch.__version__), "numpy_version": np.__version__}
    meta_path = out / "generation-metadata.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta
    else:
        tmp = out / f".metadata-{os.getpid()}.json"
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, meta_path)
    for ordinal, (branch, tokens, checkpoint) in enumerate(checkpoint_order(root)):
        if ordinal % workers != slot:
            continue
        target = out / f"{branch}-{tokens:09d}.jsonl.gz"
        if target.exists():
            with gzip.open(target, "rt") as source:
                assert sum(1 for _ in source) == len(records)
            continue
        start = time.monotonic()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True),
                              strict=True)
        outputs = [None] * len(records)
        for i, (ix, inputs, u) in enumerate(batches):
            for j, seq in zip(ix, sample_batch(model, inputs, u, config.eos_token_id, check_cache=i == 0)):
                outputs[j] = seq
        tmp = out / f".{target.name}.{os.getpid()}.partial"
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            for r, seq in zip(records, outputs):
                result = {"branch": branch, "additional_tokens": tokens, "concept_id": r["id"],
                          "english_label": r["forms"]["en"], "generated_token_ids": seq, "n_tokens": len(seq),
                          "stopped_eos": seq[-1] == config.eos_token_id,
                          "generated_text": tok.decode(seq, skip_special_tokens=True)}
                stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, target)
        print(branch, tokens, len(records), f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "materials", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=160)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.slot < args.workers
    run(args.root, args.materials, args.out, args.batch_size, args.slot, args.workers)
