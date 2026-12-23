#!/usr/bin/env python3
"""Stage C: continue the multilingual model with emoji, symbol, and formula text.

This is one observational trajectory, not a BT-supervised training run.  It
continues the completed multilingual Stage B state and keeps the optimizer,
random state, tokenizer, and learning-rate schedule continuous.  The two
training sources are frozen before the first update:

* 50% natural documents containing emoji, drawn across all ready languages;
* 50% English mathematical/formula text, the available source of structured
  symbols (there is no separate general-symbol pool).

At fixed checkpoints it saves raw neutral-prompt generations and paired-choice
understanding scores for emoji, relation-symbol, and formula expressions.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import signal
import time
from pathlib import Path

import emoji
import numpy as np
import regex
import torch
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import Qwen3Config, Qwen3ForCausalLM

from train_foundation import BATCH_TOKENS, MICRO, SEQ, lr_at
from train_stage_b import save, sha, storage_guard


TARGET_TOKENS = 80_000_000
TARGET_STEPS = math.ceil(TARGET_TOKENS / BATCH_TOKENS)
EMOJI_WEIGHT = 0.50
FORMULA_WEIGHT = 0.50
STOP = False


def stop(*_):
    global STOP
    STOP = True


class WindowSampler:
    """No-repeat sampling from fixed target-bearing (SEQ + 1)-token windows."""
    def __init__(self, pools, weights):
        self.weights = weights
        self.keys = sorted(weights)
        self.arrays = {}
        self.counts = {key: 0 for key in self.keys}
        self.affine = {}
        for key in self.keys:
            item = pools[key]
            path = Path(item["path"])
            windows = int(item["windows"])
            if path.stat().st_size != windows * (SEQ + 1) * 4:
                raise RuntimeError(f"Corrupt target-context windows: {key}")
            array = np.memmap(path, dtype="<u4", mode="r").reshape(windows, SEQ + 1)
            if len(array) < 64:
                raise RuntimeError(f"Too few target-context windows: {key}")
            self.arrays[key] = array
            multiplier = 1000003
            while math.gcd(multiplier, len(array)) != 1:
                multiplier += 2
            offset = int(hashlib.sha256(("42:" + key).encode()).hexdigest()[:12], 16) % len(array)
            self.affine[key] = (len(array), multiplier, offset)

    def indices(self):
        result = []
        total = sum(self.counts.values())
        for ordinal in range(total, total + 64):
            key = max(self.keys, key=lambda item: ((ordinal + 1) * self.weights[item] - self.counts[item], item))
            length, multiplier, offset = self.affine[key]
            index = self.counts[key]
            if index >= length:
                raise RuntimeError(f"Target-context pool exhausted: {key}")
            actual = (index * multiplier + offset) % length
            self.counts[key] += 1
            result.append((key, actual))
        return result

    def batch(self):
        indices = self.indices()
        batch = np.stack([np.asarray(self.arrays[key][index], dtype=np.int64) for key, index in indices])
        return torch.from_numpy(batch), hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def feature_counts(text):
    """Observable forms only; their presence is not treated as semantic success."""
    return {
        "emoji_count": len(emoji.emoji_list(text)),
        "relation_symbol_count": len(re.findall(r"[→←↔⇒⇐∅≠≤≥≈]", text)),
        "formula_symbol_count": len(re.findall(r"[=+*/×÷√∑∫<>]", text)),
        "latex_command_count": len(re.findall(r"\\(?:frac|sum|sqrt|int|alpha|beta)\b", text)),
        "script_counts": {
            name: len(regex.findall(r"\p{Script=" + name + r"}", text))
            for name in ("Latin", "Han", "Hiragana", "Katakana", "Hangul")
        },
    }


def generation_cases():
    """Fixed synthetic facts are held out from the training pools before Stage C."""
    base = [
        {
            "id": "emoji_relation_en",
            "category": "emoji",
            "source": "Nora gave Leo two red books about Mars. Leo gave Nora no books.",
            "prompt": "Text: Nora gave Leo two red books about Mars. Leo gave Nora no books.\nBrief record:",
            "atoms": [r"nora", r"leo", r"(?:two|2)", r"(?:red)", r"mars", r"(?:no|0|none|∅)"],
        },
        {
            "id": "emoji_relation_zh",
            "category": "emoji",
            "source": "明给丽三张蓝色月球地图，丽没有给明任何地图。",
            "prompt": "Text: 明给丽三张蓝色月球地图，丽没有给明任何地图。\nBrief record:",
            "atoms": [r"明", r"丽", r"(?:三|3)", r"(?:蓝|blue)", r"(?:月球|moon)", r"(?:没有|无|0|∅)"],
        },
        {
            "id": "symbol_schedule_en",
            "category": "relation_symbol",
            "source": "The science team met on Tuesday at 09:00 in room 4. The meeting was not cancelled.",
            "prompt": "Text: The science team met on Tuesday at 09:00 in room 4. The meeting was not cancelled.\nBrief record:",
            "atoms": [r"(?:tuesday|tue)", r"09:00", r"(?:room|rm)\s*4|4", r"(?:not cancelled|not canceled|no cancel|¬|≠)"],
        },
        {
            "id": "symbol_schedule_zh",
            "category": "relation_symbol",
            "source": "航天组在周五14:30于8号房间开会，会议没有取消。",
            "prompt": "Text: 航天组在周五14:30于8号房间开会，会议没有取消。\nBrief record:",
            "atoms": [r"(?:周五|friday|fri)", r"14:30", r"(?:8号|room\s*8|rm\s*8|8)", r"(?:没有取消|未取消|not cancelled|¬|≠)"],
        },
        {
            "id": "formula_sensor_en",
            "category": "formula",
            "source": "A sensor measured 20 degrees Celsius before sunrise and 24 degrees Celsius at noon. The temperature increased by 4 degrees.",
            "prompt": "Text: A sensor measured 20 degrees Celsius before sunrise and 24 degrees Celsius at noon. The temperature increased by 4 degrees.\nBrief record:",
            "atoms": [r"20", r"24", r"4", r"(?:sunrise|dawn|pre)", r"(?:noon)"],
        },
        {
            "id": "formula_sensor_zh",
            "category": "formula",
            "source": "传感器在日出前测得20摄氏度，正午测得24摄氏度，温度上升了4摄氏度。",
            "prompt": "Text: 传感器在日出前测得20摄氏度，正午测得24摄氏度，温度上升了4摄氏度。\nBrief record:",
            "atoms": [r"20", r"24", r"4", r"(?:日出|sunrise|dawn)", r"(?:正午|noon)"],
        },
    ]
    return base


def understanding_cases():
    """Balanced true/false choices prevent a fixed answer-position preference."""
    pairs = [
        ("emoji_books_forward", "Record: Nora→Leo: 2📚; Leo→Nora: ∅.\nQuestion: How many books did Leo give Nora?\nAnswer:", " 0", " 2", 0, "emoji"),
        ("emoji_books_reverse", "Record: Nora→Leo: ∅; Leo→Nora: 2📚.\nQuestion: How many books did Leo give Nora?\nAnswer:", " 2", " 0", 0, "emoji"),
        ("emoji_maps_forward", "Record: 明→丽: 3🗺️; 丽→明: 0🗺️.\nQuestion: 丽给明几张地图？\nAnswer:", " 0", " 3", 0, "emoji"),
        ("emoji_maps_reverse", "Record: 明→丽: 0🗺️; 丽→明: 3🗺️.\nQuestion: 丽给明几张地图？\nAnswer:", " 3", " 0", 0, "emoji"),
        ("symbol_cancel_no", "Record: Tue 09:00, Rm4; meeting ≠ cancelled.\nQuestion: Was the meeting cancelled?\nAnswer:", " no", " yes", 0, "relation_symbol"),
        ("symbol_cancel_yes", "Record: Tue 09:00, Rm4; meeting = cancelled.\nQuestion: Was the meeting cancelled?\nAnswer:", " yes", " no", 0, "relation_symbol"),
        ("symbol_order_less", "Record: x=4, y=7, x<y.\nQuestion: Is x smaller than y?\nAnswer:", " yes", " no", 0, "relation_symbol"),
        ("symbol_order_greater", "Record: x=8, y=3, x>y.\nQuestion: Is x smaller than y?\nAnswer:", " no", " yes", 0, "relation_symbol"),
        ("formula_multiply", "Record: 3+5=8; 3×5=15.\nQuestion: What is 3×5?\nAnswer:", " 15", " 8", 0, "formula"),
        ("formula_add", "Record: 3+5=8; 3×5=15.\nQuestion: What is 3+5?\nAnswer:", " 8", " 15", 0, "formula"),
        ("formula_delta_up", "Record: T_dawn=20°C; T_noon=24°C; ΔT=+4°C.\nQuestion: Did temperature increase?\nAnswer:", " yes", " no", 0, "formula"),
        ("formula_delta_down", "Record: T_dawn=24°C; T_noon=20°C; ΔT=-4°C.\nQuestion: Did temperature increase?\nAnswer:", " no", " yes", 0, "formula"),
    ]
    return [
        {"id": ident, "prompt": prompt, "candidates": [left, right], "correct": correct, "category": category}
        for ident, prompt, left, right, correct, category in pairs
    ]


def make_protocol(root):
    out = root / "runs" / "stage-c"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    storage_guard(root, 8 * 1024**3)
    stage_a = json.loads((root / "runs" / "stage-a" / "complete.json").read_text())
    stage_b = json.loads((root / "runs" / "stage-b" / "complete.json").read_text())
    if stage_a["steps"] != 12208 or stage_b["steps"] != 6104:
        raise RuntimeError("Stage A/B parent trajectory is incomplete or unexpected")
    prep = json.loads((root / "prepared" / "manifest.json").read_text())
    tokenizer_path = root / "prepared" / "tokenizer.json"
    if sha(tokenizer_path) != prep["tokenizer_sha256"]:
        raise RuntimeError("Frozen tokenizer mismatch")

    context_manifest_path = root / "stage-c-contexts" / "manifest.json"
    if not context_manifest_path.exists():
        raise RuntimeError("Stage-C target contexts are missing; run build_stage_c_contexts.py first")
    context_manifest = json.loads(context_manifest_path.read_text(encoding="utf-8"))
    if not context_manifest.get("train_ready") or context_manifest.get("tokenizer_sha256") != prep["tokenizer_sha256"]:
        raise RuntimeError("Stage-C target contexts are not ready or use a different tokenizer")
    if context_manifest.get("window_tokens") != SEQ + 1 or context_manifest.get("target_steps") != TARGET_STEPS:
        raise RuntimeError("Stage-C target-context shape or budget mismatch")
    pools = context_manifest["pools"]
    if set(pools) != {"emoji", "formula"}:
        raise RuntimeError("Stage-C requires exactly emoji and formula target-context pools")
    for key, item in pools.items():
        file = Path(item["path"])
        expected = int(item["windows"]) * (SEQ + 1) * 4
        if not file.exists() or file.stat().st_size != expected or sha(file) != item["sha256"]:
            raise RuntimeError(f"Corrupt Stage-C target contexts: {key}")

    weights = {"emoji": EMOJI_WEIGHT, "formula": FORMULA_WEIGHT}
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("Stage C recipe does not sum to one")

    sampler = WindowSampler(pools, weights)
    seen = {key: set() for key in pools}
    for _ in range(TARGET_STEPS):
        for key, index in sampler.indices():
            if index in seen[key]:
                raise RuntimeError(f"Repeated Stage C sequence: {key}")
            seen[key].add(index)
    allocation = {
        "sequences": sampler.counts,
        "tokens": {key: count * SEQ for key, count in sampler.counts.items()},
    }
    if sum(allocation["tokens"].values()) != TARGET_STEPS * BATCH_TOKENS:
        raise RuntimeError("Stage C token allocation mismatch")

    parent = root / "runs" / "stage-b" / "latest.pt"
    state = torch.load(parent, map_location="cpu", weights_only=False)
    global_parent_step = stage_a["steps"] + stage_b["steps"]
    optimizer_steps = {int(value["step"].item()) for value in state["optimizer"]["state"].values()}
    if state.get("branch_step") != stage_b["steps"] or optimizer_steps != {global_parent_step}:
        raise RuntimeError("Stage B optimizer state is not a continuous parent")
    if state.get("mode") != "stage-b":
        raise RuntimeError("Stage C must continue the multilingual Stage B branch")
    del state
    gc.collect()

    eval_millions = [0, 5, 10, 20, 40, 60, 80]
    eval_steps = sorted(set(math.ceil(m * 1_000_000 / BATCH_TOKENS) for m in eval_millions))
    protocol = {
        "version": "stage-c-emoji-symbol-formula-v1",
        "parent_checkpoint": str(parent),
        "parent_sha256": sha(parent),
        "parent_stage": "stage-b-multilingual",
        "parent_global_step": global_parent_step,
        "parent_tokens": int(stage_a["tokens"]) + int(stage_b["tokens"]),
        "tokenizer_sha256": prep["tokenizer_sha256"],
        "target_steps": TARGET_STEPS,
        "target_tokens_requested": TARGET_TOKENS,
        "tokens_per_stage": TARGET_STEPS * BATCH_TOKENS,
        "batch_tokens": BATCH_TOKENS,
        "sequence_length": SEQ,
        "micro_batch": MICRO,
        "gradient_accumulation": 16,
        "seed": 42,
        "world_size": 1,
        "optimizer": "Continue the Stage-B AdamW state; do not reset",
        "learning_rate": "Continue the original 4B-token cosine schedule at global parent step",
        "recipe": {
            "emoji_natural_text": {"weight": EMOJI_WEIGHT, "source": "target-bearing emoji contexts from all ready languages"},
            "formula_and_math_symbols": {"weight": FORMULA_WEIGHT, "source": "target-bearing math_en contexts"},
        },
        "pools": pools,
        "weights": weights,
        "allocation": allocation,
        "context_manifest_path": str(context_manifest_path),
        "context_manifest_sha256": sha(context_manifest_path),
        "formula_pool_note": "math_en is the ready formula/symbol source; math_zh is not used because its source preparation did not complete.",
        "training": "Next-token cross-entropy on target-bearing natural-language contexts only; no NL-BT targets and no hand-authored mixed-form demonstrations.",
        "eval_steps": eval_steps,
        "generation_cases": generation_cases(),
        "understanding_cases": understanding_cases(),
        "generation_decoding": {"do_sample": False, "max_new_tokens": 96},
        "interpretation": "A form counts as effectively used only when the raw output is shorter, contains a category form, and retains all literal fact atoms. Raw outputs are always retained for review.",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save(path, protocol)
    return protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=float, default=28800)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.root
    protocol = make_protocol(root)
    if args.prepare_only:
        print(json.dumps({
            "target_steps": protocol["target_steps"],
            "tokens_per_stage": protocol["tokens_per_stage"],
            "recipe": protocol["recipe"],
            "allocation": protocol["allocation"],
            "eval_steps": protocol["eval_steps"],
        }, ensure_ascii=False, indent=2))
        return

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one explicitly selected GPU is required")
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    start = time.monotonic()
    out = root / "runs" / ("stage-c-smoke" if args.smoke else "stage-c")
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out / ".train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not args.smoke and (out / "complete.json").exists():
        raise RuntimeError("Stage C is already complete")

    config = Qwen3Config(**json.loads((root / "runs" / "stage-a" / "configuration.json").read_text())["model_config"])
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).cuda()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != 202402304:
        raise RuntimeError(f"Unexpected parameter count: {parameters}")
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
         {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
        lr=3e-4, betas=(0.9, 0.95), fused=True,
    )
    protocol_sha256 = sha(root / "runs" / "stage-c" / "protocol.json")
    resume = out / "latest.pt"
    state = torch.load(resume if resume.exists() else protocol["parent_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    sampler = WindowSampler(protocol["pools"], protocol["weights"])
    if resume.exists():
        if state.get("mode") != "stage-c" or state.get("protocol_sha256") != protocol_sha256:
            raise RuntimeError("Stage C resume state does not match frozen protocol")
        step = int(state["branch_step"])
        sampler.counts = state["sampler_counts"].copy()
        rng = state["rng"]
    else:
        step = 0
        rng = state["rng"]

    def set_rng(value):
        random.setstate(value["python"])
        np.random.set_state(value["numpy"])
        torch.set_rng_state(value["torch"])
        torch.cuda.set_rng_state(value["cuda"])

    def get_rng():
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        }

    set_rng(rng)
    del state
    gc.collect()
    configuration = {
        "mode": "stage-c",
        "protocol_sha256": protocol_sha256,
        "parent_sha256": protocol["parent_sha256"],
        "model_config": config.to_dict(),
        "parameters": parameters,
        "target_steps": TARGET_STEPS,
        "batch_tokens": BATCH_TOKENS,
        "gradient_accumulation": 16,
        "initial_global_optimizer_step": protocol["parent_global_step"],
        "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "trainer_sha256": sha(Path(__file__)),
        "started_epoch": time.time(),
    }
    save(out / "configuration.json", configuration)
    tokenizer = Tokenizer.from_file(str(root / "prepared" / "tokenizer.json"))

    def mark(status, **extra):
        save(out / "status.json", {
            "state": status,
            "mode": "stage-c",
            "step": step,
            "branch_tokens": step * BATCH_TOKENS,
            "total_trajectory_tokens": protocol["parent_tokens"] + step * BATCH_TOKENS,
            "target_steps": TARGET_STEPS,
            "elapsed_seconds": time.monotonic() - start,
            "updated_epoch": time.time(),
            **extra,
        })

    def checkpoint():
        storage_guard(root, 3 * 1024**3)
        payload = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": get_rng(),
            "sampler_counts": sampler.counts.copy(), "branch_step": step, "mode": "stage-c",
            "protocol_sha256": protocol_sha256,
        }
        temporary = out / "latest.pt.tmp"
        torch.save(payload, temporary)
        temporary.replace(out / "latest.pt")

    def snapshot():
        storage_guard(root, 500 * 1024**2)
        tensors, cached = {}, {}
        for key, value in model.state_dict().items():
            identity = (value.data_ptr(), tuple(value.shape), tuple(value.stride()))
            if identity not in cached:
                cached[identity] = value.detach().cpu().to(torch.bfloat16)
            tensors[key] = cached[identity]
        label = "final" if step == TARGET_STEPS else str(step)
        temporary = out / f"weights-{label}.tmp"
        torch.save(tensors, temporary)
        temporary.replace(out / f"weights-{label}.pt")
        save(out / f"weights-{label}.json", {
            "branch_step": step,
            "branch_tokens": step * BATCH_TOKENS,
            "total_trajectory_tokens": protocol["parent_tokens"] + step * BATCH_TOKENS,
            "model_config": config.to_dict(),
        })

    def candidate_score(prompt, completion):
        prefix = tokenizer.encode(prompt).ids
        suffix = tokenizer.encode(completion).ids
        ids = torch.tensor([prefix + suffix], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, use_cache=False).logits[0, len(prefix) - 1:-1].float()
        return float(logits.log_softmax(-1).gather(1, torch.tensor(suffix, device="cuda")[:, None]).sum().item())

    @torch.inference_mode()
    def monitor():
        mark("evaluating")
        prior_rng = get_rng()
        model.eval()
        generations, understanding = [], []
        try:
            for spec in protocol["generation_cases"]:
                seed = 260924 + int(hashlib.sha256(spec["id"].encode()).hexdigest()[:6], 16)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                prompt_ids = tokenizer.encode(spec["prompt"]).ids
                ids = torch.tensor([prompt_ids], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated = model.generate(
                        ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=protocol["generation_decoding"]["max_new_tokens"],
                        do_sample=False, use_cache=True, pad_token_id=0, eos_token_id=2,
                    )[0, len(prompt_ids):].tolist()
                output = tokenizer.decode(generated)
                facts = [bool(re.search(pattern, output, flags=re.IGNORECASE)) for pattern in spec["atoms"]]
                forms = feature_counts(output)
                category_form = {
                    "emoji": forms["emoji_count"] > 0,
                    "relation_symbol": forms["relation_symbol_count"] > 0,
                    "formula": forms["formula_symbol_count"] > 0 or forms["latex_command_count"] > 0,
                }[spec["category"]]
                shorter = bool(output.strip()) and len(output.encode("utf-8")) < len(spec["source"].encode("utf-8"))
                generations.append({
                    **spec, "output": output, "output_token_ids": generated,
                    "output_tokens": len(generated), "output_utf8_bits": len(output.encode("utf-8")) * 8,
                    "source_utf8_bits": len(spec["source"].encode("utf-8")) * 8,
                    "fact_atom_hits": facts, "fact_atom_count": sum(facts), "fact_atom_total": len(facts),
                    "shorter_than_source": shorter, "category_form_present": category_form,
                    "effective_short_record": bool(facts) and all(facts) and shorter and category_form,
                    "forms": forms,
                    "semantic_validity": "raw output retained; literal fact-atom screen is not a full semantic judgment",
                })
            for spec in protocol["understanding_cases"]:
                scores = [candidate_score(spec["prompt"], candidate) for candidate in spec["candidates"]]
                predicted = int(np.argmax(scores))
                understanding.append({
                    **spec, "scores": scores, "prediction": predicted,
                    "correct_prediction": predicted == spec["correct"],
                    "correct_minus_wrong": scores[spec["correct"]] - scores[1 - spec["correct"]],
                })
            categories = ["emoji", "relation_symbol", "formula"]
            summary = {}
            for category in categories:
                g = [row for row in generations if row["category"] == category]
                u = [row for row in understanding if row["category"] == category]
                summary[category] = {
                    "generation_count": len(g),
                    "effective_short_records": sum(row["effective_short_record"] for row in g),
                    "category_form_present": sum(row["category_form_present"] for row in g),
                    "understanding_correct": sum(row["correct_prediction"] for row in u),
                    "understanding_total": len(u),
                    "mean_correct_minus_wrong": float(np.mean([row["correct_minus_wrong"] for row in u])) if u else None,
                }
            result = {
                "mode": "stage-c", "step": step, "branch_tokens": step * BATCH_TOKENS,
                "total_trajectory_tokens": protocol["parent_tokens"] + step * BATCH_TOKENS,
                "protocol_sha256": protocol_sha256, "generations": generations,
                "understanding": understanding, "summary": summary,
                "interpretation": "The same held-out prompts and candidate pairs are used at every checkpoint. Presence alone is not interpreted as ability; inspect raw outputs with fact atoms and paired-choice scores.",
            }
            save(out / f"evaluation-{step}.json", result)
            with (out / "trajectory.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "branch_tokens": step * BATCH_TOKENS, "summary": summary}, ensure_ascii=False) + "\n")
            print("EVALUATION", json.dumps({"step": step, "summary": summary}, ensure_ascii=False), flush=True)
        finally:
            set_rng(prior_rng)
            model.train()

    def train_step(index):
        model.train()
        began = time.monotonic()
        batch, signature = sampler.batch()
        learning_rate = lr_at(protocol["parent_global_step"] + index, False)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda")
        for micro in range(16):
            ids = batch[micro * MICRO:(micro + 1) * MICRO].to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids[:, :-1], use_cache=False).logits
                loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 65536), ids[:, 1:].reshape(-1)) / 16
            loss.backward()
            loss_sum += loss.detach()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(loss_sum) or not torch.isfinite(gradient_norm):
            raise RuntimeError("Non-finite Stage C update blocked")
        optimizer.step()
        torch.cuda.synchronize()
        return {
            "step": index + 1, "tokens": (index + 1) * BATCH_TOKENS,
            "loss": loss_sum.item(), "learning_rate": learning_rate,
            "gradient_norm": gradient_norm.item(), "seconds": time.monotonic() - began,
            "sample_signature": signature,
            "pool_tokens": {key: count * SEQ for key, count in sampler.counts.items()},
            "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }

    if args.smoke:
        first = train_step(0)
        step = 1
        checkpoint()
        reference = train_step(1)
        data = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        sampler.counts = data["sampler_counts"].copy()
        set_rng(data["rng"])
        del data
        gc.collect()
        replay = train_step(1)
        passed = reference["sample_signature"] == replay["sample_signature"] and abs(reference["loss"] - replay["loss"]) < 1e-4
        report = {"passed": passed, "first": first, "reference": reference, "replay": replay,
                  "updates_excluded_from_formal_run": True, "seconds": time.monotonic() - start}
        save(root / "runs" / "stage-c" / "smoke.json", report)
        if not passed:
            raise RuntimeError("Stage C resume smoke failed")
        (out / "latest.pt").unlink()
        print("SMOKE", json.dumps(report), flush=True)
        return

    session_start = step
    mark("initializing", session_start_step=session_start)
    if step == 0:
        snapshot()
        monitor()
        checkpoint()
    logpath = out / "steps.jsonl"
    if logpath.exists():
        rows = [json.loads(line) for line in logpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(row["step"] > step for row in rows):
            (out / "rolled-back-steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows if row["step"] > step), encoding="utf-8")
            logpath.write_text("".join(json.dumps(row) + "\n" for row in rows if row["step"] <= step), encoding="utf-8")

    with logpath.open("a", encoding="utf-8") as log, tqdm(total=TARGET_STEPS, initial=step, desc="stage-c", unit="step", mininterval=15) as bar:
        try:
            for index in range(step, TARGET_STEPS):
                row = train_step(index)
                step = index + 1
                log.write(json.dumps(row) + "\n")
                log.flush()
                bar.update(1)
                bar.set_postfix(loss=f"{row['loss']:.4f}", refresh=False)
                if step % 10 == 0 or step == 1:
                    mark("training", session_start_step=session_start, loss=row["loss"], learning_rate=row["learning_rate"], pool_tokens=row["pool_tokens"])
                    print(json.dumps(row), flush=True)
                if step % 100 == 0:
                    storage_guard(root, 4 * 1024**3)
                    checkpoint()
                if step in protocol["eval_steps"]:
                    snapshot()
                    monitor()
                    checkpoint()
                if STOP or time.monotonic() - start > args.max_wall_seconds - 180:
                    checkpoint()
                    mark("stopped", reason="signal_or_wall_limit")
                    return
            checkpoint()
            mark("complete")
            save(out / "complete.json", {
                "mode": "stage-c", "steps": step, "tokens": step * BATCH_TOKENS,
                "parent_sha256": protocol["parent_sha256"], "protocol_sha256": protocol_sha256,
                "sampler_counts": sampler.counts, "wall_seconds": time.monotonic() - start,
            })
        except Exception as exc:
            mark("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
