"""Administer the original two-order PAWS-X test with an existing vLLM engine."""
import csv
import hashlib
import json
import math
from pathlib import Path


LANGUAGES = ("en", "zh", "ja")
PROMPTS = {
    "en": ("Do the following two sentences have the same meaning?", "Same meaning", "Different meanings", "Answer"),
    "zh": ("下面两个句子的意思相同吗？", "意思相同", "意思不同", "答案"),
    "ja": ("次の二つの文の意味は同じですか。", "意味が同じ", "意味が異なる", "答え"),
}
KEYS = ("split", "id", "lang", "label")
FIELDS = KEYS + ("same_first_A_minus_B", "same_second_A_minus_B", "same_score")


def layouts(row):
    question, same, different, answer = PROMPTS[row["lang"]]
    stem = f'{question}\n1. {row["left"]}\n2. {row["right"]}\n'
    return [f"{stem}A. {a}\nB. {b}\n{answer}:\n" for a, b in ((same, different), (different, same))]


def evaluate_pawsx(llm, model_key, model_path, items_path, output_csv, *, batch_size=192):
    """Evaluate all selected items; caller owns llm and its lifecycle."""
    from tokenizers import Tokenizer
    from vllm import SamplingParams

    if model_key not in ("q9", "q27"):
        raise ValueError("This runner is for the two additional Qwen checkpoints.")
    model_path, items_path, output_csv = map(Path, (model_path, items_path, output_csv))
    selection_hash = hashlib.sha256(items_path.read_bytes()).hexdigest()
    output_meta = output_csv.with_suffix(".json")
    if output_meta.exists() and output_csv.exists():
        meta = json.loads(output_meta.read_text())
        if (meta.get("model_key") == model_key and meta.get("model_path") == str(model_path)
            and meta.get("items_sha256") == selection_hash
            and meta.get("result_sha256") == hashlib.sha256(output_csv.read_bytes()).hexdigest()):
            return output_csv
    items = [json.loads(line) for line in items_path.read_text().splitlines()]
    if len(items) != 1680 or len({tuple(row[k] for k in KEYS[:3]) for row in items}) != 1680:
        raise ValueError("Expected 1,680 unique PAWS-X translations from the frozen selection.")
    tok = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    letter_ids = [tok.encode(letter, add_special_tokens=False).ids for letter in "AB"]
    if any(len(ids) != 1 for ids in letter_ids) or letter_ids[0] == letter_ids[1]:
        raise ValueError("Answer letters A/B must each be a single distinct token.")
    a, b = [ids[0] for ids in letter_ids]
    prompts = [prompt for row in items for prompt in layouts(row)]
    prefixes = [encoded.ids for encoded in tok.encode_batch(prompts, add_special_tokens=False)]
    # The six original runs used raw strings and no BOS for Qwen.
    for i in range(0, len(prompts), 19):
        for letter, token_id in zip("AB", (a, b)):
            if tok.encode(prompts[i] + letter, add_special_tokens=False).ids != prefixes[i] + [token_id]:
                raise ValueError("Invalid token boundary at the answer position.")
    params = SamplingParams(temperature=0, max_tokens=1, logprob_token_ids=[a, b], detokenize=False)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    margins = [None] * len(prefixes)
    for j in range(0, len(order), batch_size):
        indices = order[j:j + batch_size]
        outputs = llm.generate([{"prompt_token_ids": prefixes[i]} for i in indices], params, use_tqdm=False)
        if len(outputs) != len(indices):
            raise RuntimeError("Incomplete PAWS-X batch.")
        for i, result in zip(indices, outputs):
            logprobs = result.outputs[0].logprobs[0]
            margins[i] = float(logprobs[a].logprob - logprobs[b].logprob)
            if not math.isfinite(margins[i]):
                raise ValueError(f"Nonfinite A/B log-odds at prompt {i}.")
        print(f"PAWS-X {model_key} {j + len(indices)}/{len(order)}", flush=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_csv.with_suffix(".csv.part")
    with tmp.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for idx, row in enumerate(items):
            first, second = margins[2*idx:2*idx + 2]
            writer.writerow([row[key] for key in KEYS] + [first, second, (first - second)/2])
    tmp.replace(output_csv)
    meta = dict(model_key=model_key, model_path=str(model_path), items_sha256=selection_hash,
                result_sha256=hashlib.sha256(output_csv.read_bytes()).hexdigest(),
                prompt_tokens_sha256=hashlib.sha256(json.dumps(prefixes).encode()).hexdigest(),
                n_items=len(items), n_presentations=len(prompts), letters=[a,b])
    tmp_meta = output_meta.with_suffix(".json.part")
    tmp_meta.write_text(json.dumps(meta, indent=2))
    tmp_meta.replace(output_meta)
    return output_csv
