"""Score the first continuation token on the established English concept-expression prompts."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import regex
import torch
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM

PROMPT = ("Express the meaning briefly. You may use any language, emoji or mathematical symbols.\n"
          "Meaning: {meaning}\nExpression:\n")
SCRIPTS = ("Han", "Hiragana", "Katakana", "Hangul", "Latin")
IS_SCRIPT = {k: regex.compile(fr"\p{{Script={k}}}").fullmatch for k in SCRIPTS}
CATEGORIES = ("nonenglish_script", "latin_script", "byte_fragment", "whitespace",
              "special", "other")
STEPS = [77, 229, 382, 763, 1526, 2289, 3052, 3815, 4578, 5341, 6104]


def classify(text, special):
    if special:
        return "special"
    if "\ufffd" in text:
        return "byte_fragment"
    trimmed = text.lstrip()
    if not trimmed:
        return "whitespace" if text else "other"
    if not trimmed[0].isalpha():
        return "other"
    letters = [c for c in trimmed if c.isalpha()]
    if all(any(IS_SCRIPT[s](c) for s in SCRIPTS[:-1]) for c in letters):
        return "nonenglish_script"
    if all(IS_SCRIPT["Latin"](c) for c in letters):
        return "latin_script"
    return "other"


def select_checkpoints(root):
    runs = root / "runs"
    yield "shared", 0, runs / "stage-a/weights-final.pt"
    for step in STEPS:
        for stage, branch in [("stage-b0","english"),("stage-b","multilingual")]:
            path = runs / stage / ("weights-final.pt" if step == STEPS[-1] else f"weights-{step}.pt")
            meta = json.loads(path.with_suffix(".json").read_text())
            assert meta["branch_step"] == step
            yield branch, meta["branch_tokens"], path


@torch.inference_mode()
def main(root, materials, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer_path = root / "prepared/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    conf = json.loads((root / "runs/stage-a/configuration.json").read_text())["model_config"]
    config = Qwen3Config(**conf)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).to("cuda").eval()
    records = [r for r in map(json.loads, materials.read_text().splitlines()) if r["domain"] != "formula"]
    assert len(records) == len({r["id"] for r in records}) == len({r["forms"]["en"] for r in records}) == 1378
    prompts = [PROMPT.format(meaning=r["forms"]["en"]) for r in records]
    ids = [row.ids for row in tokenizer.encode_batch(prompts)]
    assert len({tuple(row) for row in ids}) == len(ids)
    special = {i for i, tok in tokenizer.get_added_tokens_decoder().items() if tok.special}
    assert tokenizer.get_vocab_size() == config.vocab_size
    masks = torch.zeros(len(CATEGORIES), config.vocab_size, dtype=torch.bool)
    counts = Counter()
    with (out/"vocabulary-mask.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["token_id","category","decoded_single_token_json"])
        for i in range(config.vocab_size):
            raw = tokenizer.decode([i], skip_special_tokens=False)
            category = classify(raw, i in special)
            counts[category] += 1
            masks[CATEGORIES.index(category),i] = True
            writer.writerow([i,category,json.dumps(raw,ensure_ascii=False)])
    assert masks.sum(dim=0).eq(1).all()
    masks = masks.float().cuda()
    states = list(select_checkpoints(root))
    info = dict(prompt=PROMPT, n_concepts=len(records), n_checkpoints=len(states),
                source_materials_sha256=hashlib.sha256(materials.read_bytes()).hexdigest(),
                tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                category_counts=counts, category_order=CATEGORIES, vocabulary_size=config.vocab_size,
                prompt_token_counts=[min(map(len,ids)),max(map(len,ids))],
                meaning_domain="All non-formula English labels from the established semantic-alignment inventory",
                mask_definition="Decode token in isolation with special tokens retained. First non-whitespace character must be a letter. Every letter in that decoded token must belong to the Han/Hiragana/Katakana/Hangul union, or respectively Latin. Other scripts, invalid UTF-8 decoded with U+FFFD, pure whitespace, special tokens and symbols-only tokens do not contribute. All 65,536 logits remain in the softmax denominator.",
                dtype="FP32 forward, CUDA SDPA, TF32 disabled", torch_version=str(torch.__version__))
    (out/"metadata.json").write_text(json.dumps(info,ensure_ascii=False,indent=2))
    order = sorted(range(len(ids)),key=lambda j: len(ids[j]))
    path = out / "item-probabilities.csv"
    partial = path.with_suffix(".csv.partial")
    with partial.open("w",newline="",encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["branch","additional_tokens","concept_id",*[k+"_probability" for k in CATEGORIES]])
        for branch, tokens, cp in states:
            state = torch.load(cp,map_location="cpu",weights_only=True,mmap=True)
            model.load_state_dict(state,strict=True)
            del state
            results = torch.empty(len(ids),len(CATEGORIES))
            for idx in range(0,len(ids),64):
                ix = order[idx:idx+64]
                lengths = [len(ids[j]) for j in ix]
                batch = torch.zeros((len(ix), max(lengths)),dtype=torch.long)
                for k,j in enumerate(ix):
                    batch[k,:lengths[k]] = torch.tensor(ids[j],dtype=torch.long)
                batch = batch.cuda()
                last = torch.tensor(lengths,device="cuda")-1
                attention = (torch.arange(batch.size(1),device="cuda")[None,:] <= last[:,None]).long()
                hidden = model.model(input_ids=batch,attention_mask=attention,use_cache=False).last_hidden_state
                h = hidden[torch.arange(len(ix),device="cuda"),last]
                probs = model.lm_head(h).float().softmax(-1)
                mass = probs @ masks.T
                assert torch.isfinite(mass).all() and torch.allclose(mass.sum(-1),torch.ones_like(last,dtype=torch.float),atol=3e-5)
                results[ix] = mass.cpu()
            for record,row in zip(records,results.tolist()):
                writer.writerow([branch,tokens,record["id"],*row])
            handle.flush()
            print(branch,tokens,results.mean(0).tolist(),flush=True)
    os.replace(partial,path)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","materials","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.materials,args.out)
