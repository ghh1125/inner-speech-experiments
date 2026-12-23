"""Extend saved paired draws to model EOS or the 2,048-token context limit."""
import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM

from generate_concept_continuations import MAX_NEW_TOKENS as PREFIX, checkpoint_order, common_uniforms
from score_first_token_script_probability import PROMPT


def write_jsonl(path, records):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=3) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


@torch.inference_mode()
def extend(model, prompt_ids, prefix_ids, u, max_context):
    seqs = [a+b for a,b in zip(prompt_ids, prefix_ids)]
    n = len(seqs)
    lengths = torch.tensor([len(s) for s in seqs], device="cuda")
    caps = max_context - (lengths - PREFIX)
    pads = int(lengths.max().item())
    tokens = torch.zeros((n, pads), dtype=torch.long)
    for i, s in enumerate(seqs):
        tokens[i, -len(s):] = torch.tensor(s)
    tokens = tokens.cuda()
    attention = (torch.arange(pads, device="cuda")[None,:] >= pads-lengths[:,None]).long()
    pos = (attention.cumsum(-1)-1).clamp_min(0)
    result = model.model(input_ids=tokens, attention_mask=attention, position_ids=pos, use_cache=True)
    cache = result.past_key_values
    logits = model.lm_head(result.last_hidden_state[:, -1, :]).float()
    # Validate the padded, cached prefill against a single unpadded input.
    check = model.model(input_ids=tokens[:1, -len(seqs[0]):], use_cache=False).last_hidden_state[:, -1, :]
    assert (model.lm_head(check).float().softmax(-1) - logits[:1].softmax(-1)).abs().max().item() < 3e-5
    del result, tokens, pos, check
    active = torch.arange(n, device="cuda")
    end_at = torch.full((n,), -1, dtype=torch.long, device="cuda")
    sampled = torch.zeros((n, max_context), dtype=torch.long, device="cuda")
    eos = model.config.eos_token_id
    smallest_cap = int(caps.min().item())
    for t in range(PREFIX, int(caps.max().item())):
        cdf = logits.softmax(-1).cumsum(-1, dtype=torch.float64)
        next_id = torch.searchsorted(cdf, (u[active,t,None] * cdf[:,-1:]).contiguous(), right=True)
        del cdf, logits
        sampled[active,t] = next_id[:,0]
        done = (next_id[:,0] == eos) | (t+1 >= caps[active])
        old_end = end_at[active]
        end_at[active] = torch.where((old_end < 0) & done, t+1, old_end)
        if (t+1) % 16 == 0 or t+1 >= smallest_cap:
            keep = (end_at[active] < 0).nonzero()[:,0]
            if len(keep) == 0:
                break
            if len(keep) < len(active):
                cache.reorder_cache(keep)
                next_id = next_id[keep]
                attention = attention[keep]
                active = active[keep]
        attention = torch.cat((attention, torch.ones_like(next_id)), dim=1)
        pos = (lengths[active] + t - PREFIX)[:,None]
        result = model.model(input_ids=next_id, attention_mask=attention, position_ids=pos,
                             past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        logits = model.lm_head(result.last_hidden_state[:, -1, :]).float()
        del result
    lengths_out = end_at.cpu().tolist()
    assert all(PREFIX < k <= max_context-len(p) for k,p in zip(lengths_out,prompt_ids))
    sampled = sampled.cpu().numpy()
    return [first+sampled[i,PREFIX:k].tolist() for i,(first,k) in enumerate(zip(prefix_ids,lengths_out))]


@torch.inference_mode()
def run(root, materials, prefixes, out, batch_size, slot, workers):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((prefixes/"generation-metadata.json").read_text())
    tok_file = root/"prepared/tokenizer.json"
    assert hashlib.sha256(materials.read_bytes()).hexdigest() == meta["materials_sha256"]
    assert hashlib.sha256(tok_file.read_bytes()).hexdigest() == meta["tokenizer_sha256"]
    tok = Tokenizer.from_file(str(tok_file))
    settings = json.loads((root/"runs/stage-a/configuration.json").read_text())["model_config"]
    config = Qwen3Config(**settings)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).to("cuda").eval()
    max_context = config.max_position_embeddings
    assert max_context == 2048
    records = [r for r in map(json.loads, materials.read_text().splitlines()) if r["domain"] != "formula"]
    ids = [r.ids for r in tok.encode_batch([PROMPT.format(meaning=r["forms"]["en"]) for r in records])]
    u = np.stack([common_uniforms(r["id"],max_context) for r in records])
    assert hashlib.sha256(u[:,:PREFIX].astype("<f8").tobytes()).hexdigest() == meta["uniforms_sha256"]
    uniforms = torch.tensor(u, device="cuda")
    meta.pop("max_new_tokens")
    meta["stop_rule"] = "First EOS or context capacity: prompt and generated continuation have at most 2048 tokens together. EOS is included in stored IDs and token counts. No content-based stopping."
    meta["max_total_context"] = max_context
    meta["prefix_uniforms_sha256"] = meta.pop("uniforms_sha256")
    meta["uniforms_sha256"] = hashlib.sha256(u.astype("<f8").tobytes()).hexdigest()
    meta["dtype"] = "FP32 model and full softmax, FP64 CDF, TF32 off. Restored common sampled 32-token prefix, left-padded batches, explicit position IDs, incremental KV cache with completed rows removed."
    mp = out/"generation-metadata.json"
    if mp.exists():
        assert json.loads(mp.read_text()) == meta
    else:
        tmp = out/f".metadata-{os.getpid()}.json"
        tmp.write_text(json.dumps(meta,indent=2))
        os.replace(tmp,mp)
    for ordinal,(branch,tokens,checkpoint) in enumerate(checkpoint_order(root)):
        if ordinal % workers != slot:
            continue
        name = f"{branch}-{tokens:09d}.jsonl.gz"
        target = out/name
        if target.exists():
            assert len(read_jsonl(target)) == len(records)
            continue
        start = time.monotonic()
        rows = read_jsonl(prefixes/name)
        assert [r["concept_id"] for r in rows] == [r["id"] for r in records]
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True),strict=True)
        pending = [i for i,r in enumerate(rows) if not r["stopped_eos"]]
        for k in range(0,len(pending),batch_size):
            ix = pending[k:k+batch_size]
            generated = extend(model,[ids[j] for j in ix],[rows[j]["generated_token_ids"] for j in ix],
                               uniforms[ix],max_context)
            for j,seq in zip(ix,generated):
                rows[j].update(generated_token_ids=seq,n_tokens=len(seq),stopped_eos=seq[-1]==2,
                               generated_text=tok.decode(seq,skip_special_tokens=True))
            print("batch",branch,tokens,k+len(ix),len(pending),round(time.monotonic()-start,1),flush=True)
        for i,r in enumerate(rows):
            r["n_prompt_tokens"] = len(ids[i])
            r["stop_reason"] = "eos" if r["stopped_eos"] else "context_limit"
            assert r["stopped_eos"] or r["n_tokens"]+r["n_prompt_tokens"] == max_context
        write_jsonl(target, rows)
        print("COMPLETE",branch,tokens,"EOS",sum(r["stopped_eos"] for r in rows),len(rows),
              f"{time.monotonic()-start:.1f}s",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","materials","prefixes","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=512)
    parser.add_argument("--slot",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    assert 0 <= args.slot < args.workers
    run(args.root,args.materials,args.prefixes,args.out,args.batch_size,args.slot,args.workers)
