"""Paired, uncapped autoregressive sampling with block-wise re-encoding of a rolling context."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import Cache, DynamicLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from generate_concept_continuations import checkpoint_order
from generate_full_concept_responses import read_jsonl, write_jsonl
from score_first_token_script_probability import PROMPT

CONTEXT = 2048
RETAIN = 1536
SEED = 20261204
GRAPH_BENCHMARK = {}


def uniforms_for_block(concept_ids, start, length):
    """Retrieve the original common PCG64 stream at any continuation offset."""
    values = []
    for cid in concept_ids:
        material = f'fig05-sequence-v1/{SEED}/{cid}'.encode()
        seed = int.from_bytes(hashlib.sha256(material).digest()[:16], 'little')
        bitgen = np.random.PCG64(seed)
        bitgen.advance(start)
        values.append(np.random.Generator(bitgen).random(length))
    return np.stack(values)


class ReservedLayer(DynamicLayer):
    """Standard dynamic-cache interface backed by an in-place block reservation."""
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.length = 0

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            b, h, _, d = key_states.shape
            self.kbuf = key_states.new_empty(b, h, self.capacity, d)
            self.vbuf = value_states.new_empty(b, h, self.capacity, d)
        end = self.length + key_states.size(-2)
        assert end <= self.capacity
        self.kbuf[:, :, self.length:end, :].copy_(key_states)
        self.vbuf[:, :, self.length:end, :].copy_(value_states)
        self.length = end
        self.keys = self.kbuf[:, :, :end, :]
        self.values = self.vbuf[:, :, :end, :]
        return self.keys, self.values

    def reorder_cache(self, indices):
        self.kbuf = self.kbuf.index_select(0, indices)
        self.vbuf = self.vbuf.index_select(0, indices)
        self.keys = self.kbuf[:, :, :self.length, :]
        self.values = self.vbuf[:, :, :self.length, :]


def install_grouped_decode():
    """Compute single-query attention with query groups sharing the same KV heads."""
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        if query.size(2) != 1:
            return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
        b,h,_,d = query.shape
        k = key.size(1)
        grouped = query.reshape(b,k,h//k,d)
        result = F.scaled_dot_product_attention(grouped, key, value, attn_mask=attention_mask,
                                                dropout_p=0.0, is_causal=False, scale=scaling)
        return result.reshape(b,1,h,d), None
    ALL_ATTENTION_FUNCTIONS.register('sdpa', attention)


@torch.inference_mode()
def sample_chunk(model, histories, uniforms, *, validate=False, graph_allowed=True):
    n, steps = uniforms.shape
    lengths = torch.tensor([len(h) for h in histories],device='cuda')
    width = max(map(len,histories))
    capacity = width + steps - 1
    assert capacity <= CONTEXT
    cache = Cache(layers=[ReservedLayer(capacity) for _ in model.model.layers])
    tokens = torch.zeros((n,width),dtype=torch.long)
    for i,h in enumerate(histories):
        tokens[i,-len(h):] = torch.tensor(h)
    tokens = tokens.cuda()
    m = (torch.arange(width,device='cuda')[None,:] >= width-lengths[:,None]).long()
    positions = (m.cumsum(-1)-1).clamp_min(0)
    for s in range(0,width,64):
        e = min(s+64,width)
        out = model.model(input_ids=tokens[:,s:e],attention_mask=m[:,:e],position_ids=positions[:,s:e],
                          past_key_values=cache,use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:,-1,:]).float()
    if validate:
        h = torch.tensor(histories[0],device='cuda')[None,:]
        check = model.model(input_ids=h,use_cache=False).last_hidden_state[:,-1,:]
        err = (logits[:1].softmax(-1) - model.lm_head(check).float().softmax(-1)).abs().max().item()
        assert err < 3e-5, err
    del tokens, positions, out
    graph_limit = int(os.environ.get("FIG5_EOS_GRAPH_MAX", "0"))
    bucket = 1 << (n-1).bit_length()
    if graph_allowed and n <= graph_limit and steps >= 2:
        from fig5_eos_cuda_graph import sample_small
        u = torch.as_tensor(uniforms,device="cuda")
        if bucket not in GRAPH_BENCHMARK:
            # A noncompiled native run must agree token-for-token on a fresh window
            # before a captured decoder is allowed to handle its bucket size.
            testing = min(64,steps)
            begin = time.monotonic()
            native = sample_chunk(model,histories,uniforms[:,:testing],validate=True,graph_allowed=False)
            native_seconds = time.monotonic()-begin
            try:
                sample_small(model,cache,m,lengths,logits,u[:,:testing],histories,True)
                begin = time.monotonic()
                optimized = sample_small(model,cache,m,lengths,logits,u[:,:testing],histories,True)
                graph_seconds = time.monotonic()-begin
                GRAPH_BENCHMARK[bucket] = native==optimized and graph_seconds < native_seconds
                print('graph benchmark',bucket,'identical',native==optimized,'native',round(native_seconds,3),
                      'graph',round(graph_seconds,3),'enabled',GRAPH_BENCHMARK[bucket],flush=True)
            except (RuntimeError, AssertionError) as problem:
                GRAPH_BENCHMARK[bucket] = False
                print('using native decoder after graph compatibility check',bucket,str(problem)[:200],flush=True)
        if GRAPH_BENCHMARK[bucket]:
            return sample_small(model,cache,m,lengths,logits,u,histories,validate)
    active = torch.arange(n,device='cuda')
    lengths_generated = torch.full((n,),steps,device='cuda',dtype=torch.long)
    finished = torch.zeros(n,device='cuda',dtype=torch.bool)
    generated = torch.empty((n,steps),device='cuda',dtype=torch.long)
    u = torch.as_tensor(uniforms,device='cuda')
    for j in range(steps):
        cdf = logits.softmax(-1).cumsum(-1,dtype=torch.float64)
        nxt = torch.searchsorted(cdf,(u[active,j,None]*cdf[:,-1:]).contiguous(),right=True)
        del logits,cdf
        generated[active,j] = nxt[:,0]
        first_eos = ~finished[active] & (nxt[:,0] == model.config.eos_token_id)
        lengths_generated[active] = torch.where(first_eos,j+1,lengths_generated[active])
        finished[active] |= first_eos
        if j+1 == steps:
            break
        if (j+1)%32 == 0:
            keep = (~finished[active]).nonzero()[:,0]
            if len(keep)==0:
                break
            if len(keep) < .95*len(active):
                active = active[keep]
                nxt = nxt[keep]
                cache.reorder_cache(keep)
                m = m[keep]
        m = torch.cat((m,torch.ones_like(nxt)),dim=1)
        out = model.model(input_ids=nxt,attention_mask=m,position_ids=(lengths[active]+j)[:,None],
                          past_key_values=cache,use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:,-1,:]).float()
        if validate and j==0:
            h = torch.tensor(histories[0]+[int(nxt[0,0])],device='cuda')[None,:]
            check = model.model(input_ids=h,use_cache=False).last_hidden_state[:,-1,:]
            err = (logits[:1].softmax(-1)-model.lm_head(check).float().softmax(-1)).abs().max().item()
            assert err<3e-5,err
        del out
    raw = generated.cpu().numpy()
    return [raw[i,:k].tolist() for i,k in enumerate(lengths_generated.cpu().tolist())]


def checkpoint_filename(branch,tokens):
    return f'{branch}-{tokens:09d}.jsonl.gz'


@torch.inference_mode()
def run(root, materials, prefixes, out, batch_size, slot, workers, review_rows=None):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True,exist_ok=True)
    progress = out/'progress'
    progress.mkdir(exist_ok=True)
    lock_dir = out/'.worker-locks'
    lock_dir.mkdir(exist_ok=True)
    cfg = json.loads((root/'runs/stage-a/configuration.json').read_text())['model_config']
    config = Qwen3Config(**cfg)
    config._attn_implementation = 'sdpa'
    model = Qwen3ForCausalLM(config).cuda().eval()
    install_grouped_decode()
    tokenizer_path=root/'prepared/tokenizer.json'
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    records=[r for r in map(json.loads,materials.read_text().splitlines()) if r['domain']!='formula']
    cids=[r['id'] for r in records]
    prompt_ids=[r.ids for r in tokenizer.encode_batch([PROMPT.format(meaning=r['forms']['en']) for r in records])]
    longest=max(map(len,prompt_ids))
    # All prompts share a single schedule, including across checkpoints. The longest
    # prompt fills 2,048 positions before the first rolling-window reset.
    first_roll=CONTEXT-longest+1
    meta=json.loads((prefixes/'generation-metadata.json').read_text())
    assert config.max_position_embeddings==CONTEXT and config.eos_token_id==2
    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()==meta['tokenizer_sha256']
    assert hashlib.sha256(materials.read_bytes()).hexdigest()==meta['materials_sha256']
    assert hashlib.sha256(uniforms_for_block(cids,0,32).astype('<f8').tobytes()).hexdigest()==meta['uniforms_sha256']
    meta.pop('max_new_tokens')
    meta['stop_rule']='Only the first model-sampled EOS stops a response; no continuation-length cap, no resampling.'
    meta['rolling_context']=f'Paired schedule for all prompts: first reset at {first_roll} generated tokens (longest prompt {longest}), then every 512 generated tokens; reset to last 1536 tokens, re-encode from position 0. A forward call always has at most 2048 input positions.'
    meta['dtype']='FP32 model, FP32 full-vocabulary softmax, FP64 inverse CDF, TF32 disabled. Single-step grouped attention shares KV heads, checked against native unpadded full-sequence forward.'
    meta['prefix_uniforms_sha256']=meta.pop('uniforms_sha256')
    mp=out/'generation-metadata.json'
    if mp.exists(): assert json.loads(mp.read_text())==meta
    else:
        tmp=mp.with_name(f'.metadata-{os.getpid()}'); tmp.write_text(json.dumps(meta,indent=2)); os.replace(tmp,mp)
    def pending_row(row):
        return not row['stopped_eos'] and row.get('stop_reason') not in ('repetition', 'both_forms_observed')

    def finalize_rows(rows):
        for i, row in enumerate(rows):
            row['n_prompt_tokens'] = len(prompt_ids[i])
            if row['stopped_eos']:
                row['stop_reason'] = 'eos'
            else:
                assert row['stop_reason'] in ('repetition', 'both_forms_observed')
        write_jsonl(out/name, rows)

    states=[s for i,s in enumerate(checkpoint_order(root)) if i%workers==slot]
    stages = {}
    for branch, tokens, checkpoint in states:
        name = checkpoint_filename(branch, tokens)
        if (out/name).exists(): continue
        snap = progress/name
        if not snap.exists():
            stages[branch,tokens,checkpoint] = 32
        else:
            rows = read_jsonl(snap)
            stages[branch,tokens,checkpoint] = min((r['n_tokens'] for r in rows if pending_row(r)), default=-1)
    while stages:
        # Rotate checkpoints through the same milestones without holding other checkpoints' texts in RAM.
        guard = None
        for branch,tokens,checkpoint in sorted(stages, key=stages.get):
            name = checkpoint_filename(branch,tokens)
            if (out/name).exists():
                del stages[branch,tokens,checkpoint]
                continue
            stream = (lock_dir/(name+'.lock')).open('a')
            try:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                continue
            guard = stream
            break
        if guard is None:
            if stages: time.sleep(2)
            continue
        snap = progress/name
        rows = read_jsonl(snap if snap.exists() else prefixes/name)
        assert [r['concept_id'] for r in rows] == cids
        if review_rows is not None and review_rows(rows):
            write_jsonl(snap, rows)
        start = min((r['n_tokens'] for r in rows if pending_row(r)), default=-1)
        # Other workers may already have advanced this shard since the last scan.
        if start != stages[branch,tokens,checkpoint]:
            stages[branch,tokens,checkpoint] = start
            guard.close()
            continue
        if start < 0:
            finalize_rows(rows)
            del stages[branch,tokens,checkpoint]
            guard.close()
            continue
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True),strict=True)
        name=checkpoint_filename(branch,tokens)
        timer=time.monotonic()
        if start < first_roll:
            next_roll=first_roll
            context_start=None
        else:
            previous_roll=first_roll+((start-first_roll)//512)*512
            next_roll=previous_roll+512
            context_start=previous_roll-RETAIN
        target=(next_roll if start >= first_roll else min(((start//512)+1)*512,next_roll))
        # At exact global multiples the next window must move forward.
        assert target>start
        pending=[i for i,r in enumerate(rows) if pending_row(r) and r['n_tokens']==start]
        for k in range(0,len(pending),batch_size):
            ix=pending[k:k+batch_size]
            hist=[(prompt_ids[i]+rows[i]['generated_token_ids']) if context_start is None else
                  rows[i]['generated_token_ids'][context_start:] for i in ix]
            u=uniforms_for_block([cids[i] for i in ix],start,target-start)
            added=sample_chunk(model,hist,u,validate=k==0)
            for i,new in zip(ix,added):
                r=rows[i]; seq=r['generated_token_ids']+new
                r.update(generated_token_ids=seq,n_tokens=len(seq),stopped_eos=seq[-1]==2,
                         generated_text=tokenizer.decode(seq,skip_special_tokens=True),
                         n_prompt_tokens=len(prompt_ids[i]),stop_reason='eos' if seq[-1]==2 else 'in_progress')
            write_jsonl(progress/name,rows)
            print('batch',branch,tokens,start,target,k+len(ix),len(pending),sum(r['stopped_eos'] for r in rows),
                  round(time.monotonic()-timer,1),flush=True)
        if not any(pending_row(r) for r in rows):
            finalize_rows(rows)
            print('COMPLETE',branch,tokens,len(rows),flush=True)
            del stages[branch,tokens,checkpoint]
        else:
            stages[branch,tokens,checkpoint] = min(r['n_tokens'] for r in rows if pending_row(r))
        guard.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','materials','prefixes','out'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--slot',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args(); assert 0<=a.slot<a.workers
    run(a.root,a.materials,a.prefixes,a.out,a.batch_size,a.slot,a.workers)
