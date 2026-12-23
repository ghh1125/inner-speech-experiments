"""Read-only checkpoint geometry audit; no generation, training, or fitted map."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import Qwen3Config, Qwen3ForCausalLM

MODS = ['en', 'zh', 'ja', 'ko', 'form']
PAIRS = [('en','zh'), ('en','ja'), ('en','ko'), ('en','form'), ('zh','form'), ('ja','form'), ('ko','form')]


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def checkpoints(root):
    output = []
    for stage in ['stage-a', 'stage-b', 'stage-b0', 'stage-c']:
        candidates = []
        for p in (root/'runs'/stage).glob('weights-*.pt'):
            d = json.loads(p.with_suffix('.json').read_text())
            step = d.get('branch_step', d.get('step', 0))
            if stage == 'stage-c' and step == 0:
                continue  # Identical B-final parent, already measured.
            tokens = d.get('total_trajectory_tokens', d.get('tokens'))
            assert tokens is not None
            candidates.append(dict(stage=stage, step=step, tokens=tokens, path=str(p), name=f'{stage}-{step:05d}'))
        output.extend(sorted(candidates, key=lambda x:x['step']))
    return output


def encode(rows, tokenizer, prefixes, contextual):
    encoded, spans = [], []
    for mod in MODS:
        for row in rows:
            prefix = prefixes[mod] if contextual else ''
            enc = tokenizer.encode(prefix + row['forms'][mod])
            span = [i for i,(start,end) in enumerate(enc.offsets) if end > len(prefix)]
            assert span and len(enc.ids) < 128
            encoded.append(enc.ids)
            spans.append(span)
    return encoded, spans


@torch.inference_mode()
def features(model, encoded, spans, n, batch_size, progress):
    # Pool only the target expression. Template tokens never enter the pool.
    output = torch.empty((2,13,5*n,1024),device='cuda',dtype=torch.float32)
    order = sorted(range(len(encoded)), key=lambda i:len(encoded[i]))
    for start in range(0,len(order),batch_size):
        indices = order[start:start+batch_size]
        width = max(len(encoded[i]) for i in indices)
        ids = torch.zeros((len(indices),width),device='cuda',dtype=torch.long)
        mask = torch.zeros_like(ids)
        target = torch.zeros((len(indices),width),device='cuda',dtype=torch.float32)
        last = []
        for b,i in enumerate(indices):
            ids[b,:len(encoded[i])] = torch.tensor(encoded[i],device='cuda')
            mask[b,:len(encoded[i])] = 1
            target[b,spans[i]] = 1
            last.append(spans[i][-1])
        h = model.model(ids,attention_mask=mask,output_hidden_states=True,use_cache=False).hidden_states
        idx = torch.tensor(indices,device='cuda')
        last = torch.tensor(last,device='cuda')
        arange = torch.arange(len(indices),device='cuda')
        for layer,v in enumerate(h):
            output[0,layer,idx] = (v*target[:,:,None]).sum(1)/target.sum(1)[:,None]
            output[1,layer,idx] = v[arange,last]
        progress.update(len(indices))
    assert torch.isfinite(output).all()
    return output.reshape(2,13,5,n,1024)


@torch.inference_mode()
def calculate(feat, negmask):
    n = feat.shape[-2]
    # pool, geometry, pair, layer, item, metric(margin,win,matched cosine)
    values = np.empty((2,2,len(PAIRS),13,n,3),dtype=np.float32)
    count = negmask.sum(-1)
    for pool in range(2):
        for geometry in range(2):
            z = feat[pool]
            if geometry:
                z = z-z.mean(dim=2,keepdim=True)
            z = torch.nn.functional.normalize(z,dim=-1)
            for p,(a,b) in enumerate(PAIRS):
                sim = z[:,MODS.index(a)] @ z[:,MODS.index(b)].transpose(-1,-2)
                diag = sim.diagonal(dim1=-2,dim2=-1)
                wrong = (sim*negmask).sum(-1)/count
                reverse = (sim.transpose(-1,-2)*negmask).sum(-1)/count
                margin = diag-(wrong+reverse)/2
                diff = diag[:,:,None]-sim
                diff_rev = diag[:,:,None]-sim.transpose(-1,-2)
                win = (((diff>0).float()+0.5*(diff==0).float())*negmask).sum(-1)/count
                win_rev = (((diff_rev>0).float()+0.5*(diff_rev==0).float())*negmask).sum(-1)/count
                v=torch.stack([margin,(win+win_rev)/2,diag],dim=-1)
                values[pool,geometry,p] = v.cpu().numpy()
    assert np.isfinite(values).all()
    return values


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--batch-size',type=int,default=96)
    ap.add_argument('--names',nargs='*')
    args=ap.parse_args()
    work=args.work
    result=work/'results'; result.mkdir(exist_ok=True)
    protocol=json.loads((work/'protocol.json').read_text())
    assert hashlib.sha256((work/'materials.jsonl').read_bytes()).hexdigest()==protocol['data_sha256']
    rows=[json.loads(x) for x in (work/'materials.jsonl').read_text().splitlines()]
    n=len(rows)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(0.18)
    free,total=torch.cuda.mem_get_info()
    assert free > 20*1024**3, 'Selected card has insufficient free memory; no job launched.'
    config=Qwen3Config(**json.loads((args.root/'runs/stage-a/configuration.json').read_text())['model_config'])
    config._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(config).to('cuda').eval()
    assert next(model.parameters()).dtype==torch.float32
    tokenizer=Tokenizer.from_file(str(args.root/'prepared/tokenizer.json'))
    encodings=[encode(rows,tokenizer,protocol['contexts'],s) for s in [False,True]]
    # Verify all target sequences are distinguishable, not mapped to UNK.
    token_audit=[]
    for i,row in enumerate(rows):
        record={'id':row['id']}
        for mi,mod in enumerate(MODS):
            ids=encodings[0][0][mi*n+i]
            assert 3 not in ids, 'UNK found; inspect tokenizer before proceeding.'
            record[mod]={'tokens':len(ids),'ids':ids}
        token_audit.append(record)
    write_json(work/'tokenization-audit.json',token_audit)
    negmask=torch.zeros((n,n),device='cuda',dtype=torch.float32)
    for i,row in enumerate(rows): negmask[i,row['negative_indices']]=1
    cps=checkpoints(args.root)
    if args.names:
        index={c['name']:c for c in cps}
        cps=[index[n] for n in args.names]
    write_json(work/'checkpoint-manifest.json',cps)
    manifest=dict(protocol_sha256=hashlib.sha256((work/'protocol.json').read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  started_at=time.time(), pid=os.getpid(), visible_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  torch=torch.__version__, dtype='float32', concepts=n, checkpoints=len(cps),
                  per_checkpoint_expressions=n*5*2,
                  meanings=[r['id'] for r in rows], pairs=['-'.join(x) for x in PAIRS],
                  array_axes=['style:bare/context','pool:mean/last','geometry:raw/centered','pair','view:embedding/mean_layers/final','concept','metric:margin/win/matched'])
    write_json(work/'run.json',manifest)
    start_time=time.time()
    for ci,cp in enumerate(cps):
        destination=result/(cp['name']+'.npz')
        summary=result/(cp['name']+'.json')
        if destination.exists() and summary.exists(): continue
        write_json(work/'status.json',dict(phase='loading',checkpoint=cp['name'],completed=ci,total=len(cps),updated_at=time.time()))
        state=torch.load(cp['path'],map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(state,strict=True); del state
        selected=[]; aggregates=[]
        with tqdm(total=n*5*2,desc=cp['name'],unit='expr',mininterval=15) as progress:
            for style,(encoded,spans) in enumerate(encodings):
                feat=features(model,encoded,spans,n,args.batch_size,progress)
                vals=calculate(feat,negmask);del feat
                # Retain per-concept paired measurements for valid bootstrap.
                selected.append(np.stack([vals[:,:,:,0],vals[:,:,:,1:].mean(3),vals[:,:,:,-1]],axis=3))
                for pool in range(2):
                    for geom in range(2):
                        for pi,pair in enumerate(PAIRS):
                            for layer in range(13):
                                for domain in ['emoji','unicode_symbol','formula']:
                                    ii=[i for i,r in enumerate(rows) if r['domain']==domain]
                                    v=vals[pool,geom,pi,layer,ii].mean(0)
                                    aggregates.append(dict(style=style,pool=pool,geometry=geom,pair='-'.join(pair),layer=layer,domain=domain,
                                                           n=len(ii),margin=float(v[0]),win=float(v[1]),matched=float(v[2])))
                del vals
        arr=np.stack(selected)
        np.savez_compressed(destination,values=arr)
        write_json(summary,dict(**cp,aggregates=aggregates,elapsed=time.time()-start_time,
                                data_sha256=protocol['data_sha256']))
        highlights={}
        for domain in ['emoji','unicode_symbol','formula']:
            ii=[i for i,r in enumerate(rows) if r['domain']==domain]
            # mean pool, bare, raw, all hidden layers
            v=arr[0,0,0,:,1,:,:][:,ii,:]
            highlights[domain]={'language_margin':float(v[:3,:,0].mean()),'form_margin':float(v[3:,:,0].mean()),
                                'form_win':float(v[3:,:,1].mean())}
        print(json.dumps(dict(checkpoint=cp['name'],highlights=highlights),ensure_ascii=False),flush=True)
        write_json(work/'status.json',dict(phase='running',checkpoint=cp['name'],completed=ci+1,total=len(cps),updated_at=time.time(),highlights=highlights))
    write_json(work/'status.json',dict(phase='complete',completed=len(cps),total=len(cps),updated_at=time.time(),elapsed_seconds=time.time()-start_time))


if __name__=='__main__':
    main()
