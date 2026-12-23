"""Extract fixed examples for an exploratory, shared-coordinate projection.

Concept selection is semantic and fixed before inspecting these vectors.
The full-sample analyses remain the main evidence; this is an illustration.
"""
import argparse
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
from run_alignment import MODS, checkpoints, encode, features, write_json

IDS=['U+1F9CA','U+1F525','U+2600','U+1F315',
     'U+1F408','U+1F415','U+1F34E','U+1F34C']
NAMES=['stage-a-12208','stage-b0-06104','stage-b-06104','stage-c-00611']

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--work',type=Path,required=True)
    args=ap.parse_args()
    work=args.work
    allrows=[json.loads(s) for s in (work/'materials.jsonl').read_text().splitlines()]
    rows=[r for r in allrows if r['domain']!='formula']
    ix=[next(i for i,r in enumerate(rows) if r['id']==name) for name in IDS]
    config=Qwen3Config(**json.loads((args.root/'runs/stage-a/configuration.json').read_text())['model_config'])
    config._attn_implementation='sdpa'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.18)
    assert torch.cuda.mem_get_info()[0] > 20*1024**3
    model=Qwen3ForCausalLM(config).to('cuda').eval()
    tokenizer=Tokenizer.from_file(str(args.root/'prepared/tokenizer.json'))
    encoded,spans=encode(rows,tokenizer,{},False)
    manifest={c['name']:c for c in checkpoints(args.root)}
    arrays=[];means=[];allmeans=[]
    for name in NAMES:
        state=torch.load(manifest[name]['path'],map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(state,strict=True);del state
        with torch.inference_mode(),tqdm(total=len(encoded),desc=name,unit='expr',mininterval=15) as progress:
            feat=features(model,encoded,spans,len(rows),96,progress)[0]
            arrays.append(feat[:,:,ix,:].cpu().numpy())
            means.append(feat.mean(2).cpu().numpy())
            # One normalized representation per layer; useful for an average-layer map.
            normalized=torch.nn.functional.normalize(feat[1:],dim=-1)
            allmeans.append(normalized.mean(0).cpu().numpy())
            del feat,normalized
    np.savez_compressed(work/'visual-vectors.npz',selected=np.stack(arrays),
                        language_means=np.stack(means),normalized_layer_means=np.stack(allmeans))
    write_json(work/'visual-manifest.json',dict(checkpoints=NAMES,concepts=[rows[i] for i in ix],
               modalities=MODS,full_concepts=[r['id'] for r in rows],
               choice='Eight fixed everyday concepts: ice/fire, sun/moon, cat/dog, apple/banana.',
               axes=['checkpoint','layer','modality','concept','hidden_dimension'],
               method='Bare expression; mean target-token hidden state; original weights unchanged.',
               selected_layer='All 12 transformer layers, with final layer also retained for audit.',
               data_sha256=hashlib.sha256((work/'materials.jsonl').read_bytes()).hexdigest(),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),finished_at=time.time()))

if __name__=='__main__':main()
