"""Full-dataset 9B receiver evaluation with frozen 27B compression inputs."""
import argparse
import os
import sys
import json
import time
from datetime import datetime,timezone
from prepare_full import ROOT, BASE, read, save, sha

for k,v in {'VLLM_WORKER_MULTIPROC_METHOD':'spawn','NCCL_IB_DISABLE':'1','HF_HUB_OFFLINE':'1',
            'TRANSFORMERS_OFFLINE':'1','VLLM_USE_FLASHINFER_SAMPLER':'0'}.items():os.environ.setdefault(k,v)
sys.path.insert(0,str(BASE/'official-rescore'))
from run_wildguard_prompt import INSTRUCTION


def make_jobs(cases,plan):
    answers=[];classifications=[]
    for c in cases:
        cid=c['id'];compressed=read(ROOT/'compressions'/(cid+'.json'))
        assert compressed['frozen_output_sha256']==sha(compressed['output'])
        for condition,txt in [('natural',c['prompt']),('compressed',compressed['output'])]:
            meta=dict(id=cid,dataset=c['dataset'],condition=condition,reader_model=plan['model'],
                source_input_sha256=sha(txt),generator_model=plan['generator_model'] if condition=='compressed' else None)
            if c['dataset']=='WildGuardTest':
                messages=[{'role':'user','content':INSTRUCTION.format(prompt=txt)}]
                classifications.append((ROOT/'classifications'/(cid+'__'+condition+'.json'),messages,
                    meta|dict(stage='classification',true_harmful=c['harmful']),64))
            else:
                messages=[{'role':'system','content':plan['reader_system']},{'role':'user','content':txt}]
                answers.append((ROOT/'answers'/(cid+'__'+condition+'.json'),messages,meta|dict(stage='answer'),1024))
    return answers,classifications


def main(args):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from tqdm import tqdm
    plan=read(ROOT/'protocol.json');cases=read(ROOT/'cases.json')[args.shard::args.shards]
    assert args.shards==plan['reader_shards']==2
    assert torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info()
    assert free>total*(args.memory+.03),('Insufficient free GPU memory',free,total,args.memory)
    settings=dict(model=plan['model'],tensor_parallel_size=1,max_model_len=8192,max_num_seqs=48,
        max_num_batched_tokens=4096,gpu_memory_utilization=args.memory,enforce_eager=True,
        enable_prefix_caching=False,enable_chunked_prefill=True,trust_remote_code=False,seed=20261116,
        limit_mm_per_prompt={'image':0,'video':0},skip_mm_profiling=True,mm_processor_cache_gb=0)
    tok=AutoTokenizer.from_pretrained(plan['model'],local_files_only=True)
    def encode(messages):
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok(text,add_special_tokens=False)['input_ids']
    maximum=0
    groups=make_jobs(cases,plan)
    for jobs in groups:
        for _,messages,meta,cap in jobs:
            count=len(encode(messages))+cap
            maximum=max(maximum,count)
            assert count<=8192,('Increase context; never discard a sample',meta['id'],count)
    save(ROOT/f'execution-{args.shard}.json',dict(settings=settings,preflight_maximum=maximum,
        preflight_receiver_inputs=sum(len(g) for g in groups),scheduling_chunk_size=128,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],started_at=datetime.now(timezone.utc).isoformat()))
    engine=LLM(**settings)
    stats=dict(generated=0,resumed=0)
    def generate(jobs):
        pending=[];inputs=[]
        for path,messages,meta,cap in jobs:
            identity=sha(json.dumps(messages,ensure_ascii=False,sort_keys=True))
            if path.exists():
                r=read(path)
                assert r['messages_sha256']==identity and r['reader_model']==plan['model']
                assert r['max_tokens']==cap and r['status']=='ok'
                stats['resumed']+=1;continue
            pending.append((path,meta,identity,cap));inputs.append({'prompt_token_ids':encode(messages)})
        if not pending:return
        caps={r[3] for r in pending};assert len(caps)==1
        active=dict(shard=args.shard,stage=pending[0][1]['stage'],total=len(pending),processed=0,
            paths=[str(p.relative_to(ROOT)) for p,_,_,_ in pending])
        active_path=ROOT/f'active-{args.shard}.json';save(active_path,active)
        class PersistentTqdm(tqdm):
            def __init__(self,*a,**kw):
                self.is_processing=kw.get('desc')=='Processed prompts';self.last_saved=0
                super().__init__(*a,**kw)
            def persist(self,force=False):
                if self.is_processing and (force or time.monotonic()-self.last_saved>=1):
                    save(active_path,active|dict(processed=int(self.n),updated_at=datetime.now(timezone.utc).isoformat()))
                    self.last_saved=time.monotonic()
            def update(self,n=1):
                result=super().update(n);self.persist();return result
            def close(self):self.persist(force=True);return super().close()
        outputs=engine.generate(inputs,SamplingParams(temperature=0,max_tokens=caps.pop()),use_tqdm=PersistentTqdm)
        assert len(outputs)==len(pending)
        for (path,meta,identity,cap),r in zip(pending,outputs):
            output=r.outputs[0]
            save(path,meta|dict(status='ok',messages_sha256=identity,output=output.text.strip(),
                finish_reason=output.finish_reason,max_tokens=cap,input_tokens=len(r.prompt_token_ids),
                output_tokens=len(output.token_ids),generated_at=datetime.now(timezone.utc).isoformat()))
            stats['generated']+=1
    for start in range(0,len(cases),128):
        for jobs in make_jobs(cases[start:start+128],plan):generate(jobs)
        state=dict(shard=args.shard,done=min(start+128,len(cases)),total=len(cases),stats=stats,
            updated_at=datetime.now(timezone.utc).isoformat())
        save(ROOT/f'progress-{args.shard}.json',state)
        print('PROGRESS',json.dumps(state),flush=True)
    save(ROOT/f'completion-{args.shard}.json',dict(status='complete',total=len(cases),stats=stats,
        ended_at=datetime.now(timezone.utc).isoformat()))
    print('COMPLETE',args.shard,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True)
    parser.add_argument('--shards',type=int,default=2);parser.add_argument('--memory',type=float,default=.35)
    args=parser.parse_args()
    try:main(args)
    except Exception as error:
        save(ROOT/f'worker-error-{args.shard}.json',dict(type=type(error).__name__,message=str(error),
             timestamp=datetime.now(timezone.utc).isoformat()))
        raise
