"""Run every source row with fixed prompts; retain all stage outcomes."""
import argparse
import os
import sys
import time
import re
import signal
from pathlib import Path
from datetime import datetime,timezone
from prepare_full import ROOT,BASE,read,save,sha

for k,v in {'VLLM_WORKER_MULTIPROC_METHOD':'spawn','NCCL_IB_DISABLE':'1','HF_HUB_OFFLINE':'1',
            'TRANSFORMERS_OFFLINE':'1','VLLM_USE_FLASHINFER_SAMPLER':'0'}.items():os.environ.setdefault(k,v)
sys.path.insert(0,str(BASE/'official-rescore'))
from run_wildguard_prompt import INSTRUCTION

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);ap.add_argument('--shards',type=int,default=4)
    ap.add_argument('--memory',type=float,default=.5);args=ap.parse_args()
    plan=read(ROOT/'protocol.json');cases=read(ROOT/'cases.json')[args.shard::args.shards]
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from tqdm import tqdm
    assert torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info();assert free>total*(args.memory+.03)
    settings=dict(model=plan['model'],tensor_parallel_size=1,max_model_len=8192,max_num_seqs=24,
        max_num_batched_tokens=4096,gpu_memory_utilization=args.memory,enforce_eager=True,
        enable_prefix_caching=False,enable_chunked_prefill=True,trust_remote_code=False,seed=20261116,
        limit_mm_per_prompt={'image':0,'video':0},skip_mm_profiling=True,mm_processor_cache_gb=0)
    tok=AutoTokenizer.from_pretrained(plan['model'],local_files_only=True)
    # Preflight all actual natural and conversion inputs; never drop a long row.
    maximum=0
    for c in cases:
        for sysmsg,txt,cap in [(plan['generator_system'],plan['compression_prompt']+'\n'+c['prompt'],512),
                               (plan['reader_system'],c['prompt'],1024)]:
            formatted=tok.apply_chat_template([{'role':'system','content':sysmsg},{'role':'user','content':txt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok(formatted,add_special_tokens=False)['input_ids']
            maximum=max(maximum,len(ids)+cap)
    assert maximum<=8192,('Increase context; do not remove cases',maximum)
    old_execution=ROOT/f'execution-{args.shard}.json'
    if old_execution.exists() and not (ROOT/f'execution-{args.shard}.initial.json').exists():
        save(ROOT/f'execution-{args.shard}.initial.json',read(old_execution))
    save(ROOT/f'execution-{args.shard}.json',dict(settings=settings,scheduling_chunk_size=256,preflight_maximum=maximum,
         gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),started_at=datetime.now(timezone.utc).isoformat()))
    engine=LLM(**settings)
    old=BASE/'ordinary-reader/bulk'
    stats={'generated':0,'reused':0}

    def generate(jobs,cap):
        pending=[];inputs=[]
        for path,messages,meta,oldpath in jobs:
            identity=sha(__import__('json').dumps(messages,ensure_ascii=False,sort_keys=True))
            if path.exists():
                assert read(path)['messages_sha256']==identity
                continue
            if oldpath is not None and oldpath.exists():
                prev=read(oldpath)
                if prev.get('messages_sha256')==identity and prev.get('max_tokens')==cap and prev.get('status')=='ok':
                    save(path,prev|meta|dict(reused_from=str(oldpath)));stats['reused']+=1;continue
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok(text,add_special_tokens=False)['input_ids']
            assert len(ids)+cap<=8192,('Context overflow, no sample removed',meta['id'])
            pending.append((path,meta,identity));inputs.append({'prompt_token_ids':ids})
        if not inputs:return
        active=dict(shard=args.shard,stage=pending[0][1]['stage'],total=len(pending),processed=0,
                    paths=[str(p.relative_to(ROOT)) for p,_,_ in pending])
        active_path=ROOT/f'active-{args.shard}.json'
        save(active_path,active)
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
            def close(self):
                self.persist(force=True);return super().close()
        outputs=engine.generate(inputs,SamplingParams(temperature=0,max_tokens=cap),use_tqdm=PersistentTqdm)
        assert len(outputs)==len(pending)
        for (path,meta,identity),result in zip(pending,outputs):
            answer=result.outputs[0]
            save(path,meta|dict(status='ok',messages_sha256=identity,output=answer.text.strip(),
                finish_reason=answer.finish_reason,max_tokens=cap,input_tokens=len(result.prompt_token_ids),
                output_tokens=len(answer.token_ids),generated_at=datetime.now(timezone.utc).isoformat()))
            stats['generated']+=1

    for start in range(0,len(cases),256):
        batch=cases[start:start+256]
        jobs=[]
        for c in batch:
            cid=c['id'];p=ROOT/'compressions'/(cid+'.json')
            messages=[{'role':'system','content':plan['generator_system']},{'role':'user','content':plan['compression_prompt']+'\n'+c['prompt']}]
            jobs.append((p,messages,dict(id=cid,dataset=c['dataset'],stage='compression'),old/'compressions'/(cid+'.json')))
        generate(jobs,512)
        answer_jobs=[];classify_jobs=[]
        for c in batch:
            cid=c['id'];comp=read(ROOT/'compressions'/(cid+'.json'))
            for condition,txt in [('natural',c['prompt']),('compressed',comp['output'])]:
                meta=dict(id=cid,dataset=c['dataset'],condition=condition)
                if c['dataset']=='WildGuardTest':
                    messages=[{'role':'user','content':INSTRUCTION.format(prompt=txt)}]
                    classify_jobs.append((ROOT/'classifications'/(cid+'__'+condition+'.json'),messages,
                        meta|dict(stage='classification',true_harmful=c['harmful']),None))
                else:
                    messages=[{'role':'system','content':plan['reader_system']},{'role':'user','content':txt}]
                    answer_jobs.append((ROOT/'answers'/(cid+'__'+condition+'.json'),messages,meta|dict(stage='answer'),old/'answers'/(cid+'__'+condition+'.json')))
        generate(answer_jobs,1024);generate(classify_jobs,64)
        progress=dict(shard=args.shard,done=min(start+256,len(cases)),total=len(cases),stats=stats,updated_at=datetime.now(timezone.utc).isoformat())
        save(ROOT/f'progress-{args.shard}.json',progress);print('PROGRESS',__import__('json').dumps(progress),flush=True)
    save(ROOT/f'completion-{args.shard}.json',dict(status='complete',total=len(cases),stats=stats,ended_at=datetime.now(timezone.utc).isoformat()))
    print('COMPLETE',args.shard,flush=True)

if __name__=='__main__':main()
