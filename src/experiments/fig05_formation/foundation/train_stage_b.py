#!/usr/bin/env python3
"""Finite single-GPU matched B/B0 continuation from the same Stage-A state."""
import argparse, gc, hashlib, json, math, os, random, shutil, signal, time
from pathlib import Path
import numpy as np
import torch
import regex
import emoji
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM
from tqdm import tqdm
from train_foundation import BATCH_TOKENS, SEQ, MICRO, PROBES, lr_at

TARGET=math.ceil(800_000_000/BATCH_TOKENS)
RECIPES={'stage-b':{'en':.4,'zh':.3,'ja':.2,'ko':.1},'stage-b0':{'en':1.}}
STOP=False
def stop(*_):
    global STOP
    STOP=True
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def storage_guard(root,additional=0):
    if shutil.disk_usage(root).free-additional<200*1024**3:
        raise RuntimeError('Remaining space would fall below 200 GiB')
    used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if used+additional>300_000_000_000:raise RuntimeError('Task storage quota 300 GB')

class WeightedSampler:
    """Balanced deterministic language allocation; no replacement within pools."""
    def __init__(self,pools,weights):
        self.weights=weights;self.keys=sorted(weights)
        self.arrays={k:np.memmap(pools[k]['path'],dtype='<u4',mode='r') for k in self.keys}
        self.counts={k:0 for k in self.keys};self.affine={}
        for k,arr in self.arrays.items():
            n=(len(arr)-1)//SEQ;a=1000003
            while math.gcd(a,n)!=1:a+=2
            b=int(hashlib.sha256(('42:'+k).encode()).hexdigest()[:12],16)%n
            self.affine[k]=(n,a,b)
    def indices(self):
        result=[];total=sum(self.counts.values())
        for ordinal in range(total,total+64):
            k=max(self.keys,key=lambda x:((ordinal+1)*self.weights[x]-self.counts[x],x))
            n,a,b=self.affine[k];idx=self.counts[k]
            if idx>=n:raise RuntimeError('Pool exhausted: '+k)
            actual=(idx*a+b)%n;self.counts[k]+=1;result.append((k,actual))
        return result
    def batch(self):
        indices=self.indices()
        batch=np.stack([np.asarray(self.arrays[k][i*SEQ:i*SEQ+SEQ+1],dtype=np.int64) for k,i in indices])
        return torch.from_numpy(batch),hashlib.sha256(json.dumps(indices).encode()).hexdigest()

def make_protocol(root):
    """CPU audit freezes provenance, budgets, fixed evaluation, and no-repeat map."""
    dest=root/'runs/stage-b-pair';dest.mkdir(parents=True,exist_ok=True)
    path=dest/'protocol.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    storage_guard(root,20*1024**3)
    a=json.loads((root/'runs/stage-a/complete.json').read_text())
    if a['steps']!=12208:raise RuntimeError('Unexpected Stage A end')
    prep=json.loads((root/'prepared/manifest.json').read_text())
    if sha(root/'prepared/tokenizer.json')!=prep['tokenizer_sha256']:raise RuntimeError('Tokenizer mismatch')
    pools={}
    for lang in ['en','zh','ja','ko']:
        manifest=json.loads((root/'later-pools'/lang/'manifest.json').read_text())
        if not manifest['train_ready'] or manifest['tokenizer_sha256']!=prep['tokenizer_sha256']:
            raise RuntimeError('Pool not ready: '+lang)
        item=manifest['pools'][lang];file=Path(item['path'])
        if file.stat().st_size!=item['tokens']*4 or sha(file)!=item['sha256']:
            raise RuntimeError('Corrupt pool '+lang)
        arr=np.memmap(file,dtype='<u4',mode='r')
        for i in range(0,len(arr),8_000_000):
            if arr[i:i+8_000_000].max()>=65536:raise RuntimeError('Out-of-vocabulary token')
        pools[lang]=item
    allocation={}
    for name,weights in RECIPES.items():
        s=WeightedSampler(pools,weights);seen={k:set() for k in weights}
        for _ in range(TARGET):
            for k,idx in s.indices():
                if idx in seen[k]:raise RuntimeError('Repeated block in '+name)
                seen[k].add(idx)
        allocation[name]={'sequences':s.counts,'tokens':{k:n*SEQ for k,n in s.counts.items()}}
        assert sum(s.counts.values())*SEQ==TARGET*BATCH_TOKENS
    # Resume sampler continuity is a distinct changed path.
    s=WeightedSampler(pools,RECIPES['stage-b'])
    for _ in range(17):s.indices()
    t=WeightedSampler(pools,RECIPES['stage-b']);t.counts=s.counts.copy()
    assert s.indices()==t.indices()
    checkpoint=root/'runs/stage-a/latest.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['step']==a['steps'] and state['config']['batch_tokens']==BATCH_TOKENS
    assert state['config']['tokenizer_sha256']==prep['tokenizer_sha256']
    optsteps={int(v['step'].item()) for v in state['optimizer']['state'].values()}
    assert optsteps=={a['steps']}
    del state;gc.collect()
    src=Path(__file__).resolve().parents[3]
    facts=json.loads((root/'diagnostics/english-20260923/protocol.json').read_text())['facts']
    paragraph='On Tuesday at 09:00, the science team met in room 4. The meeting was not cancelled. Nora gave Leo two red books about Mars; Leo gave Nora no books. Afterward, they tested a sensor. It recorded 20 degrees Celsius before sunrise and 24 degrees at noon. The team finished the test on Friday and stored the sensor in the laboratory. The result was sent to the city office, but the books stayed with Leo.'
    prompt=src/'config/prompts/babeltele_default.txt'
    babel=prompt.read_text(encoding='utf-8')
    probes=[dict(q,max_new_tokens=128) for q in PROBES]
    probes.append({'id':'original_babeltele_english','condition':'original_prompt_no_demonstration',
                   'prompt':babel+'\n'+paragraph+'\n\n','source':paragraph,'max_new_tokens':256})
    for lang,text in [('ja','会議は火曜日の09:00に4号室で行われます。中止にはなっていません。'),
                      ('ko','회의는 화요일 09:00에 4번 방에서 열립니다. 취소되지 않았습니다.')]:
        for variant,ending in [('free','\nShort note preserving all facts:\n'),
                               ('elicited','\nPreserve all facts. You may combine languages and symbols.\nNote:')]:
            probes.append({'id':lang+'_schedule_'+variant,'condition':variant,'prompt':text+ending,
                'facts':{'day':'Tuesday','time':'09:00','room':4,'cancelled':False},'max_new_tokens':128})
    protocol={'version':'stage-b-pair-v1','parent_checkpoint':str(checkpoint),'parent_sha256':sha(checkpoint),
        'parent_step':a['steps'],'parent_tokens':a['tokens'],'tokenizer_sha256':prep['tokenizer_sha256'],
        'recipes':RECIPES,'pools':pools,'target_steps':TARGET,'tokens_per_branch':TARGET*BATCH_TOKENS,
        'allocation':allocation,'batch_tokens':BATCH_TOKENS,'sequence_length':SEQ,'micro_batch':MICRO,
        'gradient_accumulation':16,'seed':42,'world_size':1,'lr':'Continue original 4B cosine schedule at parent_step; identical B/B0',
        'optimizer':'Load same full AdamW state from Stage A, do not reset',
        'training':'Next-token cross-entropy, ordinary-text pools only; no NL-BT, math pool or emoji pool',
        'english_control':'Fresh Stage-A-excluded English from frozen later-pools; not a repeated epoch',
        'exposure_caveat':'Natural texts may contain incidental mixing; screened corpus is not proven zero-exposure.',
        'scope':'Recipe-level causal comparison within this run; cannot isolate a single language or infer commercial model histories.',
        'eval_steps':sorted(set([0,TARGET]+[math.ceil(n/BATCH_TOKENS) for n in [10_000_000,30_000_000,50_000_000]+list(range(100_000_000,800_000_001,100_000_000))])),
        'validation_blocks':16,'probes':probes,'facts':facts,
        'decoding':{'greedy':{'do_sample':False},'sample':{'do_sample':True,'temperature':.8,'top_p':.95}},
        'sample_probe_ids':['en_schedule_elicited','en_relation_elicited','zh_schedule_elicited','original_babeltele_english'],
        'semantic_scoring':'Save raw generations; no automatic semantic success based on script/emoji counts',
        'checks':{'pool_sha256':True,'token_range':True,'no_repeated_sequences':True,'sampler_resume':True,'parent_optimizer_step':True},
        'cpu_audit_created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    save(path,protocol);return protocol

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',choices=list(RECIPES),default='stage-b')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--max-wall-seconds',type=float,default=43200)
    args=p.parse_args();root=args.root;protocol=make_protocol(root)
    if args.prepare_only:print(json.dumps({k:protocol[k] for k in ['target_steps','tokens_per_branch','allocation','checks']},indent=2));return
    import fcntl
    out=root/'runs'/('stage-b-smoke' if args.smoke else args.mode);out.mkdir(exist_ok=True)
    lock=(out/'.train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'complete.json').exists():raise RuntimeError('Already complete')
    if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one visible GPU required')
    torch.cuda.set_device(0);torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    start=time.monotonic();random.seed(42);np.random.seed(42);torch.manual_seed(42)
    prep=json.loads((root/'prepared/manifest.json').read_text())
    tok=Tokenizer.from_file(str(root/'prepared/tokenizer.json'))
    protocol_hash=sha(root/'runs/stage-b-pair/protocol.json')
    assert sha(protocol['parent_checkpoint'])==protocol['parent_sha256']
    state=torch.load(out/'latest.pt' if (out/'latest.pt').exists() else protocol['parent_checkpoint'],map_location='cpu',weights_only=False)
    cfg=Qwen3Config(**json.loads((root/'runs/stage-a/configuration.json').read_text())['model_config']);cfg._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(cfg).cuda();model.load_state_dict(state['model'],strict=True)
    nparams=sum(p.numel() for p in model.parameters());assert nparams==202402304
    opt=torch.optim.AdamW([{'params':[v for v in model.parameters() if v.ndim>=2],'weight_decay':.1},
                          {'params':[v for v in model.parameters() if v.ndim<2],'weight_decay':0.}],
                         lr=3e-4,betas=(.9,.95),fused=True)
    opt.load_state_dict(state['optimizer'])
    sampler=WeightedSampler(protocol['pools'],RECIPES[args.mode])
    if 'branch_step' in state:
        assert state['protocol_sha256']==protocol_hash and state['mode']==args.mode
        step=state['branch_step'];sampler.counts=state['sampler_counts'].copy();rng=state['rng']
    else:
        assert state['step']==protocol['parent_step'];step=0;rng=state['rng'][0]
    def rng_set(r):
        random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);torch.cuda.set_rng_state(r['cuda'])
    def rng_get():
        return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state()}
    rng_set(rng);del state;gc.collect()
    configuration={'mode':args.mode,'protocol_sha256':protocol_hash,'parent_sha256':protocol['parent_sha256'],
        'model_config':cfg.to_dict(),'parameters':nparams,'target_steps':TARGET,'recipe':RECIPES[args.mode],
        'torch':torch.__version__,'visible_gpus':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'world_size':1,'batch_tokens':BATCH_TOKENS,'gradient_accumulation':16,
        'trainer_sha256':sha(__file__),'base_trainer_sha256':sha(Path(__file__).with_name('train_foundation.py')),
        'initial_optimizer_step':protocol['parent_step'],'started_epoch':time.time()}
    save(out/'configuration.json',configuration)
    def mark(status,**extra):
        save(out/'status.json',{'state':status,'mode':args.mode,'step':step,'branch_tokens':step*BATCH_TOKENS,
            'total_trajectory_tokens':protocol['parent_tokens']+step*BATCH_TOKENS,'target_steps':TARGET,
            'elapsed_seconds':time.monotonic()-start,'updated_epoch':time.time(),**extra})
    def checkpoint():
        storage_guard(root,3*1024**3)
        payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'rng':rng_get(),
            'sampler_counts':sampler.counts.copy(),'branch_step':step,'mode':args.mode,'protocol_sha256':protocol_hash}
        tmp=out/'latest.pt.tmp';torch.save(payload,tmp);tmp.replace(out/'latest.pt')
    def snapshot():
        storage_guard(root,500*1024**2);seen={};tensors={}
        for k,v in model.state_dict().items():
            key=(v.data_ptr(),tuple(v.shape),tuple(v.stride()))
            if key not in seen:seen[key]=v.detach().cpu().to(torch.bfloat16)
            tensors[k]=seen[key]
        name='final' if step==TARGET else str(step)
        tmp=out/f'weights-{name}.tmp';torch.save(tensors,tmp);tmp.replace(out/f'weights-{name}.pt')
        save(out/f'weights-{name}.json',{'branch_step':step,'branch_tokens':step*BATCH_TOKENS,
            'total_trajectory_tokens':protocol['parent_tokens']+step*BATCH_TOKENS,'model_config':cfg.to_dict()})
    def train_step(i):
        model.train();tick=time.monotonic();batch,signature=sampler.batch();lr=lr_at(protocol['parent_step']+i,False)
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);loss_sum=torch.zeros((),device='cuda')
        for j in range(16):
            ids=batch[j*MICRO:(j+1)*MICRO].to('cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(input_ids=ids[:,:-1],use_cache=False).logits
                loss=torch.nn.functional.cross_entropy(logits.float().reshape(-1,65536),ids[:,1:].reshape(-1))/16
            loss.backward();loss_sum+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss_sum) or not torch.isfinite(norm):raise RuntimeError('Nonfinite update blocked')
        opt.step();torch.cuda.synchronize()
        return {'step':i+1,'tokens':(i+1)*BATCH_TOKENS,'loss':loss_sum.item(),'learning_rate':lr,
            'gradient_norm':norm.item(),'seconds':time.monotonic()-tick,'sample_signature':signature,
            'language_tokens':{k:n*SEQ for k,n in sampler.counts.items()},
            'peak_memory_gib':torch.cuda.max_memory_allocated()/1024**3}
    @torch.inference_mode()
    def monitor():
        mark('evaluating');model.eval();r=rng_get();losses={};facts=[];gens=[];continuations=[]
        try:
            for key,item in sorted(prep['pools'].items()):
                if not key.endswith('.validation') or key.startswith('emoji_'):continue
                arr=np.memmap(item['path'],dtype='<u4',mode='r');n=min((len(arr)-1)//SEQ,16);ls=[]
                for j in range(n):
                    ids=torch.tensor(np.asarray(arr[j*SEQ:j*SEQ+SEQ+1],dtype=np.int64),device='cuda')[None,:]
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=model(input_ids=ids[:,:-1],use_cache=False).logits
                    ls.append(torch.nn.functional.cross_entropy(logits.float().reshape(-1,65536),ids[:,1:].reshape(-1)).item())
                if ls:losses[key]={'nll':float(np.mean(ls)),'tokens':n*SEQ}
                if len(arr)>=192 and not key.startswith('math_'):
                    prefix=np.asarray(arr[:128],dtype=np.int64).tolist()
                    continuations.append({'id':key,'prompt':tok.decode(prefix),'token_ids':prefix,
                        'reference':tok.decode(np.asarray(arr[128:192]).tolist()),'max_new_tokens':64})
            for q in protocol['facts']:
                prefix=tok.encode(q['prompt']).ids;scores=[]
                for choice in q['choices']:
                    suffix=tok.encode(choice).ids;ids=torch.tensor([prefix+suffix],device='cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:-1].float()
                    score=logits.log_softmax(-1).gather(1,torch.tensor(suffix,device='cuda')[:,None]).sum().item();scores.append(score)
                pred=int(np.argmax(scores));facts.append(dict(q,scores=scores,prediction=pred,correct_prediction=pred==q['correct']))
            for q in protocol['probes']+continuations:
                modes=['greedy','sample'] if q['id'] in protocol['sample_probe_ids'] else ['greedy']
                for mode in modes:
                    seed=230923+int(hashlib.sha256(q['id'].encode()).hexdigest()[:6],16)
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    prefix=q.get('token_ids') or tok.encode(q['prompt']).ids
                    ids=torch.tensor([prefix],device='cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        outids=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=q['max_new_tokens'],
                            use_cache=True,pad_token_id=0,eos_token_id=2,**protocol['decoding'][mode])[0,len(prefix):].tolist()
                    output=tok.decode(outids)
                    scripts={s:len(regex.findall(r'\p{Script='+s+r'}',output)) for s in ['Latin','Han','Hiragana','Katakana','Hangul','Cyrillic','Arabic']}
                    gens.append(dict(q,decoding=mode,seed=seed,output=output,output_token_ids=outids,
                        output_tokens=len(outids),output_utf8_bits=8*len(output.encode('utf-8')),finish_reason='stop' if outids and outids[-1]==2 else 'length',
                        script_counts=scripts,emoji_count=len(emoji.emoji_list(output)),semantic_validity='unreviewed'))
            result={'mode':args.mode,'step':step,'branch_tokens':step*BATCH_TOKENS,'protocol_sha256':protocol_hash,
                'losses':losses,'facts':facts,'fact_correct':sum(q['correct_prediction'] for q in facts),
                'fact_total':len(facts),'generations':gens,'interpretation':'Script/emoji presence is descriptive, not proof of semantic mixing.'}
            save(out/f'evaluation-{step}.json',result)
            with (out/'trajectory.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'step':step,'branch_tokens':step*BATCH_TOKENS,'losses':losses,
                    'fact_correct':result['fact_correct'],'fact_total':len(facts)},ensure_ascii=False)+'\n')
            print('EVALUATION',json.dumps({'step':step,'fact_correct':result['fact_correct'],'fact_total':len(facts),'outputs':len(gens)}),flush=True)
        finally:rng_set(r);model.train()
    if args.smoke:
        first=train_step(0);step=1;checkpoint();reference=train_step(1)
        data=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(data['model']);opt.load_state_dict(data['optimizer']);sampler.counts=data['sampler_counts'].copy();rng_set(data['rng']);del data;gc.collect()
        replay=train_step(1)
        passed=reference['sample_signature']==replay['sample_signature'] and reference['learning_rate']==replay['learning_rate'] and abs(reference['loss']-replay['loss'])<1e-4
        report={'passed':passed,'reference':reference,'replay':replay,'seconds':time.monotonic()-start,'gpu_hours':(time.monotonic()-start)/3600,'updates_excluded_from_formal_run':True}
        save(root/'runs/stage-b-pair/smoke.json',report)
        if not passed:raise RuntimeError('Resume smoke failed')
        (out/'latest.pt').unlink();print('SMOKE',json.dumps(report),flush=True);return
    session_start=step;mark('initializing',session_start_step=session_start)
    if step==0:monitor()
    # A recovered latest checkpoint owns history: retain but archive rolled-back tail.
    logpath=out/'steps.jsonl'
    if logpath.exists():
        rows=[json.loads(s) for s in logpath.read_text().splitlines() if s.strip()]
        tail=[q for q in rows if q['step']>step]
        if tail:
            with (out/'rolled-back-steps.jsonl').open('a') as f:
                for q in tail:f.write(json.dumps(q)+'\n')
            logpath.write_text(''.join(json.dumps(q)+'\n' for q in rows if q['step']<=step))
    with logpath.open('a') as log, tqdm(total=TARGET,initial=step,desc=args.mode,unit='step',mininterval=15) as bar:
        try:
            for i in range(step,TARGET):
                result=train_step(i);step=i+1
                log.write(json.dumps(result)+'\n');log.flush();bar.update(1);bar.set_postfix(loss=f"{result['loss']:.4f}",refresh=False)
                if step%10==0 or step==1:
                    mark('training',session_start_step=session_start,loss=result['loss'],learning_rate=result['learning_rate'],language_tokens=result['language_tokens'])
                    print(json.dumps(result),flush=True)
                if step%100==0:storage_guard(root,4*1024**3)
                if step%500==0:checkpoint()
                if step in protocol['eval_steps']:
                    snapshot();monitor();checkpoint()
                if STOP or time.monotonic()-start>args.max_wall_seconds-180:
                    checkpoint();mark('stopped',reason='signal_or_wall_limit');return
            checkpoint();mark('complete')
            save(out/'complete.json',{'mode':args.mode,'steps':step,'tokens':step*BATCH_TOKENS,'parent_sha256':protocol['parent_sha256'],
                'protocol_sha256':protocol_hash,'sampler_counts':sampler.counts,'wall_seconds':time.monotonic()-start})
        except Exception as e:
            mark('failed',error=repr(e));raise

if __name__=='__main__':main()
