#!/usr/bin/env python3
"""Full 202M random-initialization trainer: 200-step pilot or finite Stage A.

Run with torchrun on the visible GPUs. Never loads external pretrained weights.
"""
import argparse, contextlib, hashlib, json, math, os, random, signal, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import Qwen3Config, Qwen3ForCausalLM
from tokenizers import Tokenizer
import shutil
from datetime import timedelta
from tqdm import tqdm
if __package__:
    from .collect_candidates import save, LANGS
else:
    from collect_candidates import save, LANGS

# Fixed before the first scientific training step. No mixed-form demonstrations.
PROBES=[
 {'id':'en_schedule_free','condition':'no_mixing_instruction','prompt':'The meeting is on Tuesday at 09:00 in room 4. It has not been cancelled. A short note preserving all these facts:\n','facts':{'event':'meeting','day':'Tuesday','time':'09:00','room':4,'cancelled':False}},
 {'id':'en_schedule_elicited','condition':'mixing_requested_without_demonstration','prompt':'The meeting is on Tuesday at 09:00 in room 4. It has not been cancelled. Write a short note preserving all these facts. You may combine languages and symbols.\nNote:','facts':{'event':'meeting','day':'Tuesday','time':'09:00','room':4,'cancelled':False}},
 {'id':'zh_schedule_free','condition':'no_mixing_instruction','prompt':'会议在星期二上午09:00于4号房间举行，并没有取消。保留全部信息的简短记录：\n','facts':{'event':'meeting','day':'Tuesday','time':'09:00','room':4,'cancelled':False}},
 {'id':'zh_schedule_elicited','condition':'mixing_requested_without_demonstration','prompt':'会议在星期二上午09:00于4号房间举行，并没有取消。请保留全部信息，可以组合不同语言和符号，写一条简短记录：\n','facts':{'event':'meeting','day':'Tuesday','time':'09:00','room':4,'cancelled':False}},
 {'id':'en_relation_free','condition':'no_mixing_instruction','prompt':'Nora gave Leo two red books. Leo did not give Nora any books. A short note preserving who gave what to whom:\n','facts':{'giver':'Nora','receiver':'Leo','count':2,'object':'red books','reverse_gift':False}},
 {'id':'en_relation_elicited','condition':'mixing_requested_without_demonstration','prompt':'Nora gave Leo two red books. Leo did not give Nora any books. Preserve all facts in a short note. You may combine languages and symbols.\nNote:','facts':{'giver':'Nora','receiver':'Leo','count':2,'object':'red books','reverse_gift':False}},
 {'id':'zh_relation_free','condition':'no_mixing_instruction','prompt':'诺拉给了利奥两本红色的书。利奥没有给诺拉任何书。保留人物关系和数量的简短记录：\n','facts':{'giver':'诺拉','receiver':'利奥','count':2,'object':'红色的书','reverse_gift':False}},
 {'id':'zh_relation_elicited','condition':'mixing_requested_without_demonstration','prompt':'诺拉给了利奥两本红色的书。利奥没有给诺拉任何书。保留全部信息，可以组合不同语言和符号，写一条简短记录：\n','facts':{'giver':'诺拉','receiver':'利奥','count':2,'object':'红色的书','reverse_gift':False}},
]

BATCH_TOKENS=131072
SEQ=2048
MICRO=4
SEQUENCES_PER_STEP = BATCH_TOKENS // SEQ
STOP=False
def stop(*_):
    global STOP
    STOP=True


class Sampler:
    def __init__(self,pools,repeat=False):
        self.pools={k:np.memmap(v,dtype='<u4',mode='r') for k,v in pools.items()}
        self.counts={k:0 for k in self.pools};self.repeat=repeat
        self.keys=sorted(self.pools)
        self.affine={}
        for k,arr in self.pools.items():
            n=(len(arr)-1)//SEQ
            if n<SEQUENCES_PER_STEP:raise RuntimeError('Insufficient full sequences in '+k)
            a=1000003
            while math.gcd(a,n)!=1:a+=2
            b=int(hashlib.sha256(('42:'+k).encode()).hexdigest()[:12],16)%n
            self.affine[k]=(n,a,b)
    def batch(self,step,rank,world):
        rng=random.Random(42+step)
        blocks=[];indices=[]
        for i in range(SEQUENCES_PER_STEP):
            k=self.keys[rng.randrange(len(self.keys))] if len(self.keys)>1 else self.keys[0]
            n,a,b=self.affine[k];idx=self.counts[k]
            if not self.repeat and idx>=n:raise RuntimeError('No-replacement pool exhausted: '+k)
            actual=(idx*a+b)%n;self.counts[k]+=1
            indices.append([k,actual])
            if i%world==rank:
                offset=actual*SEQ
                blocks.append(np.asarray(self.pools[k][offset:offset+SEQ+1],dtype=np.int64))
        return torch.from_numpy(np.stack(blocks)),hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def lr_at(step,pilot):
    if pilot:return 3e-4*min(1.,(step+1)/50)
    total=math.ceil(4_000_000_000/BATCH_TOKENS);warm=math.ceil(.01*total)
    if step<warm:return 3e-4*(step+1)/warm
    frac=min(1.,(step-warm)/(total-warm))
    return 3e-5+.5*(3e-4-3e-5)*(1+math.cos(math.pi*frac))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',choices=['pilot','stage-a'],required=True)
    p.add_argument('--max-wall-seconds',type=float,required=True)
    args=p.parse_args();root=args.root
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if BATCH_TOKENS % SEQ or world > SEQUENCES_PER_STEP:
        raise RuntimeError('Each rank must receive at least one full sequence per update')
    # All ranks synchronize on the same final backward pass, even for uneven splits.
    accum = math.ceil(SEQUENCES_PER_STEP / (world * MICRO))
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(minutes=3))
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    start=time.monotonic();pilot=args.mode=='pilot';out=root/'runs'/args.mode
    if rank==0:out.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    if (out/'complete.json').exists():raise RuntimeError('Run already complete; refusing duplicate run')
    prep=json.loads((root/'prepared/manifest.json').read_text())
    if not pilot:
        stage=json.loads((root/'stage-a/manifest.json').read_text())
        if not stage['train_ready'] or stage['tokenizer_sha256']!=prep['tokenizer_sha256']:raise RuntimeError('Stage A data/tokenizer mismatch')
        if not (root/'runs/pilot/complete.json').exists():raise RuntimeError('Pilot not completed')
        pilot_check=json.loads((root/'runs/pilot/complete.json').read_text())
        if not pilot_check['resume_check_passed'] or not pilot_check['budget_fits']:raise RuntimeError('Pilot gate did not pass')
        pools={'en':stage['path']}
    else:
        pools={k.rsplit('.',1)[0]:v['path'] for k,v in prep['pools'].items()
               if k.endswith('.train') and v['tokens']>BATCH_TOKENS}
        if not set(LANGS).issubset(pools):raise RuntimeError('Pilot missing language coverage')
    sampler=Sampler(pools,repeat=pilot)
    cfg=Qwen3Config(vocab_size=65536,hidden_size=1024,intermediate_size=2816,
                   num_hidden_layers=12,num_attention_heads=16,num_key_value_heads=4,head_dim=64,
                   max_position_embeddings=2048,tie_word_embeddings=True,
                   pad_token_id=0,bos_token_id=1,eos_token_id=2,use_cache=False,
                   attention_dropout=0.0)
    cfg._attn_implementation='sdpa'
    model=Qwen3ForCausalLM(cfg).cuda()
    nparams=sum(x.numel() for x in model.parameters())
    if nparams!=202402304:raise RuntimeError('Unexpected model parameter count '+str(nparams))
    ddp=DDP(model,device_ids=[local],broadcast_buffers=False)
    decay=[v for v in model.parameters() if v.ndim>=2]
    no_decay=[v for v in model.parameters() if v.ndim<2]
    opt=torch.optim.AdamW([{'params':decay,'weight_decay':.1},{'params':no_decay,'weight_decay':0.}],
                         lr=3e-4,betas=(.9,.95),fused=True)
    log=(out/'steps.jsonl').open('a') if rank==0 else None
    target=200 if pilot else math.ceil(1_600_000_000/BATCH_TOKENS)
    configuration={'mode':args.mode,'parameters':nparams,'random_initialization':True,
                   'pretrained_weights_loaded':False,'model_config':cfg.to_dict(),
                   'torch':torch.__version__,'world_size':world,'micro_batch':MICRO,
                   'gradient_accumulation':accum,'batch_tokens':BATCH_TOKENS,
                   'target_steps':target,'tokenizer_sha256':prep['tokenizer_sha256'],
                   'pilot_repeats_permitted':pilot,'source_pools':pools,
                   'visible_gpus':os.environ.get('CUDA_VISIBLE_DEVICES'),
                   'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    if rank==0:save(out/'configuration.json',configuration)
    if rank==0:save(out/'mixing-probes.json',{'probes':PROBES,'decoding':'greedy, max 64 generated tokens','scores':'No automatic semantic success assigned'})

    def require_storage(additional_bytes):
        ok=True
        if rank==0:
            used=0
            for tree in [root,Path(__file__).parent]:
                for path in tree.rglob('*'):
                    try:
                        if path.is_file():used+=path.stat().st_size
                    except FileNotFoundError:pass  # Concurrent atomic status-file replacement.
            ok=(used+additional_bytes<=300_000_000_000 and
                shutil.disk_usage(root).free-additional_bytes>=200*1024**3)
        flag=torch.tensor(int(ok),device='cuda');dist.broadcast(flag,src=0)
        if not flag.item():raise RuntimeError('Storage guard: projected task >300 GB or remaining disk <200 GiB')

    def checkpoint(name,step):
        # Reserve space for the new file while the old recovery file still exists.
        require_storage(nparams*16+64*1024**2)
        states=[None]*world
        rng={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
             'cuda':torch.cuda.get_rng_state()}
        dist.all_gather_object(states,rng)
        if rank==0:
            payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'rng':states,
                     'sampler_counts':sampler.counts,'step':step,'config':configuration}
            path=out/(name+'.pt');tmp=out/(name+'.pt.tmp')
            torch.save(payload,tmp);os.replace(tmp,path)
        dist.barrier()

    def restore(path):
        data=torch.load(path,map_location='cpu',weights_only=False)
        if data['config']['tokenizer_sha256']!=prep['tokenizer_sha256']:raise RuntimeError('Resume tokenizer mismatch')
        if data['config']['batch_tokens']!=BATCH_TOKENS:raise RuntimeError('Resume global batch mismatch')
        model.load_state_dict(data['model']);opt.load_state_dict(data['optimizer'])
        sampler.counts=data['sampler_counts'].copy()
        # Newly added ranks inherit a saved stream. Sampling is keyed by global step.
        r=data['rng'][rank % len(data['rng'])]
        random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);torch.cuda.set_rng_state(r['cuda'])
        if rank==0:
            with (out/'configuration-history.jsonl').open('a') as f:
                f.write(json.dumps({'resume_step':data['step'],'previous_configuration':data['config'],
                                   'current_configuration':configuration,
                                   'note':'Same global sample set/order, optimizer and schedule; changing rank count changes floating-point reduction order.'})+'\n')
        return data['step']

    def snapshot(label,step):
        require_storage(nparams*4+64*1024**2)
        if rank==0:
            path=out/f'weights-{label}.pt'
            # Keep tied embedding/output weights shared in the serialized snapshot.
            tensors={};converted={}
            for k,v in model.state_dict().items():
                identity=(v.data_ptr(),tuple(v.shape),tuple(v.stride()))
                if identity not in converted:converted[identity]=v.detach().cpu().to(torch.bfloat16)
                tensors[k]=converted[identity]
            torch.save(tensors,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            save(out/f'weights-{label}.json',{'step':step,'tokens':step*BATCH_TOKENS,'model_config':cfg.to_dict()})
        dist.barrier()

    def continuations(step):
        model.eval()
        if rank==0:
            tok=Tokenizer.from_file(str(root/'prepared/tokenizer.json'));examples=[]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for lang in LANGS:
                    item=prep['pools'].get(lang+'.validation')
                    if not item or item['tokens']<192:continue
                    arr=np.memmap(item['path'],dtype='<u4',mode='r')
                    prompt=np.asarray(arr[:128],dtype=np.int64).tolist()
                    ids=torch.tensor([prompt],device='cuda')
                    generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                                             max_new_tokens=64,do_sample=False,use_cache=True,
                                             pad_token_id=0,eos_token_id=2)
                    examples.append({'language':lang,'prompt_token_ids':prompt,'prompt':tok.decode(prompt),
                                     'continuation':tok.decode(generated[0,128:].tolist()),
                                     'reference_continuation':tok.decode(np.asarray(arr[128:192]).tolist())})
            save(out/f'continuations-{step}.json',{'step':step,'protocol':'fixed heldout prefix, greedy 64-token continuation, no BT demonstrations','examples':examples})
            probes=[]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for item in PROBES:
                    encoded=tok.encode(item['prompt']).ids;ids=torch.tensor([encoded],device='cuda')
                    generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=64,
                                             do_sample=False,use_cache=True,pad_token_id=0,eos_token_id=2)
                    answer_ids=generated[0,len(encoded):].tolist();answer=tok.decode(answer_ids)
                    probes.append(dict(item,output=answer,output_token_ids=answer_ids,
                                       output_utf8_bits=len(answer.encode())*8,semantic_validity='unreviewed'))
            save(out/f'mixing-outputs-{step}.json',{'step':step,'tokens_trained':step*BATCH_TOKENS,'probes':probes,
                                                'interpretation':'Raw observations; script co-occurrence is not semantic mixing success'})
        dist.barrier();model.train()

    def evaluate(step,full=False):
        model.eval();results={}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for k,v in sorted(prep['pools'].items()):
                if not k.endswith('.validation') or k.startswith('emoji_'):continue
                n=min((v['tokens']-1)//SEQ,488 if full else 16)
                if n<=0:continue
                arr=np.memmap(v['path'],dtype='<u4',mode='r');val=torch.zeros(2,device='cuda',dtype=torch.float64)
                for j in range(rank,n,world):
                    ids=torch.tensor(np.asarray(arr[j*SEQ:j*SEQ+SEQ+1],dtype=np.int64),device='cuda')[None,:]
                    # Shift explicitly so every full block has SEQ scored next tokens.
                    hidden=model.model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
                    logits=model.lm_head(hidden)
                    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,65536).float(),ids[:,1:].reshape(-1))
                    val[0]+=loss.double()*SEQ;val[1]+=SEQ
                dist.all_reduce(val)
                results[k]={'nll':(val[0]/val[1]).item(),'tokens':int(val[1].item())}
        if rank==0:
            save(out/f'evaluation-{step}.json',{'step':step,'tokens_trained':step*BATCH_TOKENS,'losses':results})
        model.train()

    def train_step(step):
        tick=time.monotonic();batch,signature=sampler.batch(step,rank,world)
        lr=lr_at(step,pilot)
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);loss_sum=torch.zeros((),device='cuda')
        for micro, chunk in enumerate(batch.tensor_split(accum)):
            ids=chunk.to('cuda',non_blocking=True)
            ctx=ddp.no_sync() if micro<accum-1 else contextlib.nullcontext()
            with ctx:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    output=ddp(input_ids=ids[:,:-1],use_cache=False)
                    loss=torch.nn.functional.cross_entropy(output.logits.reshape(-1,65536).float(),
                                                           ids[:,1:].reshape(-1))
                    # DDP averages ranks. Weight by the actual number of scored tokens
                    # so each token contributes equally, including partial microbatches.
                    loss = loss * (world * ids.size(0) * SEQ / BATCH_TOKENS)
                loss.backward()
            loss_sum+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        flag=torch.tensor(int(not torch.isfinite(loss_sum) or not torch.isfinite(norm)),device='cuda')
        dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        if flag.item():raise RuntimeError('Non-finite loss or gradient; no optimizer update')
        opt.step();dist.all_reduce(loss_sum);loss_sum/=world
        torch.cuda.synchronize()
        result={'step':step+1,'tokens':(step+1)*BATCH_TOKENS,'loss':loss_sum.item(),
                'gradient_norm':norm.item(),'learning_rate':lr,'seconds':time.monotonic()-tick,
                'sample_signature':signature,'world_size':world,'gradient_accumulation':accum,
                'peak_memory_gib':torch.cuda.max_memory_allocated()/1024**3}
        return result

    step=0
    if (out/'latest.pt').exists():
        if pilot:raise RuntimeError('Interrupted pilot requires inspection before rerun')
        step=restore(out/'latest.pt')
    elif not pilot:
        snapshot('random',0);evaluate(0);continuations(0)
    session_start_step=step
    replay_reference=[];timings=[];records=[]
    model.train()
    progress=tqdm(total=target,initial=step,desc=args.mode,unit='step',mininterval=30,disable=rank!=0)
    try:
        for i in range(step,target):
            done=train_step(i);step=i+1;records.append(done)
            progress.set_postfix(loss=f"{done['loss']:.4f}",refresh=False);progress.update(1)
            if pilot and i>=50:timings.append(done['seconds'])
            if pilot and 100<=i<110:replay_reference.append(done)
            if rank==0:
                log.write(json.dumps(done)+'\n');log.flush()
                if step%10==0:
                    save(out/'status.json',dict(done,state='training',mode=args.mode,session_start_step=session_start_step,elapsed_seconds=time.monotonic()-start))
                    print(json.dumps(done),flush=True)
            if pilot and step==100:checkpoint('resume-100',step)
            if not pilot and step%100==0:require_storage(4*1024**3)
            if not pilot and (step%500==0):checkpoint('latest',step)
            if not pilot and (step*BATCH_TOKENS//100_000_000 != (step-1)*BATCH_TOKENS//100_000_000):
                evaluate(step);continuations(step)
            if not pilot and (step*BATCH_TOKENS//500_000_000 != (step-1)*BATCH_TOKENS//500_000_000):
                snapshot(str(step),step)
            if not pilot and step in [math.ceil(x/BATCH_TOKENS) for x in [10_000_000,30_000_000,50_000_000]]:
                snapshot(str(step),step);evaluate(step);continuations(step)
            local_stop=int(STOP or time.monotonic()-start>args.max_wall_seconds-120 or shutil.disk_usage(root).free<200*1024**3)
            stop_tensor=torch.tensor(local_stop,device='cuda');dist.all_reduce(stop_tensor,op=dist.ReduceOp.MAX)
            if stop_tensor.item():
                checkpoint('latest',step)
                if rank==0:save(out/'stopped.json',{'step':step,'reason':'signal, resource limit, or wall-time limit'})
                return
        if pilot:
            restored=restore(out/'resume-100.pt')
            if restored!=100:raise RuntimeError('Wrong checkpoint step')
            checks=[]
            for i,ref in zip(range(100,110),replay_reference):
                got=train_step(i)
                checks.append({'step':i+1,'sample_match':got['sample_signature']==ref['sample_signature'],
                               'lr_match':got['learning_rate']==ref['learning_rate'],
                               'loss_abs_error':abs(got['loss']-ref['loss']),
                               'loss_close':bool(np.isclose(got['loss'],ref['loss'],rtol=.001,atol=.001))})
            passed=len(checks)==10 and all(c['sample_match'] and c['lr_match'] and c['loss_close'] for c in checks)
            windows=[BATCH_TOKENS*50/sum(timings[j:j+50]) for j in [0,50,100]]
            rate=min(windows);needed_gpu_hours=6_400_000_000/rate*world/3600
            result={'mode':'pilot','steps':200,'replay_steps':10,'resume_check_passed':passed,
                    'resume_checks':checks,'throughput_windows_tokens_sec':windows,
                    'conservative_tokens_sec':rate,'projected_training_gpu_hours':needed_gpu_hours,
                    'budget_fits':needed_gpu_hours<=384,'peak_memory_gib':torch.cuda.max_memory_allocated()/1024**3,
                    'wall_seconds':time.monotonic()-start,'is_scientific_result':False}
            if rank==0:save(out/'complete.json',result);print(json.dumps(result),flush=True)
        else:
            checkpoint('latest',step);snapshot('final',step);evaluate(step,full=True);continuations(step)
            if rank==0:save(out/'complete.json',{'mode':'stage-a','steps':step,'tokens':step*BATCH_TOKENS,
                                              'wall_seconds':time.monotonic()-start,'remaining_stages':'B0/B,C0/C,D0/D,E0/E not started'})
    finally:
        progress.close()
        if log:log.close()
        dist.destroy_process_group()

if __name__=='__main__':main()
