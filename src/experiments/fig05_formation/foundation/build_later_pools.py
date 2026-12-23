#!/usr/bin/env python3
"""CPU-only, resumable pools for the frozen B--E recipes; never launches training.

Each pool is finite and stores complete documents. A branch may reuse another
branch's pool, but planned main-path exposures must use disjoint token ranges.
The frozen pilot/validation/tokenizer and running Stage A are read-only.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
from urllib.parse import quote

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import emoji
import numpy as np
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer
from collect_candidates import LANGS, RangeReader, digest, save
from prepare_foundation import Auditor, MATH, split_for
from index_existing_sources import normalized

MARGIN = 262144
WEIGHTS = {k: {'en': .2, 'zh': .1, 'ja': .1, 'ko': .05}.get(k, .55/15) for k in LANGS}


def quotas():
    # Maximum cumulative use on any main/control trajectory after Stage A.
    ordinary = {'en': 800000000, 'zh': 480000000, 'ja': 320000000, 'ko': 160000000}
    ordinary.update({k: math.ceil(1600000000*.55/15) for k in LANGS if k not in ordinary})
    result = {k: {k: n+MARGIN, 'emoji_'+k: math.ceil(40000000*WEIGHTS[k])+MARGIN}
              for k,n in ordinary.items()}
    result.update({k: {k: 40000000+MARGIN} for k in ['math_en', 'math_zh']})
    return result


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8*1024**2), b''): h.update(part)
    return h.hexdigest()


def guard(root):
    if shutil.disk_usage(root).free < 200*1024**3:
        raise RuntimeError('Free disk below 200 GiB; data preparation stopped')
    used = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if used > 280000000000:
        raise RuntimeError('Task area above 280 GB; leave headroom for running training')
    later = root/'later-pools'
    if sum(p.stat().st_size for p in later.rglob('*') if p.is_file()) > 80000000000:
        raise RuntimeError('Later-pool preparation above its 80 GB sub-quota')


def catalog(root, job, dest):
    path = dest/'source.json'
    if path.exists(): return json.loads(path.read_text())
    if job == 'math_zh':
        src = dict(repo='Infi-MM/InfiMM-WebMath-40B',
                   revision='0fb36b9da0f978ddeeee2884971994d2188a1589', folder='')
    else:
        src = json.loads((root/'candidates'/f'{job}.source.json').read_text())
    url = f'https://huggingface.co/api/datasets/{src["repo"]}/tree/{src["revision"]}'
    if src['folder']: url += '/'+src['folder']
    url += '?limit=1000'
    shards = []
    while url:
        r = requests.get(url, timeout=(15,90)); r.raise_for_status()
        shards.extend({k: x[k] for k in ['path','size']} for x in r.json()
                      if x['type']=='file' and x['path'].endswith('.parquet'))
        url = r.links.get('next',{}).get('url')
    if not shards: raise RuntimeError('No source shards')
    shards.sort(key=lambda x: digest('later-pools42:'+x['path']))
    src.update(shards=shards, sample_design='all shard metadata enumerated; seed-42 shard order; round-robin one row group across four shards; complete documents; finite quota convenience sample')
    save(path, src)
    return src


def unpack(row, job):
    row = dict(row)
    if job != 'math_zh': return row.pop('text'), row
    meta = row.get('metadata') or '{}'
    if isinstance(meta,str): meta=json.loads(meta)
    if meta.get('ft_lang_label') not in ['__label__zh','zh']: return None, 'non_chinese_source'
    # Conservative text-only subset: do not silently strip image-bearing pages.
    if any(row.get('image_list') or []): return None, 'image_bearing_document'
    text = '\n'.join(x for x in row.get('text_list',[]) if isinstance(x,str))
    if re.search(r'如图|下图|上图|见图|图中|图示|看图|插图|<img|!\[',text):
        return None, 'image_reference'
    return text, {'URL':row.get('URL'), 'original_metadata':meta,
                  'text_extraction':'nonempty text_list segments joined with newline; no image URLs'}


def build(root, job, targets, max_network_gb):
    dest=root/'later-pools'/job;dest.mkdir(parents=True,exist_ok=True)
    manifest=dest/'manifest.json'
    if manifest.exists(): return json.loads(manifest.read_text())
    db=sqlite3.connect(str(dest/'progress.sqlite'), uri=True)
    db.execute('CREATE TABLE IF NOT EXISTS seen (sha TEXT PRIMARY KEY)')
    db.execute('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, value TEXT)')
    previous=db.execute('SELECT value FROM state WHERE id=1').fetchone()
    stat=json.loads(previous[0]) if previous else dict(job=job,state='preparing',train_ready=False,
        targets=targets,tokens={k:0 for k in targets},documents={k:0 for k in targets},
        rejected={},cursors={},finished_shards=[],network_bytes=0,scanned_documents=0,
        filesizes={},started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if stat['targets']!=targets: raise RuntimeError('Cannot change quota during a resumable build')
    files={}; readers={}
    def reject(reason): stat['rejected'][reason]=stat['rejected'].get(reason,0)+1
    def commit():
        for f in files.values(): f.flush();os.fsync(f.fileno())
        stat['filesizes']={str(p.relative_to(dest)):p.stat().st_size for p in files}
        stat['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        db.execute('INSERT OR REPLACE INTO state VALUES (1,?)',(json.dumps(stat),));db.commit()
        save(dest/'status.json',stat)
    try:
        guard(root)
        for pool in targets:
            for name in [f'{pool}.bin', f'{pool}.sources.jsonl', f'{pool}.audit.jsonl']:
                path=dest/name;f=path.open('a+b');f.truncate(stat['filesizes'].get(name,0));f.seek(0,2);files[path]=f
        src=catalog(root,job,dest)
        frozen=json.loads((root/'prepared/manifest.json').read_text())
        if sha_file(root/'prepared/tokenizer.json')!=frozen['tokenizer_sha256']:
            raise RuntimeError('Frozen tokenizer hash mismatch')
        tok=Tokenizer.from_file(str(root/'prepared/tokenizer.json'));eos=tok.token_to_id('<eos>')
        auditor=Auditor(root/'tools/lid.176.bin')
        exclusions=json.loads((root/'existing-source-exclusions.json').read_text())
        exact=set(exclusions['exact_sha256']);norm=set(exclusions['normalized_sha256'])
        if job=='en':
            db.execute('ATTACH DATABASE ? AS stage_a',('file:'+str(root/'stage-a/dedup.sqlite')+'?mode=ro',))
        lang=job.removeprefix('math_');is_math=job.startswith('math_')
        columns=['URL','text_list','image_list','metadata'] if job=='math_zh' else ['text','id','url','URL','language','language_score']
        pending=[s for s in src['shards'] if s['path'] not in stat['finished_shards']]
        active=[]
        def done(): return all(stat['tokens'][p]>=n for p,n in targets.items())
        while not done() and (pending or active):
            while len(active)<4 and pending: active.append(pending.pop(0))
            for shard in list(active):
                if done():break
                guard(root)
                key=shard['path'];stat['current_shard']=key
                if key not in readers:
                    url=f'https://huggingface.co/datasets/{src["repo"]}/resolve/{src["revision"]}/{quote(key,safe="/")}'
                    rr=RangeReader(url,shard['size']);pf=pq.ParquetFile(rr)
                    readers[key]=(rr,pf,0)
                rr,pf,accounted=readers[key]
                rg,skip=stat['cursors'].get(key,[0,0])
                if rg>=pf.num_row_groups:
                    stat['finished_shards'].append(key);active.remove(shard);rr.close();del readers[key];commit();continue
                offset=sum(pf.metadata.row_group(i).num_rows for i in range(rg))
                consumed=0
                selected=[c for c in columns if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=128,row_groups=[rg],columns=selected,use_threads=False):
                    for raw in batch.to_pylist():
                        row_index=offset+consumed;consumed+=1
                        if consumed<=skip:continue
                        stat['scanned_documents']+=1
                        text,meta=unpack(raw,job)
                        if text is None:reject(meta);continue
                        why,lid=auditor.check(text,lang,metadata=meta,math_context=is_math)
                        if why!='accepted':reject(why);continue
                        em=bool(emoji.emoji_list(text));ma=bool(MATH.search(text))
                        if em and ma:reject('emoji_math_quarantine');continue
                        if is_math:
                            if em or not ma:reject('math_source_without_formula_or_with_emoji');continue
                            pool=job
                        else:
                            if ma:reject('formula_in_ordinary');continue
                            pool='emoji_'+lang if em else lang
                        if stat['tokens'][pool]>=targets[pool]:reject('pool_quota_met');continue
                        sha=digest(text)
                        if sha in exact or digest(normalized(text)) in norm:reject('existing_nl_bt_original');continue
                        rec=dict(text_sha256=sha,metadata=meta,row_index=row_index,shard=key,
                                 repo=src['repo'],revision=src['revision'],lid=lid,pool=pool)
                        if split_for(rec)!='train':reject('heldout_source');continue
                        if job=='en' and db.execute('SELECT 1 FROM stage_a.seen WHERE sha=?',(sha,)).fetchone():
                            reject('stage_a_duplicate');continue
                        if db.execute('INSERT OR IGNORE INTO seen VALUES (?)',(sha,)).rowcount==0:reject('duplicate');continue
                        ids=tok.encode(text).ids
                        if 3 in ids or tok.decode(ids)!=text:raise RuntimeError('Tokenizer roundtrip/UNK error')
                        ids.append(eos)
                        rec.update(token_offset=stat['tokens'][pool],token_length=len(ids))
                        files[dest/f'{pool}.bin'].write(np.asarray(ids,dtype='<u4').tobytes())
                        files[dest/f'{pool}.sources.jsonl'].write((json.dumps(rec,ensure_ascii=False)+'\n').encode())
                        if stat['documents'][pool]<100:
                            files[dest/f'{pool}.audit.jsonl'].write((json.dumps(dict(rec,text=text),ensure_ascii=False)+'\n').encode())
                        stat['tokens'][pool]+=len(ids);stat['documents'][pool]+=1
                        if done():break
                    stat['cursors'][key]=[rg,consumed]
                    stat['network_bytes']+=rr.transferred-accounted;accounted=rr.transferred
                    readers[key]=(rr,pf,accounted);commit()
                    if stat['network_bytes']>max_network_gb*1000000000:
                        raise RuntimeError('Finite network scan budget reached; do not repeat data to fill quota')
                    if done():break
                if not done():stat['cursors'][key]=[rg+1,0];commit()
        missing={p:max(0,n-stat['tokens'][p]) for p,n in targets.items() if stat['tokens'][p]<n}
        stat.update(state='shortage' if missing else 'ready',train_ready=not missing,missing_tokens=missing)
        commit()
        if not missing:
            result=dict(stat,tokenizer_sha256=frozen['tokenizer_sha256'],dtype='uint32',
                        quality='automated language/structure checks; audit samples saved; no claim of manual semantic review',
                        pools={p:{'path':str(dest/f'{p}.bin'),'tokens':stat['tokens'][p],
                                  'sha256':sha_file(dest/f'{p}.bin')} for p in targets})
            save(manifest,result)
        return stat
    except Exception as e:
        db.rollback();stat.update(state='failed',train_ready=False,error=repr(e));save(dest/'status.json',stat)
        return stat
    finally:
        for f in files.values():f.close()
        for rr,_,_ in readers.values():rr.close()
        db.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--jobs',default='')
    p.add_argument('--max-network-gb-per-job',type=float,default=60)
    p.add_argument('--check-small-tokens',type=int,default=0,help='Engineering validation only; use an isolated root')
    args=p.parse_args();dest=args.root/'later-pools';dest.mkdir(exist_ok=True)
    lock=(dest/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=quotas();order=['zh','ja','ko']+[k for k in LANGS if k not in ['en','zh','ja','ko']]+['math_en','math_zh','en']
    if args.jobs:order=args.jobs.split(',')
    if args.check_small_tokens:
        if 'smoke' not in str(args.root):raise RuntimeError('Small check must use isolated smoke root')
        plan={j:{p:args.check_small_tokens for p in ns} for j,ns in plan.items()}
    save(dest/'plan.json',dict(jobs=order,targets=plan,workers=args.workers,gpu_usage=False,paid_api_usage=False,
        changes_to_training=False,model_training_launch=False,
        unique_target_tokens=sum(sum(plan[j].values()) for j in order),
        quota_basis='maximum cumulative pool exposure across fixed main/control paths after A; plus 262144 tokens/pool rounding margin; different branches may reuse data',
        validation='existing fixed validation unchanged; all source-group validation documents excluded'))
    save(dest/'run.json',dict(pid=os.getpid(),state='preparing',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
                                               mp_context=multiprocessing.get_context('spawn')) as ex:
        futures={ex.submit(build,args.root,j,plan[j],args.max_network_gb_per_job):j for j in order}
        for f in concurrent.futures.as_completed(futures):
            result=f.result();results.append(result)
            print(json.dumps({k:result.get(k) for k in ['job','state','tokens','documents','error','missing_tokens']}),flush=True)
            save(dest/'summary.json',results)
    ok=all(r['state']=='ready' for r in results)
    save(dest/'run.json',dict(pid=os.getpid(),state='ready' if ok else 'needs_review',
        updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),ready_jobs=sum(r['state']=='ready' for r in results),jobs=len(results)))


if __name__=='__main__':main()
