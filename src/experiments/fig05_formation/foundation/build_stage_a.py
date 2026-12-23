#!/usr/bin/env python3
"""Prepare a full, finite Stage A pool. No replacement, no model generation."""
import argparse, gzip, hashlib, json, math, sqlite3, time
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pyarrow.parquet as pq
import emoji
from tokenizers import Tokenizer
from collect_candidates import RangeReader, save, digest
from prepare_foundation import Auditor, MATH, split_for
from index_existing_sources import normalized
import shutil
from tqdm import tqdm

def guard(root):
    if shutil.disk_usage(root).free < 200*1024**3:raise RuntimeError('Disk free below 200 GiB')
    if sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) > 150*1024**3:
        raise RuntimeError('Data area exceeded 150 GiB')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--target-tokens',type=int,default=math.ceil(1_600_000_000/131072)*131072+2048)
    a=p.parse_args();root=a.root;dest=root/'stage-a';dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists():print('Stage A already frozen');return
    if (dest/'train.bin.partial').exists():raise RuntimeError('Partial previous build exists; inspect before restarting')
    prep=json.loads((root/'prepared/manifest.json').read_text())
    tok=Tokenizer.from_file(str(root/'prepared/tokenizer.json'));eos=tok.token_to_id('<eos>')
    aud=Auditor(root/'tools/lid.176.bin')
    exclusions=json.loads((root/'existing-source-exclusions.json').read_text())
    exact_exclusions=set(exclusions['exact_sha256']);norm_exclusions=set(exclusions['normalized_sha256'])
    source=json.loads((root/'candidates/en.source.json').read_text())
    save(dest/'source.json',source)
    db=sqlite3.connect(dest/'dedup.sqlite');db.execute('CREATE TABLE IF NOT EXISTS seen (sha TEXT PRIMARY KEY)')
    stat={'state':'preparing','target_tokens':a.target_tokens,'tokens':0,'documents':0,'rejected':{},
          'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'train_ready':False}
    def reject(k):stat['rejected'][k]=stat['rejected'].get(k,0)+1
    progress=tqdm(total=a.target_tokens,desc='Prepare Stage A',unit='tok',unit_scale=True,mininterval=30)
    try:
        with (dest/'train.bin.partial').open('wb') as bf, gzip.open(dest/'sources.jsonl.gz.partial','wt',compresslevel=1) as sf:
            for shard in source['shards']:
                guard(root)
                stat['shard']=shard['path'];save(dest/'status.json',stat)
                url=f'https://huggingface.co/datasets/{source["repo"]}/resolve/{source["revision"]}/{quote(shard["path"],safe="/")}'
                with RangeReader(url,shard['size']) as rr:
                    pf=pq.ParquetFile(rr);cols=[c for c in ['text','id','url'] if c in pf.schema_arrow.names];offset=0
                    for batch in pf.iter_batches(batch_size=256,columns=cols,use_threads=False):
                        accepted=[]
                        for row in batch.to_pylist():
                            idx=offset;offset+=1;text=row.pop('text')
                            why,lid=aud.check(text,'en')
                            if why!='accepted':reject(why);continue
                            if MATH.search(text):reject('formula');continue
                            if emoji.emoji_list(text):reject('emoji');continue
                            sha=digest(text)
                            if sha in exact_exclusions or digest(normalized(text)) in norm_exclusions:
                                reject('existing_nl_bt_original');continue
                            record={'text_sha256':sha,'metadata':row,'row_index':idx,'shard':shard['path'],
                                    'repo':source['repo'],'revision':source['revision'],'lid':lid}
                            if split_for(record)!='train':reject('heldout_source');continue
                            if db.execute('INSERT OR IGNORE INTO seen VALUES (?)',(sha,)).rowcount==0:reject('duplicate');continue
                            accepted.append((text,record))
                        encodings=tok.encode_batch([text for text,_ in accepted])
                        for (text,record),enc in zip(accepted,encodings):
                            if tok.decode(enc.ids)!=text:raise RuntimeError('Tokenizer roundtrip')
                            if 3 in enc.ids:raise RuntimeError('Unknown token')
                            ids=enc.ids+[eos];record['token_offset']=stat['tokens'];record['token_length']=len(ids)
                            np.asarray(ids,dtype='<u4').tofile(bf)
                            # Original text is recoverable from frozen source locator and exact hash.
                            sf.write(json.dumps(record,ensure_ascii=False)+'\n')
                            stat['tokens']+=len(ids);stat['documents']+=1
                        db.commit();bf.flush();sf.flush()
                        stat['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
                        save(dest/'status.json',stat)
                        progress.set_postfix(docs=stat['documents'],refresh=False)
                        progress.update(stat['tokens']-progress.n)
                        if stat['documents']%4096<256:guard(root)
                        if stat['tokens']>=a.target_tokens:break
                if stat['tokens']>=a.target_tokens:break
        if stat['tokens']<a.target_tokens:raise RuntimeError('Frozen source shards exhausted before required unique token count')
        (dest/'train.bin.partial').replace(dest/'train.bin')
        (dest/'sources.jsonl.gz.partial').replace(dest/'sources.jsonl.gz')
        h=hashlib.sha256()
        with (dest/'train.bin').open('rb') as f:
            for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
        stat.update(state='ready',train_ready=True,tokenizer_sha256=prep['tokenizer_sha256'],
                    bin_sha256=h.hexdigest(),dtype='uint32',path=str(dest/'train.bin'),
                    split='exclude fixed heldout hostname hashes; exact document dedup; complete docs')
        save(dest/'manifest.json',stat);save(dest/'status.json',stat)
    except Exception as e:
        stat.update(state='failed',error=repr(e));save(dest/'status.json',stat);raise
    finally:progress.close();db.close()
    print(json.dumps(stat),flush=True)

if __name__=='__main__':main()
