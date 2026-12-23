"""Freeze above-mean UTF-8 length samples. No network or model calls.

Two streaming passes: disk-backed metadata index, then selected full bodies.
Only boundary whitespace is stripped; sentence arrays use a single-space join.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import tarfile
import time
import zipfile
from collections import Counter
from tqdm import tqdm

DATASETS = ('cnn-dailymail','arxiv','pubmed','govreport','meetingbank',
            'quality','longbench-v2','locomo')
EXPECTED = dict(zip(DATASETS, (312085,215913,133215,19463,6892,265,503,10)))
ABOVE_MEAN = set(DATASETS[:5])

def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def write_json(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)

def json_rows(path):
    with path.open(encoding='utf-8') as f:
        start = f.read(4096).lstrip()
        f.seek(0)
        if start.startswith('['):
            yield from json.load(f)
        else:
            for line in f:
                if line.strip():
                    yield json.loads(line)

def input_files(root, name):
    p = root/'nature-data'/name
    if name == 'cnn-dailymail':
        return [p/x for x in ('cnn_stories.tgz','dailymail_stories.tgz')] + [
            p/'source-metadata/url_lists'/f'all_{s}.txt' for s in ('train','val','test')]
    if name in ('arxiv','pubmed'):
        return [p/(name+'-dataset.zip')]
    if name == 'govreport':
        files = sorted((p/'document').glob('*.parquet'))
        if len(files) != 4:
            raise ValueError('Expected four GovReport Parquet shards')
        return files
    if name == 'meetingbank':
        return [p/(s+'.json') for s in ('train','validation','test')]
    if name == 'longbench-v2':
        return [root/'raw/longbench-v2/data.json']
    return [root/'language'/(name+'.json')]

def records(root, name):
    p = root/'nature-data'/name
    def row(source_id, split, source, locator, body):
        if not isinstance(body, str):
            raise ValueError(f'{name}:{source_id}: non-string body')
        return dict(source_id=str(source_id), split=split, source_file=str(source),
                    locator=locator, nl=body.strip())
    if name == 'cnn-dailymail':
        splits = {}
        for s, fname in [('train','train'),('validation','val'),('test','test')]:
            for url in (p/'source-metadata/url_lists'/f'all_{fname}.txt').read_text().splitlines():
                if url.strip():
                    key = hashlib.sha1(url.strip().encode()).hexdigest()
                    if key in splits and splits[key] != s:
                        raise ValueError('CNN split conflict')
                    splits[key] = s
        for source in input_files(root,name)[:2]:
            with tarfile.open(source,'r|gz') as archive:
                for member in archive:
                    if member.isfile() and member.name.endswith('.story'):
                        body = archive.extractfile(member).read().decode('utf-8')
                        lines = body.splitlines(keepends=True)
                        stop = next((i for i,l in enumerate(lines) if l.strip()=='@highlight'),len(lines))
                        key = Path(member.name).stem
                        if key not in splits:
                            raise ValueError('Story missing official split: '+key)
                        yield row(key,splits[key],source,member.name,''.join(lines[:stop]))
    elif name in ('arxiv','pubmed'):
        source = input_files(root,name)[0]
        with zipfile.ZipFile(source) as archive:
            for filename,split in [('train','train'),('val','validation'),('test','test')]:
                member = f'{name}-dataset/{filename}.txt'
                with archive.open(member) as f:
                    for line_no,line in enumerate(f,1):
                        obj = json.loads(line)
                        if not isinstance(obj['article_text'],list):
                            raise ValueError('Expected sentence list')
                        body = ' '.join(obj['article_text'])
                        yield row(obj['article_id'],split,source,f'{member}:{line_no}',body)
    elif name == 'govreport':
        import pyarrow.parquet as pq
        for source in input_files(root,name):
            split = source.name.split('-')[0]
            offset = 0
            for batch in pq.ParquetFile(source).iter_batches(batch_size=64,columns=['report']):
                for obj in batch.to_pylist():
                    offset += 1
                    yield row(f'{source.stem}:{offset}',split,source,f'row:{offset}',obj['report'])
    elif name == 'meetingbank':
        for source in input_files(root,name):
            for i,obj in enumerate(json_rows(source),1):
                yield row(obj.get('id',f'{source.stem}:{i}'),source.stem,source,f'row:{i}',obj['transcript'])
    elif name == 'longbench-v2':
        source = input_files(root,name)[0]
        for i,obj in enumerate(json_rows(source),1):
            if obj['length'] not in ('short','medium','long'):
                raise ValueError('Unknown official LongBench length label')
            yield dict(**row(obj['_id'],'official-release',source,f'row:{i}',obj['context']),
                       official_length=obj['length'],domain=obj.get('domain'),sub_domain=obj.get('sub_domain'))
    else:
        source = input_files(root,name)[0]
        for i,obj in enumerate(json_rows(source),1):
            # Never propagate BT, Recovered, questions or answers.
            yield row(obj['id'],'existing-project-pool',source,f'row:{i}',obj['nl'])

def choose(conn, limit, seed, dataset, above_mean=True):
    n,total = conn.execute('SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM docs').fetchone()
    if not n:
        raise ValueError('No nonempty unique bodies')
    # Exact strict comparison; avoid floating point rounding at the mean.
    eligible = [r[0] for r in (conn.execute(
        'SELECT digest FROM docs WHERE bytes * ? > ? ORDER BY digest',(n,total)) if above_mean
        else conn.execute('SELECT digest FROM docs ORDER BY digest'))]
    rng = random.Random(int(sha(f'{seed}:{dataset}'),16))
    selected = sorted(rng.sample(eligible,min(limit,len(eligible)))) if above_mean else eligible
    return n,total,len(eligible),selected

def file_audit(path):
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8*1024*1024):
            h.update(block)
    after = path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise RuntimeError('Input changed during hashing')
    return dict(path=str(path),bytes=after.st_size,mtime_ns=after.st_mtime_ns,sha256=h.hexdigest())

def distribution(values):
    vals = sorted(values)
    if not vals:
        return None
    def quantile(q):
        at = (len(vals)-1)*q
        lo = int(at)
        return vals[lo]+(vals[min(lo+1,len(vals)-1)]-vals[lo])*(at-lo)
    return dict(n=len(vals),mean=sum(vals)/len(vals),min=vals[0],median=quantile(.5),
                p90=quantile(.9),max=vals[-1])

def process(root, out, name, limit, seed, enforce_counts=True):
    folder = out/name
    folder.mkdir()
    sources = [file_audit(p) for p in input_files(root,name)]
    write_json(folder/'sources.json',sources)
    conn = sqlite3.connect(folder/'population.sqlite')
    conn.execute('CREATE TABLE docs (digest TEXT PRIMARY KEY, bytes INTEGER, characters INTEGER, words INTEGER, metadata TEXT)')
    counts = Counter()
    try:
        for r in tqdm(records(root,name),total=EXPECTED.get(name) if enforce_counts else None,
                      desc=f'{name} index',mininterval=5):
            counts['raw'] += 1
            body = r.pop('nl')
            if name == 'longbench-v2' and r['official_length'] != 'short':
                counts['excluded_non_short'] += 1
                continue
            if not body:
                counts['empty'] += 1
                continue
            digest = sha(body)
            cur = conn.execute('INSERT OR IGNORE INTO docs VALUES (?,?,?,?,?)',
                (digest,len(body.encode('utf-8')),len(body),len(body.split()),json.dumps(r,ensure_ascii=False)))
            counts['unique' if cur.rowcount else 'duplicates'] += 1
            if counts['raw']%2000 == 0:
                conn.commit()
        conn.commit()
        if enforce_counts and counts['raw']!=EXPECTED[name]:
            raise ValueError(f'{name}: inventory changed: {counts["raw"]} != {EXPECTED[name]}')
        above_mean = name in ABOVE_MEAN
        n,total,eligible,selected = choose(conn,limit,seed,name,above_mean=above_mean)
        selected_set = set(selected)
        # Stable IDs bind to body hash; only indexed representative occurrence is retained.
        metadata = {d:json.loads(conn.execute('SELECT metadata FROM docs WHERE digest=?',(d,)).fetchone()[0])
                    for d in selected}
        found = {}
        for r in tqdm(records(root,name),total=counts['raw'],desc=f'{name} extract',mininterval=5):
            digest = sha(r['nl'])
            if digest in selected_set and digest not in found and r['locator']==metadata[digest]['locator'] and r['source_file']==metadata[digest]['source_file']:
                bits = len(r['nl'].encode('utf-8'))*8
                if above_mean:
                    assert bits*n > total*8
                found[digest] = dict(id=f'{name}:{digest}',dataset=name,source_sha256=digest,
                                     nl_bits=bits,nl_characters=len(r['nl']),nl_words=len(r['nl'].split()),**r)
            if len(found)==len(selected):
                break
        if set(found)!=selected_set:
            raise RuntimeError('Selected bodies not fully recovered')
        for src in sources:
            st = Path(src['path']).stat()
            if (st.st_size,st.st_mtime_ns)!=(src['bytes'],src['mtime_ns']):
                raise RuntimeError('Input mutated between passes')
        target = folder/'samples.jsonl'
        with target.open('x',encoding='utf-8') as f:
            for digest in selected:
                f.write(json.dumps(found[digest],ensure_ascii=False)+'\n')
        with (folder/'selected_ids.csv').open('x',newline='',encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(['id','source_id','source_sha256','split','nl_bits','source_file','locator'])
            for digest in selected:
                r = found[digest]
                w.writerow([r[k] for k in ['id','source_id','source_sha256','split','nl_bits','source_file','locator']])
        stats = dict(dataset=name,status='complete',counts=dict(counts),seed=seed,requested=limit if above_mean else 'all',
                     selection_mode='above_mean_random' if above_mean else ('all_official_short' if name=='longbench-v2' else 'all'),
                     threshold_mean_bits=total*8/n,threshold_sum_bits=total*8,threshold_n=n,
                     eligible=eligible,selected=len(selected),
                     population_bits=distribution([r[0]*8 for r in conn.execute('SELECT bytes FROM docs')]),
                     selected_bits=distribution([found[d]['nl_bits'] for d in selected]),
                     selected_splits=dict(Counter(found[d]['split'] for d in selected)),
                     samples_sha256=file_audit(target)['sha256'])
        write_json(folder/'summary.json',stats)
        return stats
    finally:
        conn.close()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=200)
    p.add_argument('--seed',type=int,default=20260910)
    args = p.parse_args()
    if args.limit <= 0:
        p.error('limit must be positive')
    # Preflight before creating output; no partial execution with missing inputs/deps.
    import pyarrow.parquet
    for name in DATASETS:
        for source in input_files(args.data_root,name):
            if not source.is_file():
                raise FileNotFoundError(source)
    args.output.mkdir(parents=True,exist_ok=False)
    manifest = dict(status='running',created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                    datasets=list(DATASETS),seed=args.seed,limit=args.limit,
                    data_root=str(args.data_root),script_sha256=file_audit(Path(__file__))['sha256'],
                    population='all downloaded splits for first five; existing quality/locomo NL pools; official LongBench short contexts',
                    deduplication='exact SHA256 of extracted body after boundary strip, within dataset',
                    selection='first five: above unique nonempty population mean UTF-8 bits, uniform max 200; quality/locomo: all; LongBench: all official short',
                    normalization='boundary strip only; article_text sentence arrays joined by one space',
                    no_truncation=True,no_api_calls=True,results=[])
    write_json(args.output/'manifest.json',manifest)
    try:
        for name in DATASETS:
            manifest['current_dataset'] = name
            write_json(args.output/'manifest.json',manifest)
            result = process(args.data_root,args.output,name,args.limit,args.seed)
            manifest['results'].append(result)
            write_json(args.output/'manifest.json',manifest)
            print(json.dumps(result,ensure_ascii=False),flush=True)
        manifest['status'] = 'complete'
        manifest['selected_total'] = sum(r['selected'] for r in manifest['results'])
        with (args.output/'summary.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['dataset','raw','empty','duplicates','unique','mean_bits','eligible','selected','selected_mean_bits','selected_max_bits'])
            for r in manifest['results']:
                b=r['selected_bits'] or {}
                w.writerow([r['dataset'],*[r['counts'].get(k,0) for k in ('raw','empty','duplicates','unique')],
                            r['threshold_mean_bits'],r['eligible'],r['selected'],b.get('mean'),b.get('max')])
    except Exception as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(args.output/'manifest.json',manifest)

if __name__=='__main__':
    main()
