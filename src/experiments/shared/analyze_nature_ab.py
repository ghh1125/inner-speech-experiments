"""Offline canonical-result audit and UTF-8 measurements; never calls an API."""
from pathlib import Path
import argparse, collections, csv, datetime, hashlib, json, re
import numpy as np

DATASETS = ['cnn-dailymail','arxiv','pubmed','govreport','meetingbank','quality','longbench-v2','locomo']
MODELS = ['Gemini-3.8-Flash','GPT-5.6-Luna','DeepSeek','Qwen3.8-Flash-Next','GLM-5.3-Flash','MiniMax-M3']
PROMPT = '7ce15deb920057ddc9cb9776df1c9f59dd76776097bc879d772a06f3eed432ce'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_csv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def js(v): return json.dumps(v,ensure_ascii=False,sort_keys=True)
def source_filename(dataset,model):
    if model=='DeepSeek':model='DeepSeek-V4-Pro-0813' if dataset=='locomo' else 'DeepSeek-V4.1-Flash'
    return f'{dataset}-{model}.json'

def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    out=args.out; (out/'audit').mkdir(parents=True,exist_ok=True);(out/'tables').mkdir(exist_ok=True)
    root=args.root; gen=root/'outputs/nature-output/generation-pilot-20260910-default-v2'; inp=root/'outputs/nature-output/samples/long-above-mean-200-seed20260910-v1'
    manifest=json.loads((inp/'manifest.json').read_text()); expected={r['dataset']:r for r in manifest['results']}
    files=[]; issues=[]; rows=[]; suspects=[]; config=collections.Counter(); all_samples={}
    for p in sorted((gen/'generations').glob('*.json')):
        d=json.loads(p.read_text());files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,records=len(d['records']),selected=p.name in {source_filename(ds,m) for ds in DATASETS for m in MODELS}))
    repair_files=[]
    for p in sorted((gen/'repairs').rglob('*.json')):
        repair_files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    for ds in DATASETS:
        sp=inp/ds/'samples.jsonl'; samples=[json.loads(l) for l in sp.open() if l.strip()]; all_samples[ds]=samples
        if sha(sp)!=expected[ds]['samples_sha256']: issues.append(f'{ds}: frozen-file hash mismatch')
        if len(samples)!=expected[ds]['selected']:issues.append(f'{ds}: sample count mismatch')
        samplemap={r['id']:(i+1,r) for i,r in enumerate(samples)}
        if len(samplemap)!=len(samples):issues.append(f'{ds}: duplicate input ID')
        for m in MODELS:
            p=gen/'generations'/source_filename(ds,m);d=json.loads(p.read_text()); seen=set()
            for r in d['records']:
                rid=r['id']
                if rid in seen:issues.append(f'{ds}/{m}: duplicate {rid}')
                seen.add(rid)
                if rid not in samplemap: issues.append(f'{ds}/{m}: extra {rid}');continue
                index,s=samplemap[rid]; nl=r.get('nl'); bt=r.get('bt') or ''; h=hashlib.sha256(s['nl'].encode('utf-8')).hexdigest()
                match=nl==s['nl']; recorded_hash=r.get('input_sha256'); hash_ok=recorded_hash==h if recorded_hash else None
                if not match or hash_ok is False:issues.append(f'{ds}/{m}/{index}: input mismatch')
                valid=r.get('status')=='ok' and bool(bt.strip()) and match and hash_ok is not False
                if r.get('status')=='ok' and not bt.strip(): issues.append(f'{ds}/{m}/{index}: empty ok output')
                nb=len(s['nl'].encode('utf-8'))*8;bb=len(bt.encode('utf-8'))*8 if valid else None; ratio=bb/nb if valid else None
                saved=[]
                for k,v in [('nl_bits',nb),('bt_bits',bb),('bit_ratio',ratio)]:
                    if v is not None and r.get(k) is not None and abs(r[k]-v)>1e-10: saved.append(k)
                settings=r.get('request_settings'); method=r.get('generation_method','not_recorded'); chunks=r.get('chunks',[])
                chunk_audit=[]
                for c in chunks:
                    cr=c.get('result') or c.get('attempt',{}).get('result',{})
                    chunk_audit.append({k:c.get(k) for k in ['start','end','source_sha256']}|{'finish_reason':cr.get('finish_reason'),'request_settings':c.get('request_settings') or c.get('attempt',{}).get('request_settings') or cr.get('request_settings')})
                flags=[]
                if valid:
                    if ratio<.05:flags.append('length_ratio_below_0.05')
                    if ratio>1:flags.append('longer_than_original')
                    if len(bt)<1000:flags.append('fewer_than_1000_codepoints')
                    if r.get('finish_reason') not in ['stop','all_chunks_stop',None,'historical_import']:flags.append('nonstandard_finish_reason')
                    if re.search(r'(?:\[TODO\]|\[remaining.*?\]|rest omitted|content omitted|continue in next)',bt,re.I):flags.append('possible_omission_placeholder')
                    paras=[v.strip() for v in bt.split('\n') if len(v.strip())>=80]
                    if len(paras)>3 and len(set(paras))/len(paras)<.8:flags.append('repeated_long_lines')
                    if bt.rstrip().endswith((':',',','→','->','=')):flags.append('possible_unfinished_ending')
                    if (m=='GLM-5.3-Flash' and ((ds=='cnn-dailymail' and index==147) or (ds=='longbench-v2' and index==3))) or (ds=='arxiv' and index==79):flags.append('handoff_priority_review')
                    nnums=set(re.findall(r'(?<!\w)\d+(?:[.,]\d+)*(?!\w)',nl)); bnums=set(re.findall(r'(?<!\w)\d+(?:[.,]\d+)*(?!\w)',bt))
                    numret=len(nnums&bnums)/len(nnums) if nnums else None
                    if len(nnums)>=20 and numret<.25:flags.append('low_exact_numeric_surface_retention')
                else:numret=None
                if flags:suspects.append(dict(dataset=ds,model=m,id=rid,index=index,flags=flags,ratio=ratio,numeric_surface_retention=numret,bt_start=bt[:350],bt_end=bt[-350:],action='retain; heuristic flags are not semantic verdicts'))
                row=dict(dataset=ds,model=m,id=rid,index=index,status=r.get('status','unknown'),valid=valid,input_text_match=match,input_hash_match=hash_ok,input_sha256=h,bt_sha256=hashlib.sha256(bt.encode()).hexdigest() if valid else '',nl_bits=nb,bt_bits=bb,bit_ratio=ratio,saving=1-ratio if valid else None,saved_metric_mismatches=';'.join(saved),prompt_sha256=r.get('prompt_sha256','unknown'),requested_model=r.get('requested_model','unknown'),response_model=r.get('response_model','unknown'),request_settings=js(settings) if settings is not None else 'unknown',generation_method=method,chunk_count=len(chunks),chunk_audit=js(chunk_audit),historical_reuse=method=='approved_historical_import',provenance=js(r.get('provenance','unknown')),finish_reason=r.get('finish_reason','unknown'),reasoning_tokens=r.get('reasoning_tokens'),thinking_audit=r.get('thinking_audit','unknown'),error_reason=r.get('error_reason',''),http_status=r.get('http_status'),source_file=p.name,flags=';'.join(flags))
                rows.append(row);config[(m,row['requested_model'],row['response_model'],row['request_settings'],method,row['thinking_audit'])]+=1
            missing=set(samplemap)-seen
            if missing:issues.append(f'{ds}/{m}: missing {len(missing)} records')
    commons={ds:set.intersection(*[{r['id'] for r in rows if r['dataset']==ds and r['model']==m and r['valid']} for m in MODELS]) for ds in DATASETS}
    for r in rows:r['common_valid']=r['id'] in commons[r['dataset']]
    write_csv(out/'audit/generation-records.csv',rows)
    write_csv(out/'tables/a-per-document.csv',[{k:r[k] for k in ['dataset','model','id','index','status','valid','common_valid','nl_bits','bt_bits','bit_ratio','saving','flags']} for r in rows])
    failures=[r for r in rows if not r['valid']];write_csv(out/'audit/failure-summary.csv',failures)
    write_csv(out/'audit/configuration-summary.csv',[dict(model=k[0],requested_model=k[1],response_model=k[2],request_settings=k[3],generation_method=k[4],thinking_audit=k[5],n=v) for k,v in config.items()])
    with (out/'audit/suspicious-records.jsonl').open('w') as f:
        for r in suspects:f.write(js(r)+'\n')
    summary=[];rng=np.random.default_rng(20260914)
    for scope in ['all_success','common_valid']:
        for ds in DATASETS:
            for m in MODELS:
                rr=[r for r in rows if r['dataset']==ds and r['model']==m];ok=[r for r in rr if r['valid'] and (scope=='all_success' or r['common_valid'])]
                x=np.array([r['bit_ratio'] for r in ok]); boot=rng.choice(x,size=(5000,len(x))).mean(1);lo,hi=np.quantile(boot,[.025,.975])
                summary.append(dict(scope=scope,dataset=ds,model=m,planned_n=len(rr),successful_n=sum(r['valid'] for r in rr),failed_n=sum(not r['valid'] for r in rr),analysis_n=len(ok),mean_nl_bits=np.mean([r['nl_bits'] for r in ok]),mean_bt_bits=np.mean([r['bt_bits'] for r in ok]),mean_retention=x.mean(),saving=1-x.mean(),median_retention=np.median(x),ci95_low=lo,ci95_high=hi,min_retention=x.min(),max_retention=x.max()))
    write_csv(out/'tables/a-length-by-dataset-model.csv',summary)
    overall=[]
    for scope in ['all_success','common_valid']:
        for m in MODELS:
            rr=[r for r in summary if r['scope']==scope and r['model']==m]; mean=np.mean([r['mean_retention'] for r in rr])
            overall.append(dict(scope=scope,model=m,aggregation='equal_weight_over_eight_datasets',analysis_n=sum(r['analysis_n'] for r in rr),mean_retention=mean,saving=1-mean))
    write_csv(out/'tables/a-overall.csv',overall)
    result=dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_pass=not issues,issues=issues,planned=len(rows),valid=sum(r['valid'] for r in rows),failed=len(failures),historical_reused=sum(r['historical_reuse'] for r in rows),common_valid_by_dataset={k:len(v) for k,v in commons.items()},files=files,repair_source_inventory=repair_files,sampling_manifest_sha256=sha(inp/'manifest.json'),script_sha256=sha(Path(__file__)),saved_metric_mismatch_records=sum(bool(r['saved_metric_mismatches']) for r in rows),flagged_records=len(suspects),empty_nonselected_files=[r for r in files if not r['selected']],policy='Canonical records only. Failed outputs excluded, not zero. DeepSeek pooled; actual versions retained. No source files changed. Suspicious successful outputs retained. Exact stored BT including whitespace and chunk markers.')
    # Detect concurrent mutation before accepting the snapshot.
    for f in files:
        p=Path(f['path'])
        if p.stat().st_mtime_ns!=f['mtime_ns'] or p.stat().st_size!=f['bytes']:result['issues'].append('source changed during analysis: '+p.name)
    result['audit_pass']=not result['issues'];(out/'final-manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(js({k:v for k,v in result.items() if k not in ['files','repair_source_inventory']}),flush=True)
    for r in overall:print(js(r),flush=True)
    if result['issues']:raise SystemExit('Audit failed; fix pairing before composition or figures')

if __name__=='__main__':main()
