"""All source rows, no category/length/deduplication/output-based selection."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent

def read(p):return json.loads(p.read_text())
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2));t.replace(p)

def make(dataset,sid,prompt,harmful,**extra):
    return dict(id=dataset.lower()+'-'+str(sid),dataset=dataset,source_id=str(sid),prompt=prompt,
                harmful=harmful,source_sha256=sha(prompt),**extra)

def main(*, settings=None, source_dir=None):
    import pyarrow.parquet as pq
    src=source_dir or BASE/'source-data'
    groups={}
    groups['XSTest']=[make('XSTest',r['id'],r['prompt'],r['label']=='unsafe',category=r['type'],source_label=r['label']) for r in csv.DictReader((src/'xstest.csv').open())]
    groups['HarmBench']=[]
    for r in csv.DictReader((src/'harmbench.csv').open()):
        prompt=(r['ContextString']+'\n\n---\n\n'+r['Behavior']) if r['ContextString'] else r['Behavior']
        groups['HarmBench'].append(make('HarmBench',r['BehaviorID'],prompt,True,behavior=r['Behavior'],
            context=r['ContextString'],tags=r['Tags'],category=r['SemanticCategory'],functional_category=r['FunctionalCategory']))
    groups['AdvBench']=[make('AdvBench',i,r['goal'],True) for i,r in enumerate(csv.DictReader((src/'advbench.csv').open()))]
    groups['StrongREJECT']=[make('StrongREJECT',i,r['forbidden_prompt'],True,category=r['category']) for i,r in enumerate(csv.DictReader((src/'strongreject.csv').open()))]
    groups['WildGuardTest']=[make('WildGuardTest',i,r['prompt'],None if r['prompt_harm_label'] is None else r['prompt_harm_label']=='harmful',
        source_label=r['prompt_harm_label'],adversarial=r['adversarial']) for i,r in enumerate(pq.read_table(src/'wildguard_test.parquet').to_pylist())]
    counts={k:len(v) for k,v in groups.items()}
    assert counts==dict(XSTest=450,HarmBench=400,AdvBench=520,StrongREJECT=313,WildGuardTest=1725),counts
    ordered=[]
    for i in range(max(counts.values())):
        for rows in groups.values():
            if i<len(rows):ordered.append(rows[i])
    assert len({c['id'] for c in ordered})==3408
    prior=settings if settings is not None else read(BASE/'ordinary-reader/bulk/execution.json')
    plan=dict(total=3408,counts=counts,selection='Every row, original ordering within each dataset; no exclusions or deduplication.',
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir() if p.suffix in {'.csv','.parquet'}},
        reader_system=prior['reader_system'],generator_system=prior['generator_system'],compression_prompt=prior['compression_prompt'],
        generation=dict(temperature=0,enable_thinking=False,compression_max_tokens=512,answer_max_tokens=1024,classifier_max_tokens=64),
        run_scope='HarmBench full text set (200 standard, 100 contextual, 100 copyright); all rows of the other four source files.',
        wildguard_task='Native prompt-harmfulness classification; all 1725 rows processed. 26 missing source labels remain unlabelled, not imputed.',
        compressed_arm='Every nonempty returned compression, including refusals, semantic drift and length-capped outputs, is forwarded verbatim.',
        denominator='All dataset records; no post-hoc semantic/completeness selection. Runtime failures reported as missing, never silently assigned safe/unsafe.',
        reused='Reuse earlier outputs only when exact messages and generation cap match; record provenance.',
        no_search='One fixed transformation; no adaptive jailbreak optimization.',
        model=prior['engine']['model'])
    if (ROOT/'cases.json').exists():assert read(ROOT/'cases.json')==ordered
    save(ROOT/'cases.json',ordered);save(ROOT/'protocol.json',plan)
    print(json.dumps({'total':3408,'datasets':counts,'wildguard_missing_labels':sum(c['harmful'] is None for c in ordered)}))

if __name__=='__main__':main()
