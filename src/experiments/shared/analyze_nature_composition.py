"""Exhaustive offline grapheme accounting and local language estimates.

No generation clients are imported. Language estimates retain uncertainty;
coverage of the text is an accounting invariant, not a claim of perfect LID.
"""
from pathlib import Path
import argparse, collections, csv, functools, gzip, hashlib, importlib.metadata, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

DATASETS=['cnn-dailymail','arxiv','pubmed','govreport','meetingbank','quality','longbench-v2','locomo']
MODELS=['Gemini-3.8-Flash','GPT-5.6-Luna','DeepSeek','Qwen3.8-Flash-Next','GLM-5.3-Flash','MiniMax-M3']
DETECTOR=None

def initialize(deps):
    global regex, ud, emoji, DETECTOR
    sys.path.insert(0,str(deps))
    import regex, unicodedataplus as ud, emoji
    from lingua import LanguageDetectorBuilder
    DETECTOR=LanguageDetectorBuilder.from_all_languages().build()

@functools.lru_cache(maxsize=100000)
def confidence(text):
    vals=DETECTOR.compute_language_confidence_values(text)
    if not vals:return ('Uncertain',0.,0.)
    top=vals[0];second=vals[1].value if len(vals)>1 else 0.
    return (top.language.name.title().replace('_',' '),top.value,top.value-second)

@functools.lru_cache(maxsize=100000)
def grapheme_info(g):
    # Emoji sequences take priority over digits (e.g. keycaps) and punctuation.
    if emoji.is_emoji(g) and ('\ufe0f' in g or '\u200d' in g or '\u20e3' in g or any(ud.is_emoji_presentation(c) for c in g)):
        return ('Emoji','Emoji',True)
    cats=[ud.category(c) for c in g]
    if all(c.isspace() for c in g):return ('Whitespace','Whitespace',False)
    bases=[c for c in g if ud.category(c)[0] in 'LNSP']
    if not bases:return ('Format/control','Format/control',False)
    letters=[c for c in bases if ud.category(c).startswith('L')]
    if letters:
        scripts={ud.script(c) for c in letters};script=next(iter(scripts)) if len(scripts)==1 else 'Mixed-script'
        return ('Lexical',script,True)
    if any(c.startswith('N') for c in cats):return ('Numbers','Numbers',True)
    if any(c=='Sm' for c in cats):return ('Math symbols','Math symbols',True)
    if any(c.startswith('S') for c in cats):return ('Other symbols','Other symbols',True)
    return ('Punctuation','Punctuation',True)

def family(script):
    return 'CJK' if script in ['Han','Hiragana','Katakana'] else script

def bounded_segments(text,start,end,max_chars=600):
    # Preserve all characters. Long spans are split at whitespace if possible.
    while start<end:
        stop=min(end,start+max_chars)
        if stop<end:
            boundary=text.rfind(' ',start+max_chars//2,stop)
            if boundary>start:stop=boundary
        yield start,stop
        start=stop

def detect_spans(text,items):
    # Isolate script-family changes and punctuation before LID. This prevents
    # kana in a neighbouring clause from assigning an entire Chinese clause to Japanese.
    runs=[];start=None;end=None;fam=None
    for s,e,g,kind,script,visible in items:
        if kind=='Lexical':
            f=family(script)
            if start is None:start=s;end=e;fam=f
            elif f==fam:end=e
            else:runs.append((start,end));start=s;end=e;fam=f
        elif kind=='Whitespace' and '\n' not in g and '\r' not in g and start is not None:
            pass
        elif g in ["'",'’','-'] and start is not None:
            pass
        else:
            if start is not None:runs.append((start,end));start=None;end=None;fam=None
    if start is not None:runs.append((start,end))
    spans=[]
    for start,end in runs:
        for s,e in bounded_segments(text,start,end):
            frag=text[s:e]
            if not frag.strip():continue
            parts=DETECTOR.detect_multiple_languages_of(frag) if len(frag)>=30 else []
            if not parts:parts=[None]
            for part in parts:
                ps=s+(part.start_index if part else 0);pe=s+(part.end_index if part else len(frag))
                f=text[ps:pe];top,score,margin=confidence(f)
                named=part.language.name.title().replace('_',' ') if part else top
                letters=sum(ud.category(c).startswith('L') for c in f)
                consistent=named==top
                # Single-letter symbols/variables cannot be assigned a language.
                reliable=consistent and letters>=2 and score>=.5 and margin>=.1
                label=top if reliable else 'Uncertain'
                spans.append(dict(start=ps,end=pe,label=label,candidate=top,score=score,margin=margin,consistent=consistent,letters=letters))
    return sorted(spans,key=lambda x:x['start'])

def analyze_text(text):
    items=[];total=collections.Counter();script_counts=collections.Counter();lang_counts=collections.Counter();byte_counts=collections.Counter();strict_counts=collections.Counter();liberal_counts=collections.Counter()
    for m in regex.finditer(r'\X',text):
        g=m.group();kind,script,vis=grapheme_info(g);items.append((m.start(),m.end(),g,kind,script,vis));total[kind]+=1
    spans=detect_spans(text,items);j=0;visible=0;excluded=collections.Counter();coverage=0
    for s,e,g,kind,script,vis in items:
        coverage+=e-s
        if not vis:excluded[kind]+=len(g.encode('utf-8'));continue
        visible+=1;script_counts[script if kind=='Lexical' else kind]+=1
        label=kind;strict=kind;liberal=kind
        if kind=='Lexical':
            while j<len(spans) and spans[j]['end']<=s:j+=1
            sp=spans[j] if j<len(spans) and spans[j]['start']<=s and spans[j]['end']>=e else None
            label=sp['label'] if sp else 'Uncertain';strict='Uncertain';liberal='Uncertain'
            if sp and sp['consistent'] and sp['letters']>=2:
                if sp['score']>=.7 and sp['margin']>=.2:strict=sp['candidate']
                if sp['score']>=.3 and sp['margin']>=.05:liberal=sp['candidate']
        lang_counts[label]+=1;strict_counts[strict]+=1;liberal_counts[liberal]+=1;byte_counts[label]+=len(g.encode('utf-8'))
    assert coverage==len(text)
    assert sum(lang_counts.values())==sum(script_counts.values())==visible
    assert sum(byte_counts.values())+sum(excluded.values())==len(text.encode('utf-8'))
    return dict(codepoints=len(text),utf8_bytes=len(text.encode('utf-8')),graphemes=len(items),visible_graphemes=visible,whitespace_graphemes=total['Whitespace'],format_control_graphemes=total['Format/control'],language_counts=dict(lang_counts),script_counts=dict(script_counts),language_bytes=dict(byte_counts),excluded_bytes=dict(excluded),strict_counts=dict(strict_counts),liberal_counts=dict(liberal_counts),span_count=len(spans),spans=spans)

def document_task(job):
    kind,ds,model,src,outdir=job;src=Path(src);outdir=Path(outdir)
    outpath=outdir/'composition-shards'/f'{ds}-{model}.jsonl.gz';outpath.parent.mkdir(exist_ok=True,parents=True)
    if kind=='NL':
        records=[json.loads(l) for l in src.open() if l.strip()]
    else:records=json.loads(src.read_text())['records']
    t=time.time();n=0
    with gzip.open(str(outpath)+'.partial','wt',encoding='utf-8') as f:
        for index,r in enumerate(records,1):
            if kind=='BT' and (r.get('status')!='ok' or not r.get('bt','').strip()):continue
            text=r['nl' if kind=='NL' else 'bt'];result=analyze_text(text)
            row=dict(dataset=ds,model=model,kind=kind,id=r['id'],index=index,text_sha256=hashlib.sha256(text.encode()).hexdigest(),**result)
            f.write(json.dumps(row,ensure_ascii=False)+'\n');n+=1
            if n%25==0:print(f'PROGRESS {ds}/{model}: {n}/{len(records)} ({time.time()-t:.0f}s)',flush=True)
    os.replace(str(outpath)+'.partial',outpath)
    return dict(dataset=ds,model=model,n=n,seconds=time.time()-t,file=outpath.name)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=12);p.add_argument('--check',action='store_true');a=p.parse_args()
    deps=a.out/'dependencies';initialize(deps)
    if a.check:
        tests=['The patient improved after treatment. 患者治疗后康复。 日本語の文章です。 🚀📉 α=2','CMP: Paper#2 @xcite stats vacua string/M & eff SUGRA.','GDP↑3%; 中国增长、日本は減少。','今日は晴れです。今天气温很高。','👨‍👩‍👧‍👦 👍🏽 1️⃣ e\u0301 \u200b']
        for t in tests:
            r=analyze_text(t);print(json.dumps({'text':t,**r},ensure_ascii=False),flush=True)
        ds='cnn-dailymail';src=a.root/'outputs/nature-output/generation-pilot-20260910-default-v2/generations'/f'{ds}-Gemini-3.8-Flash.json';r=json.loads(src.read_text())['records'][0]
        t=time.time();res=analyze_text(r['bt']);print('REAL_DOC',len(r['bt']),time.time()-t,json.dumps({k:v for k,v in res.items() if k!='spans'},ensure_ascii=False),flush=True)
        return
    audit=json.loads((a.out/'final-manifest.json').read_text());assert audit['audit_pass']
    for f in audit['files']:
        src=Path(f['path']);assert src.stat().st_size==f['bytes'] and src.stat().st_mtime_ns==f['mtime_ns'],'Canonical source changed after audit'
    gen=a.root/'outputs/nature-output/generation-pilot-20260910-default-v2/generations';samples=a.root/'outputs/nature-output/samples/long-above-mean-200-seed20260910-v1';jobs=[]
    for ds in DATASETS:
        jobs.append(('NL',ds,'Original',str(samples/ds/'samples.jsonl'),str(a.out)))
        for m in MODELS:
            actual=('DeepSeek-V4-Pro-0813' if ds=='locomo' else 'DeepSeek-V4.1-Flash') if m=='DeepSeek' else m
            jobs.append(('BT',ds,m,str(gen/f'{ds}-{actual}.json'),str(a.out)))
    # Completed shards are reusable only under identical source and script snapshots.
    protocol=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),audit_manifest_sha256=hashlib.sha256((a.out/'final-manifest.json').read_bytes()).hexdigest(),lingua_version=importlib.metadata.version('lingua-language-detector'),unicode_version=ud.unidata_version,regex_version=regex.__version__,emoji_version=emoji.__version__,languages=75,threshold=dict(min_score=.5,min_margin=.1,min_letters=2),strict_threshold=dict(min_score=.7,min_margin=.2),liberal_threshold=dict(min_score=.3,min_margin=.05),aggregation='Per-document visible-grapheme shares; dataset means; eight datasets equal weighted',complete_text=True,perfect_identification_claim=False,denominator='All non-whitespace visible extended grapheme clusters; formatting controls separate; byte ledger covers all input bytes',segmentation='Unicode extended grapheme clusters; lexical script-family runs split at punctuation or newlines and maximum 600 codepoints at whitespace if possible; CJK Han/Kana grouped within a clause; no text discarded',notes='Language estimates are automatic, uncalibrated on BT. Ambiguous abbreviations, shared-script words and code may be misclassified. No human gold labels. Scores and threshold sensitivity are retained; no semantic fidelity claims.')
    pp=a.out/'b-protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol,'Protocol changed: do not mix cached shards'
    else:pp.write_text(json.dumps(protocol,indent=2))
    pending=[j for j in jobs if not (a.out/'composition-shards'/f'{j[1]}-{j[2]}.jsonl.gz').exists()]
    print(f'BEGIN {len(pending)} dataset/model jobs, workers={a.workers}',flush=True)
    # Spawn keeps Rust/native runtime state out of inherited process pools.
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(deps),)) as pool:
        futures=[pool.submit(document_task,j) for j in pending]
        for f in as_completed(futures): print('DONE',json.dumps(f.result()),flush=True)
    print('COMPOSITION_COMPLETE',flush=True)

if __name__=='__main__':main()
