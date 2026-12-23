"""Offline contextual language and expression-class estimates on complete saved BT.

Exploratory, not independently validated language ground truth. Abstention is
retained outside the requested language/category display, never redistributed.
"""
import argparse,collections,csv,functools,gzip,hashlib,json,multiprocessing as mp,re,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from analyze_nature_ab import DATASETS,MODELS,write_csv,sha

def init(out):
    global regex,ud,info,LD,FT,names
    sys.path.insert(0,str(Path(out)/'dependencies'))
    import regex,unicodedataplus as ud,emoji,fasttext
    from lingua import LanguageDetectorBuilder,Language
    import analyze_nature_composition as base
    base.regex,base.ud,base.emoji=regex,ud,emoji;info=base.grapheme_info
    LD=LanguageDetectorBuilder.from_all_languages().build()
    FT=fasttext.load_model(str(Path(out)/'lid-models/lid.176.bin'))
    names={l.iso_code_639_1.name.lower():l.name.title().replace('_',' ') for l in Language.all()}
    names.update({'zh':'Chinese','ja':'Japanese','en':'English','no':'Norwegian'})

SCRIPT_LANGUAGES={'CJK':{'Chinese','Japanese'},'Cyrillic':{'Russian','Ukrainian','Belarusian','Bulgarian','Macedonian','Serbian','Kazakh','Mongolian','Bosnian'},
    'Greek':{'Greek'},'Arabic':{'Arabic','Persian','Urdu'},'Devanagari':{'Hindi','Marathi'},'Hangul':{'Korean'},'Bengali':{'Bengali'},
    'Hebrew':{'Hebrew'},'Georgian':{'Georgian'},'Thai':{'Thai'},'Tamil':{'Tamil'},'Telugu':{'Telugu'},'Gujarati':{'Gujarati'},'Gurmukhi':{'Punjabi'}}
NONLATIN={x for v in SCRIPT_LANGUAGES.values() for x in v}-{'Serbian','Bosnian'}

def compatible(lang,family):
    if family=='Latin':return lang not in NONLATIN and not lang.startswith('Language [')
    return lang in SCRIPT_LANGUAGES.get(family,set())

@functools.lru_cache(maxsize=70000)
def predict(text):
    vals=LD.compute_language_confidence_values(text)
    if vals:
        top=vals[0];ll=top.language.name.title().replace('_',' ');ls=top.value;lm=ls-(vals[1].value if len(vals)>1 else 0)
    else:ll='Unassigned';ls=lm=0.
    fv=FT.f.predict(text.replace('\n',' ')+'\n',2,0.,'strict')
    if fv:
        fs,fl=fv[0];code=fl.replace('__label__','');fl=names.get(code,'Language ['+code+']');fm=fs-(fv[1][0] if len(fv)>1 else 0)
    else:fl='Unassigned';fs=fm=0.
    return dict(lingua_label=ll,lingua_score=ls,lingua_margin=lm,fasttext_label=fl,fasttext_score=fs,fasttext_margin=fm)

def choose(pred,family,letters,words):
    lab=pred['lingua_label']
    enough=(letters>=12 and words>=3) if family=='Latin' else letters>=2
    # A fixed high Lingua score rejects ordinary English even with clear rank
    # separation among many Latin-script models. Use within-detector relative gaps.
    if family=='Latin':
        confident=pred['lingua_score']>=.10 and pred['lingua_margin']/max(pred['lingua_score'],1e-12)>=.50 and pred['fasttext_score']>=.25 and pred['fasttext_margin']/max(pred['fasttext_score'],1e-12)>=.65
    else:
        confident=pred['lingua_score']>=.85 and pred['lingua_margin']>=.15 and pred['fasttext_score']>=.60 and pred['fasttext_margin']>=.20
    if enough and compatible(lab,family) and lab==pred['fasttext_label'] and confident:
        return lab
    return 'Unassigned'

def protection(text):
    # Earlier classes have priority; markers inside code are not counted twice.
    masks=bytearray(len(text));kinds={1:'Code',2:'Math expressions',3:'Dataset placeholders',4:'URLs',5:'Letter symbols'}
    def mark(start,end,k):
        for i in range(start,end):
            if masks[i]==0:masks[i]=k
    code_tags={'python','py','javascript','js','typescript','ts','java','c','cpp','c++','csharp','cs','go','rust','ruby','php','bash','sh','shell','sql','json','jsonl','yaml','yml','xml','html','css','toml','r','julia','matlab','pseudocode'}
    for m in re.finditer(r'(?m)^\s*(`{3,}|~{3,})([^\n]*)\n([\s\S]*?)^\s*\1\s*$',text):
        tag=m.group(2).strip().lower().split(' ')[0];body=m.group(3)
        if tag in code_tags:mark(m.start(),m.end(),1)
        elif tag in {'latex','tex','math'}:mark(m.start(),m.end(),2)
        elif not tag:
            lines=[s for s in body.splitlines() if s.strip()]
            hits=sum(bool(re.search(r'^\s*(def |class |import |from .* import |function |const |let |SELECT |return |[{}\[\]])|\w+\s*[:=]\s*[\[\{]',s)) for s in lines)
            if hits>=2 and hits>=len(lines)*.4:mark(m.start(),m.end(),1)
    for m in re.finditer(r'(?<!`)`(?!`)[^`\n]+`(?!`)',text):mark(m.start(),m.end(),1)
    for pattern in [r'\$\$[\s\S]*?\$\$',r'\\\[[\s\S]*?\\\]',r'\\\([\s\S]*?\\\)']:
        for m in re.finditer(pattern,text):mark(m.start(),m.end(),2)
    for m in re.finditer(r'(?<![\\$])\$(?!\$)([^$\n]+)(?<!\s)\$(?!\$)',text):
        body=m.group(1)
        if re.search(r'[\\_^=<>]|[α-ωΑ-Ω]',body) or re.fullmatch(r'\s*[A-Za-z]\s*',body):mark(m.start(),m.end(),2)
    for m in re.finditer(r'@?(?:xmath|xcite|xref)\d*\b',text):mark(m.start(),m.end(),3)
    for m in re.finditer(r'https?://[^\s<>]+|www\.[^\s<>]+',text):mark(m.start(),m.end(),4)
    # Conservative identifier guard: underscores and explicit LaTeX commands.
    for m in re.finditer(r'\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b|\\[A-Za-z]+\b',text):mark(m.start(),m.end(),1)
    for m in regex.finditer(r'(?<!\p{L})[B-HJ-Zb-hj-z](?!\p{L})|(?<!\p{Greek})\p{Greek}{1,2}(?!\p{Greek})',text):mark(m.start(),m.end(),5)
    return masks,kinds

def bounded(start,end,text):
    while start<end:
        stop=min(start+600,end)
        if stop<end:
            boundary=text.rfind(' ',start+250,stop)
            if boundary>start:stop=boundary
        yield start,stop
        start=stop

def analyze(text,nl):
    mask,protected_names=protection(text);items=[];ranges=[];run_start=run_end=None;run_family=None
    masked=''.join(' ' if mask[i] else c for i,c in enumerate(text))
    def flush():
        nonlocal run_start,run_end,run_family
        if run_start is not None:ranges.append((run_start,run_end,run_family))
        run_start=run_end=run_family=None
    for m in regex.finditer(r'\X',text):
        g=m.group();kind,script,visible=info(g);pk=mask[m.start()] if m.start()<len(mask) else 0
        if kind=='Lexical' and not pk:
            fam='CJK' if script in ['Han','Hiragana','Katakana'] else script
            if run_start is None:run_start=m.start();run_end=m.end();run_family=fam
            elif fam==run_family:run_end=m.end()
            else:flush();run_start=m.start();run_end=m.end();run_family=fam
        elif '\n' in g or '\r' in g or g in ['。','！','？']:flush()
        # Numbers and punctuation retain the local textual context until a line/script boundary.
        items.append((m.start(),m.end(),g,kind,script,visible,pk))
    flush();spans=[]
    for start,end,fam in ranges:
        for s,e in bounded(start,end,text):
            frag=masked[s:e];letters=sum(c.isalpha() for c in frag);words=len(regex.findall(r'\p{L}[\p{L}\p{M}]*',frag))
            parent=predict(frag);parent_label=choose(parent,fam,letters,words)
            parts=LD.detect_multiple_languages_of(frag) if fam=='Latin' and letters>=25 else []
            pieces=[(s+p.start_index,s+p.end_index) for p in parts] if parts else [(s,e)]
            for ps,pe in pieces:
                piece=masked[ps:pe];n=sum(c.isalpha() for c in piece);nw=len(regex.findall(r'\p{L}[\p{L}\p{M}]*',piece));pred=predict(piece);label=choose(pred,fam,n,nw);method='dual_local' if label!='Unassigned' else 'abstain'
                if label=='Unassigned' and parent_label!='Unassigned' and parent['lingua_margin']/max(parent['lingua_score'],1e-12)>=.75 and parent['fasttext_score']>=.80 and words>=5:
                    # Parent context may resolve short local pieces only if neither detector
                    # offers strong evidence for a different compatible language.
                    conflicts=(pred['lingua_label']!=parent_label and pred['lingua_margin']/max(pred['lingua_score'],1e-12)>=.75 and compatible(pred['lingua_label'],fam)) or (pred['fasttext_label']!=parent_label and pred['fasttext_score']>=.8 and compatible(pred['fasttext_label'],fam))
                    if not conflicts:label=parent_label;method='supported_parent_context'
                spans.append(dict(start=ps,end=pe,label=label,method=method,family=fam,letters=n,words=nw,parent_start=s,parent_end=e,parent_label=parent_label,**pred))
    spans.sort(key=lambda sp:sp['start']);counts=collections.Counter();bytecounts=collections.Counter();excluded=collections.Counter();j=0;coverage=0;visible_count=0
    for s,e,g,kind,script,visible,pk in items:
        coverage+=len(g);nb=len(g.encode())
        if not visible:excluded[kind]+=nb;continue
        visible_count+=1
        if pk:label=protected_names[pk]
        elif kind=='Lexical':
            while j<len(spans) and spans[j]['end']<=s:j+=1
            sp=spans[j] if j<len(spans) and spans[j]['start']<=s<spans[j]['end'] else None
            if sp and sp['end']<e and not all(ud.category(c).startswith('M') for c in text[sp['end']:e]):sp=None
            label=sp['label'] if sp else 'Unassigned'
        elif kind=='Other symbols':
            cs={ud.category(c) for c in g};label='Currency symbols' if 'Sc' in cs else ('Modifier symbols' if 'Sk' in cs else 'Unicode symbols (So)')
        else:label=kind
        counts[label]+=1;bytecounts[label]+=nb
    assert coverage==len(text)
    assert sum(counts.values())==visible_count
    assert sum(bytecounts.values())+sum(excluded.values())==len(text.encode())
    return dict(visible_graphemes=visible_count,codepoints=len(text),utf8_bytes=len(text.encode()),counts=dict(counts),bytes=dict(bytecounts),excluded_bytes=dict(excluded),spans=spans)

def task(job):
    ds,model,root,out=job;root=Path(root);out=Path(out);dest=out/'language-composition-context-v1/shards'/f'{ds}-{model}.jsonl.gz'
    if dest.exists():return dest.name
    actual=('DeepSeek-V4-Pro-0813' if ds=='locomo' else 'DeepSeek-V4.1-Flash') if model=='DeepSeek' else model
    source=root/'outputs/nature-output/generation-pilot-20260910-default-v2/generations'/f'{ds}-{actual}.json'
    records=json.loads(source.read_text())['records'];n=0;t=time.time()
    with gzip.open(str(dest)+'.partial','wt') as f:
        for index,r in enumerate(records,1):
            if r.get('status')!='ok':continue
            result=analyze(r['bt'],r['nl']);row=dict(dataset=ds,model=model,id=r['id'],index=index,text_sha256=hashlib.sha256(r['bt'].encode()).hexdigest(),**result)
            f.write(json.dumps(row,ensure_ascii=False)+'\n');n+=1
            if n%25==0:print('PROGRESS',ds,model,n,'seconds',round(time.time()-t),flush=True)
    Path(str(dest)+'.partial').replace(dest);return dest.name

def summarize(out):
    dest=out/'language-composition-context-v1';docs=[]
    for path in sorted((dest/'shards').glob('*.gz')):
        with gzip.open(path,'rt') as f:
            for line in f:
                r=json.loads(line);r.pop('spans');docs.append(r)
    assert len(docs)==8718
    categories=sorted({c for r in docs for c in r['counts']});detail=[];summary=[];coverage=[]
    for ds in DATASETS:
        permodel=[]
        for model in MODELS:
            rr=[r for r in docs if r['dataset']==ds and r['model']==model];means={c:sum(r['counts'].get(c,0)/r['visible_graphemes'] for r in rr)/len(rr) for c in categories};permodel.append((len(rr),means))
            assert abs(sum(means.values())-1)<1e-10
            detail.append(dict(dataset=ds,model=model,n=len(rr),**means))
            coverage.append(dict(dataset=ds,model=model,n=len(rr),assigned_share=1-means.get('Unassigned',0),unassigned_share=means.get('Unassigned',0)))
        means={c:sum(row[c] for _,row in permodel)/6 for c in categories}
        summary.append(dict(dataset=ds,n=sum(n for n,_ in permodel),**means));coverage.append(dict(dataset=ds,model='Equal-model mean',n=sum(n for n,_ in permodel),assigned_share=1-means.get('Unassigned',0),unassigned_share=means.get('Unassigned',0)))
    write_csv(dest/'per-document.csv',[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v for k,v in r.items()} for r in docs])
    write_csv(dest/'dataset-model-shares.csv',detail);write_csv(dest/'dataset-shares.csv',summary);write_csv(dest/'assignment-coverage.csv',coverage)
    print('COMPLETE',len(docs),'outputs;',len(categories),'categories including abstention',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=16);p.add_argument('--check',action='store_true');p.add_argument('--summarize-only',action='store_true');a=p.parse_args()
    dest=a.out/'language-composition-context-v1';(dest/'shards').mkdir(exist_ok=True,parents=True)
    if a.summarize_only:summarize(a.out);return
    if a.check:
        init(a.out)
        examples=['The table describes the result @xmath12 with variable B and 10k observations.','Nur stufenweise Druckregelung liefert statische Grenzwerte.','Data were excluded بسبب poor exchange and statistical errors.','今天模型生成了压缩后的表达。これは日本語の文章です。','```python\nx = 2\nprint(x)\n```\nThe result is good. 😊 $x^2=4$']
        for text in examples:
            t=time.time();r=analyze(text,'');print(json.dumps(dict(text=text,counts=r['counts'],spans=r['spans'],seconds=time.time()-t),ensure_ascii=False),flush=True)
        return
    protocol=dict(method='Contextual dual-detector language estimates with explicit syntax masks and abstention.',classification='Line- and script-family contexts up to 600 codepoints. CJK sentence-ending punctuation separates adjacent Chinese/Japanese sentences. Protected syntax is replaced by equal-length spaces only for classifier input, preserving original count offsets and surrounding textual context. Lingua mixed-language subdivision within Latin contexts. Both detectors must agree and be script-compatible. Short ambiguous subdivisions may inherit strong parent context only without a strong compatible competing label.',thresholds=dict(latin_lingua_score=.10,latin_lingua_relative_gap=.50,latin_fasttext_score=.25,latin_fasttext_relative_gap=.65,nonlatin_lingua_score=.85,nonlatin_lingua_margin=.15,nonlatin_fasttext_score=.60,nonlatin_fasttext_margin=.20,latin_min_letters=12,latin_min_words=3,nonlatin_min_letters=2,parent_lingua_relative_gap=.75,parent_fasttext=.80,parent_min_words=5),
        categories='Natural-language names; Code; Math expressions; Dataset placeholders; URLs; Letter symbols; Numbers; Punctuation; Math symbols; Currency symbols; Modifier symbols; Unicode symbols (So); Emoji. Unassigned retained in coverage table, never redistributed.',
        priority='Recognized code fences and inline code, mathematical markup, dataset placeholders, URLs, identifiers/LaTeX commands, standalone letter symbols; remaining Emoji, Unicode categories, contextual language.',
        scope='All saved successful BT outputs. Exact text counts, not token counts or bytes.',aggregation='Per-document non-whitespace visible-grapheme shares; dataset/model means; six models equally weighted for dataset summaries.',
        limitations='Unvalidated automatic estimates. Thresholds are methodological choices, not calibrated correctness probabilities. No independent human gold labels; code/math masks and language boundaries can err. Romanization and short shared forms can be missed. Proper-name and quotation roles are not automatically resolved; accepted foreign-language quotations count as that language. No claim of intrinsic language preference or semantic losslessness.',
        paid_api_calls=0,source_generation_unchanged=True,script_sha256=sha(Path(__file__)))
    pp=dest/'protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol,'Do not mix different protocols'
    else:pp.write_text(json.dumps(protocol,indent=2))
    jobs=[(ds,m,str(a.root),str(a.out)) for ds in DATASETS for m in MODELS]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),initializer=init,initargs=(str(a.out),)) as pool:
        for i,f in enumerate(as_completed([pool.submit(task,j) for j in jobs]),1):print('DONE',i,'/48',f.result(),flush=True)
    summarize(a.out)

if __name__=='__main__':main()
