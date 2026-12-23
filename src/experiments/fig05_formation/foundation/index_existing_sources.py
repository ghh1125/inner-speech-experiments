#!/usr/bin/env python3
"""Index existing NL-BT originals for conservative exact-document exclusion."""
import argparse,hashlib,json,unicodedata
from pathlib import Path
from collect_candidates import save,digest

def normalized(s):return unicodedata.normalize('NFC',' '.join(s.split()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    paths=list((a.project/'data/paired').glob('*/*.jsonl'))
    for run in ['generation-pilot-20260910-default-v2','xlsum-zh-ja-luna-20260914']:
        paths+=list((a.project/'outputs/nature-output'/run/'generations').glob('*.json'))
    hashes=set();norms=set();files=[]
    for path in paths:
        if 'controlled-semantics' in str(path):continue
        if path.suffix=='.jsonl':
            with path.open() as f:rows=[json.loads(x) for x in f if x.strip()]
        else:
            content=json.loads(path.read_text());rows=content if isinstance(content,list) else content.get('records',[])
        n=0
        for row in rows:
            text=row.get('source_text') or row.get('nl')
            if isinstance(text,str) and text.strip():hashes.add(digest(text));norms.add(digest(normalized(text)));n+=1
        if n:files.append({'path':str(path),'records':n})
    if not hashes:raise RuntimeError('No existing originals found; cannot claim exclusion checked')
    result={'exact_sha256':sorted(hashes),'normalized_sha256':sorted(norms),'source_files':files,
            'rule':'NFC + collapsed whitespace full-document match. Does not guarantee exclusion of excerpts or semantic duplicates.'}
    save(a.root/'existing-source-exclusions.json',result)
    overlaps=[]
    for path in (a.root/'candidates').glob('*.jsonl'):
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                if r['text_sha256'] in hashes or digest(normalized(r['text'])) in norms:
                    overlaps.append({'candidate_file':str(path),'sha256':r['text_sha256']})
    save(a.root/'existing-source-overlap-audit.json',{'existing_unique_exact':len(hashes),'existing_unique_normalized':len(norms),'candidate_matches':overlaps})
    print(json.dumps({'source_documents':len(hashes),'candidate_matches':len(overlaps)}),flush=True)
    if overlaps:raise RuntimeError('Candidate overlaps require quarantine and tokenizer rebuild')
if __name__=='__main__':main()
