"""Record the two manually confirmed symbol loops at their existing immutable token cutoffs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tokenizers import Tokenizer
from generate_full_concept_responses import read_jsonl, write_jsonl
from score_first_token_script_probability import PROMPT

BRANCH = 'multilingual'; TOKENS = 700055552; CUTOFF = 29146
REVIEWED = {'U+1F48B','U+1F307'}


def evidence(ids, tokenizer):
    text = tokenizer.decode(ids,skip_special_tokens=True)
    letters = [c for c in text if not c.isspace()]
    quotes = sum(c in "'\"‘’“”`" for c in letters)
    return {'tokens':len(ids),'distinct_token_ids':len(set(ids)),
            'nonspace_characters':len(letters),'quote_characters':quotes,
            'quote_share_nonspace':quotes/len(letters),
            'most_frequent_token_ids':[[i,n] for i,n in Counter(ids).most_common(8)],
            'distinct_token_bigrams':len(set(zip(ids,ids[1:]))),
            'exact_token_period_le_128':next((i for i in range(1,129) if ids[:-i]==ids[i:]),None)}


def finalize(out, tokenizer_path):
    name=f'{BRANCH}-{TOKENS:09d}.jsonl.gz'; p=out/'progress'/name; t=Tokenizer.from_file(str(tokenizer_path)); rows=read_jsonl(p)
    assert len(rows)==len(set(r['concept_id'] for r in rows))==1378
    assert {r['concept_id'] for r in rows if not r['stopped_eos']}==REVIEWED
    reviewed=[]
    for r in rows:
        ids=r['generated_token_ids'];r['n_prompt_tokens']=len(t.encode(PROMPT.format(meaning=r['english_label'])).ids)
        if r['concept_id'] in REVIEWED:
            assert len(ids)==r['n_tokens']==CUTOFF and 2 not in ids and not r['stopped_eos']
            assert r['generated_text']==t.decode(ids,skip_special_tokens=True)
            r['stop_reason']='repetition';last=evidence(ids[-1536:],t)
            blocks=[evidence(ids[i:i+512],t) for i in range(len(ids)-1536,len(ids),512)]
            assert all(b['distinct_token_ids']<=7 and b['quote_share_nonspace']>=0.98 for b in blocks)
            reviewed.append({k:r[k] for k in ('branch','additional_tokens','concept_id','english_label','n_tokens','stopped_eos','stop_reason')}|{'last_1536_tokens':last,'last_three_512_token_blocks_oldest_first':blocks,'decoded_tail_180_characters':r['generated_text'][-180:]})
        else:
            assert r['stopped_eos'] and ids[-1]==2 and 2 not in ids[:-1]
            r['stop_reason']='eos'
    registry={'rule':'Two manually reviewed responses were stopped at their frozen checkpoint because the last three consecutive 512-token blocks repeatedly emitted quote/whitespace combinations. There is no universal length cutoff. Low coherence, long output or recurring delimiters among varying words were not used as stopping criteria. No tokens were added or discarded.','rows':reviewed}
    tmp=out/'.repetition-stops.json.tmp';tmp.write_text(json.dumps(registry,ensure_ascii=False,indent=2));os.replace(tmp,out/'repetition-stops.json');write_jsonl(p,rows);write_jsonl(out/name,rows)
    print(json.dumps([(r['concept_id'],r['n_tokens'],r['last_1536_tokens']['quote_share_nonspace']) for r in reviewed]))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--tokenizer',type=Path,required=True);x=a.parse_args();finalize(x.out,x.tokenizer)
