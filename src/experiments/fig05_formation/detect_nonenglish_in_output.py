"""Score evidence of non-English writing in the complete saved text of sampled model outputs."""
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import fasttext
import regex
import unicodedataplus as ud
from lingua import LanguageDetectorBuilder
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[3]
SIBLING = ROOT / 'build/workspace'
sys.path.insert(0, str(ROOT / 'src/experiments/shared'))
import analyze_nature_context_languages as previous
previous.regex = regex

TOKENIZER_SHA = '1532db41e9636bb55e40ba647576535e9ba30f2292fc990a7eb3c80946ceec89'
WORD = regex.compile(r"\p{L}[\p{L}\p{M}]*(?:['’][\p{L}\p{M}]+)*")
BLOCK = regex.compile(r'\p{L}[\p{L}\p{M}]*')
EXTRA_MASK = regex.compile(
    r'```[^\n]*[\s\S]*?(?:```|\Z)|'
    r'\b[\w.+-]+@[\w.-]+\.[\p{L}]{2,}\b|'
    r'https?://\S+|www\.\S+|<[/!?]?[a-zA-Z][^>\n]*>|'
    r'(?m:^\s*(?:def|class|import|from\s+\S+\s+import|const|let|function)\s+[^\n]{1,240}(?:$|\n))|'
    r'\b[\p{Latin}]+(?:_[\p{Latin}\d]+)+\b',
    regex.IGNORECASE)
SEGMENT_BREAK = regex.compile(r'[\n\r。！？!?;:,.|/\[\]{}�]')
CJK = {'Han', 'Hiragana', 'Katakana'}
EAST_LANGS = {'zh', 'ja', 'yue', 'wuu', 'lzh', 'ko'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family(char):
    value = ud.script(char)
    return 'CJK' if value in CJK else value


def nonspace_quality(s):
    letters = [c for c in s.casefold() if c.isalpha()]
    return bool(letters) and (len(letters) <= 2 or len(set(letters)) > 1)


def lexical_runs(text):
    masks = previous.protection(text)[0]
    for m in EXTRA_MASK.finditer(text):
        masks[m.start():m.end()] = bytes([1]) * (m.end()-m.start())
    for m in regex.finditer(r'[\p{Extended_Pictographic}\p{Regional_Indicator}\u20e3]',text):
        masks[m.start():m.end()] = bytes([1]) * (m.end()-m.start())
    masked = ''.join(' ' if flag else c for flag, c in zip(masks, text))
    groups=[]; current=[]; current_family=None; last_end=0
    for match in BLOCK.finditer(masked):
        # Words written in different scripts may touch without whitespace.
        start=match.start()
        for index in range(match.start()+1,match.end()+1):
            if index < match.end() and (not masked[index].isalpha() or
                                         family(masked[index]) == family(masked[start])):
                continue
            this_family=family(masked[start])
            gap=masked[last_end:start]
            if current and (this_family != current_family or SEGMENT_BREAK.search(gap)
                            or any(masks[last_end:start]) or len(gap)>7):
                groups.append((current_family,current)); current=[]
            current_family=this_family
            current.append((start,index));last_end=index;start=index
    if current:groups.append((current_family,current))
    return masked,groups


class Detector:
    def __init__(self, ft_path, english_words, cldr, ref):
        self.ft = fasttext.load_model(str(ft_path))
        self.lingua = LanguageDetectorBuilder.from_all_languages().build()
        self.en_words = set(english_words.read_text().casefold().splitlines())
        self.by_lang = {}
        self.han_counts = Counter()
        for source in sorted(ref.glob('*.jsonl')):
            if source.stem in {'math_en','en'}:continue
            words = Counter()
            for row in map(json.loads,source.read_text().splitlines()):
                assert row['lid'][0] == source.stem
                words.update(w.casefold() for w in WORD.findall(row['text']))
                if source.stem in {'zh','ja'}:
                    self.han_counts.update(regex.findall(r'\p{Han}', row['text']))
            self.by_lang[source.stem] = words
        assert 'zh' in self.by_lang and 'fr' in self.by_lang
        self.east_terms=set()
        for language in ['zh','ja','ko']:
            for elem in ElementTree.parse(cldr/f'{language}.xml').iter('annotation'):
                for term in (elem.text or '').split('|'):
                    value=term.strip()
                    if value and all(c.isalpha() for c in value):
                        self.east_terms.add(value)
        # Common particles, functional words and lexical single characters. For lone Han
        # the standardized lexical list above distinguishes evidence from arbitrary glyphs.
        self.east_terms.update({'的','在','我','你','他','她','是','不','人','水','山','日','月','猫','犬','和'})

    @lru_cache(maxsize=100000)
    def fast(self, s):
        result = self.ft.f.predict(s.replace('\n',' ')+'\n', 2, 0.0, 'strict')
        if not result:return '',0.,0.
        p,l=result[0]
        return l.replace('__label__',''),float(p),float(p - (result[1][0] if len(result)>1 else 0))

    @lru_cache(maxsize=10000)
    def second(self,s):
        vals=self.lingua.compute_language_confidence_values(s)
        if not vals:return '',0.,0.
        best=vals[0]
        return best.language.iso_code_639_1.name.lower(),best.value,(best.value-(vals[1].value if len(vals)>1 else 0))

    def latin(self, masked, places):
        # Candidate windows across words catch sentence-internal switches even when
        # the English surroundings dominate the whole line's language prediction.
        spans = [(0,len(places))]
        for n in (5,3,1):
            if len(places)>n:spans.extend((j,j+n) for j in range(len(places)-n+1))
        for first, end in spans:
            coords=places[first:end]
            words=[masked[a:b] for a,b in coords]; s=' '.join(words)
            if any(len(w)>45 for w in words):continue
            unknown=[w for w in words if w.casefold() not in self.en_words]
            if not unknown:continue
            all_caps=all(w.istitle() or w.isupper() for w in words)
            if len(set(''.join(words).lower()))<3:continue
            single=len(words)==1
            if single:
                if len(words[0])<5 or not words[0].islower():continue
            elif len(''.join(words))<8 or len(set(w.casefold() for w in words))<2:continue
            lang,p,margin=self.fast(s)
            if lang=='en' or p < (.93 if single else .70) or margin < .55:continue
            # Ensure a putative foreign fragment contains an independently attested word,
            # not a misspelling that two character n-gram systems both misidentify.
            if lang in self.by_lang:
                counts=self.by_lang[lang]
                if all_caps and not (len(unknown)>=2 and all(counts[w.casefold()]>=5 for w in unknown)):continue
                supported=any(counts[w.casefold()] >= (3 if single else 1) and len(w)>=3 for w in unknown)
                if not supported:
                    # A real-language phrase can include words shared with the English
                    # dictionary, but one shared context word cannot corroborate a typo.
                    if single or len(words)<3 or sum(counts[w.casefold()]>=2 for w in words)<3:continue
            elif single or all_caps or len(words)<3 or len(unknown)<2:continue
            if single and words[0] in {'https','html','www'}:continue
            other,p2,m2=self.second(s)
            if other!=lang or p2<(.30 if single else .13) or m2/p2<(.50 if single else .38):continue
            return dict(family='Latin',language=lang,start=coords[0][0],end=coords[-1][1],
                        span=masked[coords[0][0]:coords[-1][1]],rule='dual-language-identification',
                        fasttext=round(p,4),lingua=round(p2,4))

    def other(self, masked, fam, places):
        a,b=places[0][0],places[-1][1]
        s=masked[a:b]; letters=''.join(c for c in s if c.isalpha())
        if not nonspace_quality(letters):return
        if fam=='CJK' and len(letters)==1 and self.han_counts[letters]>=2:
            return dict(family=fam,language='',start=a,end=b,span=s,rule='attested-single-Han-character')
        if fam in ('Common','Inherited','Unknown','Braille'):return
        if fam in ('CJK','Hangul') and any(masked[start:end] in self.east_terms for start,end in places):
            return dict(family=fam,language='',start=a,end=b,span=s,rule='attested-East-Asian-word')
        if len(letters)<(2 if fam in ('CJK','Hangul') else 3):return
        lang,p,_=self.fast(s)
        # One letter or subword in an unrelated writing system is weak evidence in a noisy
        # early model. Contextual identification or an attested lexical form is required.
        if fam=='CJK' and lang in EAST_LANGS and p>=.50:
            rule='CJK-script-and-context'
        elif fam=='Hangul' and lang=='ko' and p>=.50:
            rule='Hangul-script-and-context'
        else:
            if lang=='en' or p<.65:return
            # Greek near arithmetic operators is typically notation. A short isolated
            # group is ambiguous unless both models recognize it as an actual Greek word.
            if fam=='Greek' and regex.search(r'[=≈<>+×±∑^_*/]',masked[max(0,a-3):min(len(masked),b+3)]):
                return
            if fam=='Greek' and (len(letters)<4 or self.second(s)[0]!='el'):return
            rule='non-Latin-script-and-context'
        return dict(family=fam,language=lang,start=a,end=b,span=s,rule=rule,fasttext=round(p,4))

    @lru_cache(maxsize=2000)
    def classify(self, text):
        masked,runs=lexical_runs(text)
        letters=sum(b-a for _,places in runs for a,b in places)
        matches=[]; found=set()
        for fam,places in runs:
            kind='latin' if fam=='Latin' else 'nonlatin'
            if kind in found:continue
            evidence=self.latin(masked,places) if fam=='Latin' else self.other(masked,fam,places)
            if evidence:
                matches.append(evidence);found.add(kind)
                if len(found)==2:break
        return matches,letters


def json_text(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))


def classify_shard(src,dest,tok,detector):
    rows=[]
    ids=set()
    with gzip.open(src,'rt') as f:
        for record in map(json.loads,f):
            assert record['concept_id'] not in ids; ids.add(record['concept_id'])
            row={k:record[k] for k in ['branch','additional_tokens','concept_id']}
            text=record['generated_text']
            if 'generated_token_ids' in record:
                assert tok.decode(record['generated_token_ids'],skip_special_tokens=True)==text
            ev,letters=detector.classify(text)
            row['n_tokens']=record.get('n_tokens', len(record.get('generated_token_ids',[])))
            row['stopped_eos']=int(record['stopped_eos'])
            row['detected_nonenglish']=int(bool(ev))
            row['evidence_json']=json_text(ev)
            row['letter_count']=letters
            rows.append(row)
    assert len(rows)==1378
    tmp=dest.with_suffix('.tmp')
    with gzip.open(tmp,'wt') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(dest)


def summarize(dest,expected):
    paths=sorted((dest/'labels').glob('*.csv.gz'))
    assert len(paths)==expected
    summary=[]; rows=[]; first_ids=None
    for path in paths:
        with gzip.open(path,'rt') as f: batch=list(csv.DictReader(f))
        assert len(batch)==1378
        keys={r['concept_id'] for r in batch}
        if first_ids is None:first_ids=keys
        assert keys==first_ids and len(keys)==1378
        rows.extend(batch)
        counts=Counter()
        for r in batch:
            ev=json.loads(r['evidence_json'])
            assert bool(ev)==bool(int(r['detected_nonenglish']))
            latin=any(e['family']=='Latin' for e in ev)
            nonlatin=any(e['family']!='Latin' for e in ev)
            counts['stopped_eos']+=int(r.get('stopped_eos',0));counts['reached_cap']+=1-int(r.get('stopped_eos',0));
            counts['positive']+=bool(ev);counts['latin_only']+=latin and not nonlatin
            counts['nonlatin_only']+=nonlatin and not latin;counts['both']+=latin and nonlatin
            letters=int(r['letter_count']);counts['no_lexical_text']+=letters==0
            counts['short_lexical_text']+=0<letters<3
        summary.append(dict(branch=batch[0]['branch'],additional_tokens=int(batch[0]['additional_tokens']),n_outputs=len(batch),positive=counts.pop('positive'),**counts))
        summary[-1]['percent']=100*summary[-1]['positive']/len(batch)
    with gzip.open(dest/'output-language-evidence.csv.gz','wt') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (dest/'checkpoint-language-rates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(sorted(summary,key=lambda r:(r['additional_tokens'],r['branch'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--english-wordlist',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'results/fig05-formation/nonenglish-in-output')
    parser.add_argument('--input',type=Path,help='Directory containing raw checkpoint JSONL shards; defaults to --out.')
    parser.add_argument('--fasttext',type=Path,default=SIBLING/'outputs/nature-output/analysis-20260914/lid-models/lid.176.bin')
    parser.add_argument('--reference',type=Path,required=True,help='Project prepared/audit directory, 19 languages')
    parser.add_argument('--expect',type=int,default=23)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    assert sha(args.tokenizer)==TOKENIZER_SHA
    tok=Tokenizer.from_file(str(args.tokenizer))
    cldr=SIBLING/'analysis/bt-learning-origin-pilot-20260921/foundation/semantic-alignment/source'
    det=Detector(args.fasttext,args.english_wordlist,cldr,args.reference)
    target=args.out/'labels';target.mkdir(parents=True,exist_ok=True)
    while True:
        sources=sorted(p for p in (args.input or args.out).glob('*.jsonl.gz') if regex.fullmatch(r'(shared|english|multilingual)-\d+\.jsonl\.gz',p.name))
        for src in sources:
            label=target/src.name.replace('.jsonl.gz','.csv.gz')
            if not label.exists():
                classify_shard(src,label,tok,det)
                print('completed',label.name,flush=True)
        if len(sources)==args.expect:
            summarize(args.out,args.expect);break
        if not args.watch:break
        time.sleep(4)
    metadata=dict(script_sha256=sha(Path(__file__)),tokenizer_sha256=TOKENIZER_SHA,fasttext_sha256=sha(args.fasttext),
                  wordlist_sha256=sha(args.english_wordlist),language_reference_sha256={p.name:sha(p) for p in sorted(args.reference.glob('*.jsonl')) if p.stem not in {'en','math_en'}},cldr={lang:sha(cldr/(lang+'.xml')) for lang in ('zh','ja','ko')},
                  existing_protection_sha256=sha(Path(previous.__file__)),
                  packages={x:importlib.metadata.version(x) for x in ('lingua-language-detector','fasttext-wheel','regex','unicodedataplus')},
                  unit='Each generated continuation counts once if evidence occurs anywhere in the complete saved continuation, including all text up to EOS or the original generation limit. Only model-added tokens are decoded; identical prompts across checkpoints. Percent denominator is every output including empty and unassigned.',
                  method='Code, URLs, emoji, mathematical expressions and isolated letter variables masked. Group Unicode letters by script. Accept attested non-Latin CJK/Hangul words, individual Han characters attested at least twice in the tagged Chinese/Japanese audit documents, or a contextual classifier with script evidence. Latin requires local non-English fastText and Lingua agreement, lexical novelty relative to English dictionary and independent word attestation in same-language project audit corpus where available; check entire runs and nested 3- and 5-word windows, with stronger restrictions for single words. Full thresholds in the version-hashed script. The first supporting span for each broad script group is retained; each positive output is counted once.',
                  limitations='Detects evidence of other-language writing and estimates incidence under the chosen decoder. Short shared words, romanization and uncertain foreign text may be missed. Generated names and ungrammatical text can trigger language evidence. Neither semantic correctness nor human-validated labeling is assumed.')
    (args.out/'language-evidence-method.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    main()
