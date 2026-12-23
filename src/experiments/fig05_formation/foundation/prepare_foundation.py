#!/usr/bin/env python3
"""Audit candidate pools, freeze split/tokenizer, create uint32 pilot/validation data."""
import argparse, collections, hashlib, json, os, random, re, sys
from pathlib import Path
from urllib.parse import urlparse
sys.path.insert(0, str(Path(__file__).parent / 'deps'))
import fasttext
import numpy as np
import emoji
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from collect_candidates import LANGS, save, digest, space_guard

MATH = re.compile(r'\\(?:frac|sum|int|sqrt|begin|alpha|beta)\b|\$\$|[∑∫√]|\w\s*[=<>]\s*\w')
FOREIGN_EN = re.compile(r'[\u0370-\u052f\u0590-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')


class Auditor:
    def __init__(self, lid):
        self.model = fasttext.load_model(str(lid))
    def identify(self, text):
        # Native API avoids old Python wrapper's np.array(copy=False) on NumPy 2.
        pairs = self.model.f.predict(text.replace('\n', ' ') + '\n', 1, 0.0, 'strict')
        return pairs[0][1].replace('__label__', ''), float(pairs[0][0])
    def check(self, text, lang, metadata=None, math_context=False):
        if not isinstance(text, str) or not 200 <= len(text) <= 100000:
            return 'length', None
        if '\x00' in text or text.count('\ufffd') > 2:
            return 'encoding', None
        label, p = self.identify(text[:12000])
        # Inspection: FT top-1 was sw for 97/100 source-labelled examples but its
        # confidence was systematically <.8. Require agreement with the source's
        # high-confidence swh label instead of treating low confidence as wrong.
        meta=metadata or {}
        sw_agreement=(lang=='sw' and label=='sw' and meta.get('language')=='swh'
                      and float(meta.get('language_score',0))>=.95)
        if label != lang or (p < .8 and not sw_agreement): return 'language', [label, p]
        # Document head/middle/tail controls, not a guarantee of no code-switching.
        for start in sorted(set([0, max(0,len(text)//2-300), max(0,len(text)-600)])):
            fragment = text[start:start+600]
            l, prob = self.identify(fragment)
            if l != lang and prob >= .8: return 'mixed_segments', [l, prob]
        if lang == 'en' and not math_context and FOREIGN_EN.search(text): return 'future_script', [label,p]
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        if len(lines) > 8 and len(set(lines)) / len(lines) < .5:
            return 'repeated_lines', [label,p]
        return 'accepted', [label,p]


def source_group(row):
    meta = row.get('metadata', {})
    url = meta.get('url') or meta.get('URL') or ''
    host = urlparse(url).hostname if isinstance(url,str) else None
    return 'host:' + host.lower() if host else 'text:' + row['text_sha256']


def split_for(row):
    return 'validation' if int(digest('holdout42:' + source_group(row))[:12],16) % 100 == 0 else 'train'


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    args=p.parse_args(); root=args.root; dest=root/'prepared'; dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists(): raise RuntimeError('Frozen preparation exists; do not overwrite')
    auditor=Auditor(root/'tools/lid.176.bin')
    report={}; global_seen=set(); pools=collections.defaultdict(list)
    auditdir=dest/'audit'; auditdir.mkdir(exist_ok=True)
    for lang in list(LANGS)+['math_en']:
        counts=collections.Counter(); accepted=[]
        with (root/'candidates'/f'{lang}.jsonl').open() as f:
            for line in f:
                row=json.loads(line); text=row['text']; sha=row['text_sha256']
                if digest(text)!=sha: raise RuntimeError('Text hash mismatch')
                if sha in global_seen: counts['duplicate']+=1; continue
                global_seen.add(sha)
                why,lid=auditor.check(text,'en' if lang=='math_en' else lang,
                                     metadata=row.get('metadata'),math_context=lang=='math_en')
                counts[why]+=1
                if why!='accepted': continue
                em=bool(emoji.emoji_list(text)); math=bool(MATH.search(text))
                if em and math: counts['emoji_math_quarantine']+=1;continue
                if lang=='math_en':
                    if em or not math: counts['math_source_without_formula_or_with_emoji']+=1;continue
                    pool='math_en'
                elif em: pool='emoji_'+lang
                elif math: counts['math_in_ordinary_quarantine']+=1;continue
                else: pool=lang
                row.update(pool=pool,split=split_for(row),lid=lid,source_group=source_group(row),
                           quality_status='automated_language_and_structure_filter',train_ready=True)
                pools[pool].append(row); accepted.append(row)
                counts[pool+'_docs']+=1; counts[pool+'_chars']+=len(text)
        report[lang]=dict(counts)
        # Reproducible full-text samples for inspection; not falsely labelled human-reviewed.
        sample=sorted(accepted,key=lambda r:digest('audit42:'+r['text_sha256']))[:100]
        with (auditdir/f'{lang}.jsonl').open('w') as f:
            for row in sample: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        save(dest/'filter_report.json',report)
        print(lang,dict(counts),flush=True)
    # Exact non-overlapping source groups separate fit/train from validation.
    train={k:[r for r in v if r['split']=='train'] for k,v in pools.items()}
    fits={lang:90_000_000//19 for lang in LANGS}; fits['math_en']=5_000_000; fits['emoji']=5_000_000
    train['emoji']=[r for k,v in train.items() if k.startswith('emoji_') for r in v]
    fit_stats={}; fitfile=dest/'tokenizer-fit.jsonl'
    with fitfile.open('w') as f:
        for pool,quota in fits.items():
            chars=0;docs=0
            for row in sorted(train.get(pool,[]),key=lambda r:digest('fit42:'+r['text_sha256'])):
                part=row['text'][:quota-chars]
                f.write(json.dumps({'text':part,'sha256':row['text_sha256'],'pool':pool},ensure_ascii=False)+'\n')
                chars+=len(part);docs+=1
                if chars>=quota:break
            fit_stats[pool]={'characters':chars,'documents':docs,'quota':quota}
    save(dest/'tokenizer-fit-stats.json',fit_stats)
    shortages={k:v for k,v in fit_stats.items() if v['characters']<v['quota']}
    if shortages: raise RuntimeError('Tokenizer pool shortage: '+json.dumps(shortages))
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=65536,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=['<pad>','<bos>','<eos>','<unk>'],show_progress=False)
    def iterator():
        with fitfile.open() as f:
            for line in f:yield json.loads(line)['text']
    tok.train_from_iterator(iterator(),trainer=trainer)
    if tok.get_vocab_size()!=65536: raise RuntimeError('Vocab smaller than planned')
    tok.save(str(dest/'tokenizer.json'))
    token_stats={}; rng=random.Random(42)
    for pool,rows in pools.items():
        rng.shuffle(rows)
        for split in ['train','validation']:
            selected=[r for r in rows if r['split']==split]
            path=dest/f'{pool}.{split}.bin'; ntokens=0
            with path.open('wb') as binary,(dest/f'{pool}.{split}.sources.jsonl').open('w') as meta:
                for row in selected:
                    ids=tok.encode(row['text']).ids
                    if tok.decode(ids)!=row['text']:raise RuntimeError('Token roundtrip failed')
                    if tok.token_to_id('<unk>') in ids:raise RuntimeError('Unexpected UNK')
                    ids.append(tok.token_to_id('<eos>'))
                    np.asarray(ids,dtype='<u4').tofile(binary)
                    meta.write(json.dumps({k:v for k,v in row.items() if k!='text'},ensure_ascii=False)+'\n')
                    ntokens+=len(ids)
            token_stats[f'{pool}.{split}']={'tokens':ntokens,'documents':len(selected),'path':str(path),
                                           'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest={'status':'pilot_and_validation_ready','formal_stage_A_ready':False,
              'tokenizer_sha256':hashlib.sha256((dest/'tokenizer.json').read_bytes()).hexdigest(),
              'vocab_size':65536,'dtype':'uint32','pools':token_stats,
              'split':'1% hash of source hostname; hash of text if URL missing',
              'limitations':['Automated filtering is not proof of pure monolingual data',
                             'Convenience seed pools not representative of full corpus',
                             'QA and fine-grained semantic mixing evaluations not yet frozen'],
              'lid_model_sha256':hashlib.sha256((root/'tools/lid.176.bin').read_bytes()).hexdigest(),
              'sw_filter':'fastText top-1 sw AND source swh score >= .95; confidence exception after 100-document diagnostic',
              'math_filter':'Math pool permits mathematical Greek letters; ordinary English excludes future scripts'}
    save(dest/'manifest.json',manifest); print(json.dumps(manifest),flush=True)

if __name__=='__main__':main()
