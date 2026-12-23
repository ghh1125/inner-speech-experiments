"""Verify all generated text and apply the fixed detector to EOS and authorised repetition stops."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer

import detect_nonenglish_in_output as frozen


class PendingRepetitionManifest(Exception):
    pass


def repetition_entries(path):
    if not path.exists():
        return None
    data=json.loads(path.read_text())
    assert data['rule']
    entries={}
    for item in data['rows']:
        assert item['stopped_eos'] is False and item['stop_reason']=='repetition'
        key=(item['branch'],int(item['additional_tokens']),item['concept_id'])
        assert key not in entries
        entries[key]=item
    return entries


def classify_checkpoint(src, dest, tokenizer, detector, valid_concepts, partial=None, progress=False,
                        repetitions=None):
    ids_seen = set()
    total_chars = 0
    verified = {}
    if partial is not None and partial.is_file():
        with gzip.open(partial, 'rt') as previous:
            verified = {r['concept_id']:r for r in csv.DictReader(previous)}
    finished = set()
    fields = ['branch','additional_tokens','concept_id','n_tokens','n_characters',
              'stopped_eos','stop_reason','full_text_sha256','detected_nonenglish','evidence_json','letter_count',
              'observation_status','stop_evidence_json']
    tmp = dest.with_suffix('.tmp')
    with gzip.open(src, 'rt') as fin, gzip.open(tmp, 'wt') as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for record in map(json.loads, fin):
            key = record['concept_id']
            assert key in valid_concepts and key not in ids_seen
            ids_seen.add(key)
            if progress and not record['stopped_eos']:
                continue
            ids = record['generated_token_ids']
            assert record['n_tokens'] == len(ids) and ids
            is_eos = record['stopped_eos']
            assert isinstance(is_eos, bool)
            stop_evidence = ''
            if is_eos:
                assert record.get('stop_reason', 'eos' if progress else None) == 'eos'
                assert ids[-1] == 2 and 2 not in ids[:-1]
            else:
                assert not progress and record['stop_reason']=='repetition' and 2 not in ids
                if repetitions is None:
                    raise PendingRepetitionManifest()
                entry=repetitions[(record['branch'],record['additional_tokens'],key)]
                assert entry['n_tokens']==len(ids)
                assert entry['decoded_tail_180_characters']==record['generated_text'][-180:]
                blocks=entry['last_three_512_token_blocks_oldest_first']
                assert len(blocks)==3
                for offset,listed in enumerate(blocks):
                    start=len(ids)-1536+512*offset
                    block=ids[start:start+512]
                    observed=tokenizer.decode(block,skip_special_tokens=True)
                    nonspace=[c for c in observed if not c.isspace()]
                    quotes=sum(c in "'\"‘’“”`" for c in nonspace)
                    assert len(block)==listed['tokens']==512
                    assert len(set(block))==listed['distinct_token_ids']<=7
                    assert len(nonspace)==listed['nonspace_characters'] and quotes==listed['quote_characters']
                    assert quotes/len(nonspace)==listed['quote_share_nonspace']>=.98
                stop_evidence=frozen.json_text(entry)
            assert src.name == f"{record['branch']}-{record['additional_tokens']:09d}.jsonl.gz"
            text = record['generated_text']
            assert tokenizer.decode(ids, skip_special_tokens=True) == text
            digest = hashlib.sha256(text.encode('utf8')).hexdigest()
            finished.add(key)
            if key in verified:
                old = verified[key]
                assert old['full_text_sha256'] == digest and int(old['n_tokens']) == len(ids)
                evidence,letters=json.loads(old['evidence_json']),int(old['letter_count'])
            else:
                # Avoid caching full long responses without changing the frozen decision rule.
                evidence, letters = frozen.Detector.classify.__wrapped__(detector, text)
            assert all(0 <= e['start'] < e['end'] <= len(text) for e in evidence)
            total_chars += len(text)
            row = {k:record[k] for k in ['branch','additional_tokens','concept_id','n_tokens']}
            status='natural_eos' if is_eos else ('observed_positive_at_repetition_stop' if evidence
                                                  else 'unresolved_after_repetition_stop')
            writer.writerow(dict(row,n_characters=len(text),stopped_eos=int(is_eos),
                                 stop_reason='eos' if is_eos else 'repetition',
                                 observation_status=status,stop_evidence_json=stop_evidence,
                                 full_text_sha256=digest,
                                 detected_nonenglish=int(bool(evidence)),evidence_json=frozen.json_text(evidence),
                                 letter_count=letters))
            if total_chars >= 2_000_000:
                detector.fast.cache_clear()
                detector.second.cache_clear()
                total_chars = 0
    assert ids_seen == valid_concepts
    assert verified.keys() <= finished
    tmp.replace(dest)
    return len(finished),len(finished)-len(verified)


def final_summary(args, valid_names, metadata, repetitions):
    directory = args.input
    assert set(p.name.replace('.csv.gz','.jsonl.gz') for p in (directory/'labels').glob('*.csv.gz')) == valid_names
    tmp_evidence=directory/'output-language-evidence.tmp'
    rows=[]; seen_repetitions=set()
    with gzip.open(tmp_evidence,'wt') as all_outputs:
        output_writer=None
        for path in sorted((directory/'labels').glob('*.csv.gz')):
            with gzip.open(path,'rt') as handle:
                batch=list(csv.DictReader(handle))
            n=len(batch)
            assert n==len({x['concept_id'] for x in batch})==1378
            if output_writer is None:
                output_writer=csv.DictWriter(all_outputs,fieldnames=list(batch[0]));output_writer.writeheader()
            output_writer.writerows(batch)
            rep=[x for x in batch if x['stop_reason']=='repetition']
            eos=sum(x['stop_reason']=='eos' for x in batch)
            assert len(rep)+eos==n
            for item in rep:
                seen_repetitions.add((item['branch'],int(item['additional_tokens']),item['concept_id']))
            positive=sum(int(x['detected_nonenglish']) for x in batch)
            rep_pos=sum(int(x['detected_nonenglish']) for x in rep)
            unresolved=len(rep)-rep_pos
            families=[{e['family']=='Latin' for e in json.loads(x['evidence_json'])} for x in batch]
            durations=[int(x['n_tokens']) for x in batch]
            rows.append(dict(branch=batch[0]['branch'],additional_tokens=int(batch[0]['additional_tokens']),
                n_outputs=n,positive=positive,percent=100*positive/n,n_eos=eos,stopped_eos=eos,reached_cap=0,
                n_repetition=len(rep),n_repetition_positive=rep_pos,n_repetition_unresolved=unresolved,
                max_unobserved_increase_pp=100*unresolved/n,upper_possible_percent=100*(positive+unresolved)/n,
                latin_only=families.count({True}),nonlatin_only=families.count({False}),both=families.count({True,False}),
                no_lexical_text=sum(int(x['letter_count'])==0 for x in batch),
                short_lexical_text=sum(0<int(x['letter_count'])<3 for x in batch),
                mean_generated_tokens=statistics.mean(durations),median_generated_tokens=statistics.median(durations),
                min_generated_tokens=min(durations),max_generated_tokens=max(durations)))
    assert seen_repetitions==set(repetitions)
    tmp_evidence.replace(directory/'output-language-evidence.csv.gz')
    tmp = directory/'checkpoint-language-rates.complete.csv'
    with tmp.open('w') as handle:
        writer=csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(sorted(rows,key=lambda r:(r['additional_tokens'],r['branch'])))
    tmp.replace(directory/'checkpoint-language-rates.csv')
    (directory/'language-evidence-method.json').write_text(json.dumps(metadata,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=frozen.ROOT/'results/fig05-formation/nonenglish-in-output/natural-eos')
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--english-wordlist',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--fasttext',type=Path,default=frozen.SIBLING/'outputs/nature-output/analysis-20260914/lid-models/lid.176.bin')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    baseline=frozen.ROOT/'results/fig05-formation/nonenglish-in-output/fixed32-reviewed'
    metadata=json.loads((baseline/'language-evidence-method.json').read_text())
    assert (frozen.sha(Path(frozen.__file__))==metadata['script_sha256']
            and frozen.sha(args.tokenizer)==metadata['tokenizer_sha256']
            and frozen.sha(args.fasttext)==metadata['fasttext_sha256']
            and frozen.sha(args.english_wordlist)==metadata['wordlist_sha256'])
    for name,sha in metadata['language_reference_sha256'].items():
        assert frozen.sha(args.reference/name)==sha
    cldr=frozen.SIBLING/'analysis/bt-learning-origin-pilot-20260921/foundation/semantic-alignment/source'
    for lang,sha in metadata['cldr'].items():
        assert frozen.sha(cldr/(lang+'.xml'))==sha
    assert frozen.sha(Path(frozen.previous.__file__))==metadata['existing_protection_sha256']
    metadata.update(wrapper_sha256=frozen.sha(Path(__file__)),unit='One sampled continuation per concept. Score all generated text through its first natural EOS, or through its last real sampled token for a documented repetition stop. Every row is validated against its complete decoded token IDs, with EOS required only at the end for natural stops and absent for repetition stops. All 1,378 prompts remain in each denominator. Longer outputs have more opportunity to contain non-English text.',
                    censoring='A repetition stop with no detected foreign-language text is unresolved beyond its observed prefix. Its contribution to a hypothetical natural-EOS rate lies between zero and one. The reported observed percentage includes all rows; the upper bound adds all unresolved rows. This bound describes stopping uncertainty only.',
                    stop_token_id=2,early_short_circuit='Classification may stop after evidence from both a Latin-script and a non-Latin-script span has been found. Negative decisions examine every eligible run across all observed text.')
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    detector=frozen.Detector(args.fasttext,args.english_wordlist,cldr,args.reference)
    valid_names=set(p.name.replace('.csv.gz','.jsonl.gz') for p in (baseline/'labels').glob('*.csv.gz'))
    assert len(valid_names)==23
    with gzip.open(baseline/'labels/shared-000000000.csv.gz','rt') as handle:
        valid_concepts={row['concept_id'] for row in csv.DictReader(handle)}
    assert len(valid_concepts)==1378
    labeldir=args.input/'labels';labeldir.mkdir(exist_ok=True,parents=True)
    partialdir=args.input/'completed-output-labels'
    partialdir.mkdir(exist_ok=True)
    signatures={}
    checked=set()
    manifest=args.input/'repetition-stops.json'
    while True:
        repetitions=repetition_entries(manifest)
        for src in sorted(args.input.glob('*.jsonl.gz')):
            if src.name not in valid_names:continue
            dest=labeldir/src.name.replace('.jsonl.gz','.csv.gz')
            if src.name in checked:continue
            start=time.monotonic()
            reuse=dest if dest.exists() else partialdir/dest.name
            try:
                classify_checkpoint(src, dest, tokenizer, detector, valid_concepts,reuse,repetitions=repetitions)
            except PendingRepetitionManifest:
                continue
            checked.add(src.name)
            print('Complete',dest.name,round(time.monotonic()-start,1),'seconds',flush=True)
        if checked==valid_names and repetitions is not None:
            metadata['repetition_manifest_sha256']=frozen.sha(manifest)
            metadata['repetition_rule']=json.loads(manifest.read_text())['rule']
            final_summary(args, valid_names, metadata,repetitions)
            break
        for snap in sorted((args.input/'progress').glob('*.jsonl.gz')):
            name=snap.name.replace('.jsonl.gz','.csv.gz')
            if snap.name not in valid_names or (labeldir/name).exists():continue
            stat=snap.stat()
            sig=(stat.st_mtime_ns,stat.st_size)
            if signatures.get(snap.name)==sig:continue
            partial=partialdir/name
            count,added=classify_checkpoint(snap,partial,tokenizer,detector,valid_concepts,partial,progress=True)
            signatures[snap.name]=sig
            if added:
                print('Confirmed EOS',name,count,'(+',added,')',flush=True)
        if not args.watch:break
        time.sleep(5)


if __name__ == '__main__':
    main()
