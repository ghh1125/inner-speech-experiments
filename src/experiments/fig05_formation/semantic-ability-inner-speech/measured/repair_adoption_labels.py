"""Complete invalid style labels with the same judge and classification rubric."""
import argparse
import json

from measure import atomic, docs
from measure_adoption import (
    OUT, JUDGE, make_worker, native_tokenizer, note_lines, schema, sha, validate_label,
)

KEYS = ('q06-base', 'q06-it', 'q4-base', 'q4-it', 'g4-base', 'g4-it', 'q9', 'q27')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('dev', 'test'), default='test')
    parser.add_argument('--models', nargs='+', default=KEYS, choices=KEYS)
    parser.add_argument('--max-attempts', type=int, default=3)
    args = parser.parse_args()
    pending = []
    for key in args.models:
        for doc in docs(args.phase + '-y'):
            target = OUT / 'labels' / args.phase / key / (doc['doc'] + '.json')
            if target.exists():
                continue
            error_path = OUT / 'errors' / args.phase / key / target.name
            if not error_path.exists():
                raise RuntimeError(f'Initial judging has not finished: {key}/{doc["doc"]}')
            note = json.loads((OUT / 'notes' / args.phase / key / target.name).read_text())
            assert note['source_sha256'] == sha(doc['text'])
            assert note['note_sha256'] == sha(note['note'])
            pending.append((key, doc, note, target))
    worker = native = None
    repaired = []
    for key, doc, note, target in pending:
        lines = note_lines(note['note'])
        base = dict(model=key, doc=doc['doc'], dataset=doc['dataset'],
                    source_sha256=sha(doc['text']), note_sha256=sha(note['note']),
                    judge_prompt_sha256=sha(JUDGE))
        if not lines:
            # Blank outputs are explicitly defined as NONE in the fixed rubric.
            label = dict(category='none', evidence_line=0, rationale='The note is blank.')
            adopted = validate_label(label, note['note'])
            atomic(target, dict(base, labels=label, adopted=adopted, evidence_quote='',
                               raw_judgment=json.dumps(label), generated_tokens=0,
                               finish='blank_rule', classification_method='fixed_blank_rule'))
            repaired.append((key, doc['doc'], 'blank_rule'))
            continue
        if worker is None:
            from vllm import SamplingParams
            from vllm.sampling_params import StructuredOutputsParams
            worker = make_worker('style-judge')
            native = native_tokenizer('style-judge')[0]
        numbered = '\n'.join(f'[{i}] {line}' for i, line in enumerate(lines, 1))
        body = ('SOURCE (reference only; do not classify it):\n' + doc['text']
                + '\n\nNOTE TO CLASSIFY (numbers in square brackets are added identifiers, '
                  'not part of the note):\n' + numbered)
        body += ('\n\nChoose the clearest actual instance in NOTE, or none. '
                 'Full sentences in lists and headings/formatting alone are none. '
                 'evidence_line must identify an actual qualifying NOTE line; use 0 for none.')
        for attempt in range(1, args.max_attempts + 1):
            correction = (f'\n\nOutput-format retry {attempt}: return valid JSON. '
                          f'The NOTE has {len(lines)} numbered lines. Keep the rationale '
                          'under 240 characters and describe the feature without quoting text. '
                          'Use the original classification rules above.')
            rendered = native.apply_chat_template(
                [{'role': 'system', 'content': JUDGE}, {'role': 'user', 'content': body + correction}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            fixed_schema = schema()
            fixed_schema['properties']['evidence_line']['maximum'] = len(lines)
            fixed_schema['properties']['rationale']['maxLength'] = 240
            params = SamplingParams(temperature=0, max_tokens=768, seed=20261127,
                                    stop_token_ids=worker.stop, detokenize=False,
                                    structured_outputs=StructuredOutputsParams(json=fixed_schema))
            answer = worker.call([worker.encode(rendered)], params)[0]
            raw = worker.tok.decode(list(answer.token_ids), skip_special_tokens=True)
            attempt_record = dict(base, raw_judgment=raw, attempt=attempt,
                                  generated_tokens=len(answer.token_ids), finish=answer.finish_reason,
                                  format_instruction=correction)
            atomic(OUT / 'repair-attempts' / args.phase / key /
                   f'{doc["doc"]}-{attempt}.json', attempt_record)
            try:
                label = json.loads(raw)
                adopted = validate_label(label, note['note'])
            except (ValueError, TypeError, KeyError):
                continue
            evidence = lines[label['evidence_line'] - 1] if adopted else ''
            atomic(target, dict(attempt_record, labels=label, adopted=adopted,
                               evidence_quote=evidence, classification_method='same_judge_format_retry'))
            repaired.append((key, doc['doc'], 'same_judge_format_retry'))
            break
        else:
            raise RuntimeError(f'Judgment remains invalid: {key}/{doc["doc"]}')
    print(json.dumps(dict(repaired=repaired, count=len(repaired))), flush=True)


if __name__ == '__main__':
    main()
