"""Count the presence of emoji and mathematical notation in sampled output text only."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import emoji
import regex


ROOT = Path(__file__).resolve().parents[3] / 'results/fig05-formation'
BASELINE = ROOT / 'nonenglish-in-output/natural-eos'
SYMBOL = ROOT / 'symbol-in-output/natural-eos'
FAMILIES = ('emoji', 'math')

# Match Figure 2's grapheme-based emoji rule. The prefilter skips ordinary prose.
EMOJI_ANCHOR = regex.compile(r'[\p{Emoji_Presentation}\uFE0F\u20E3\u200D]')
GRAPHEME = regex.compile(r'\X')
# Blanking source markup without deleting characters preserves evidence offsets.
MARKUP = regex.compile(r'https?://[^\s<>]+|www\.[^\s<>]+|<!--[\s\S]*?-->|'
                       r'</?[A-Za-z][\w:.\-]*(?:\s+[\w:.\-]+(?:\s*=\s*(?:"[^"<>]*"|\'[^\'<>]*\'|[^\s<>]+))?)*\s*/?>',
                       flags=regex.IGNORECASE)
OPERATOR = regex.compile(r'[\p{Block=Mathematical_Operators}\p{Block=Supplemental_Mathematical_Operators}±×÷⁄]|'
                         r'\\(?:frac|sqrt|sum|prod|int|times|div|pm|mp|leq?|geq?|neq?|approx|equiv|infty|partial|nabla|cdot)\b')
# Hyphens and slashes are common in date ranges, scores, fractions and prose.
# Count dedicated minus/division signs, but omit those ambiguous ASCII substitutes.
NUMBER = r'\p{Nd}+(?:[.,]\p{Nd}+)?'
OPERAND = r'(?:' + NUMBER + r'|[A-Za-z])'
ASCII_EXPRESSION = regex.compile(r'(?<![\w.])' + OPERAND +
                                r'\h*(?:<=|>=|!=|[+=<>*^])\h*(?:[+-](?=\d))?' +
                                OPERAND + r'(?![\w])')
TEMPERATURE = regex.compile(r'(?<!\d)' + NUMBER + r'\h*(?:°\h*[CF]|[℃℉])(?![a-zA-Z])')
DELTA = regex.compile(r'(?<![\p{L}\p{M}])Δ(?:\h*[A-Za-z](?![\p{L}\p{M}])|\h*=)')
STANDALONE = regex.compile(r'\A\s*\K(?:[=+<>Δ]|[<>!]=|°[CF]|[℃℉])(?=\s*\Z)')
FULLWIDTH = str.maketrans('＋＝＜＞＊＾０１２３４５６７８９', '+=<>*^0123456789')


def emoji_match(text):
    if not EMOJI_ANCHOR.search(text):
        return None
    for match in GRAPHEME.finditer(text):
        g = match.group()
        if EMOJI_ANCHOR.search(g) and emoji.is_emoji(g) and '\ufe0e' not in g:
            return match
    return None


def math_match(text, complete=True):
    # Preserve line breaks and prevent a formula match across a stripped tag or URL.
    plain = MARKUP.sub(lambda match: '\x00' * len(match.group()), text.translate(FULLWIDTH))
    patterns = (OPERATOR, TEMPERATURE, DELTA, ASCII_EXPRESSION)
    if complete:
        patterns += (STANDALONE,)
    matches = [m for pattern in patterns if (m := pattern.search(plain))]
    return min(matches, key=lambda m: m.start()) if matches else None


def evidence(text, match):
    if match is None:
        return '', ''
    start, end = match.span()
    return text[start:end], text[max(0, start - 22):end + 22].replace('\n', ' ')


def score_shard(path, expected_ids, writer):
    counts = {f: [0, 0] for f in FAMILIES}
    seen = set()
    branch = None
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for record in map(json.loads, handle):
            key = record['concept_id']
            if key in seen or key not in expected_ids:
                raise ValueError(f'Unexpected or repeated concept {key} in {path}')
            seen.add(key)
            branch, tokens = record['branch'], record['additional_tokens']
            if path.name != f'{branch}-{tokens:09d}.jsonl.gz':
                raise ValueError(f'Checkpoint identity differs from {path.name}')
            ids = record['generated_token_ids']
            ended = record['stopped_eos']
            if not isinstance(ended, bool) or not ids or len(ids) != record['n_tokens'] or (2 in ids) != ended or (ended and (ids[-1] != 2 or 2 in ids[:-1])):
                raise ValueError(f'Invalid EOS or tokens in {path.name} / {key}')
            text = record['generated_text']
            item = {'branch': branch, 'additional_tokens': tokens, 'concept_id': key,
                    'n_tokens': len(ids), 'stopped_eos': ended,
                    'stop_reason': record.get('stop_reason', 'eos' if ended else 'incomplete'),
                    'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
            for family, match in zip(FAMILIES, [emoji_match(text), math_match(text, ended)]):
                positive = match is not None
                unresolved = not (positive or ended)
                counts[family][0] += positive
                counts[family][1] += unresolved
                item[family + '_observed'] = int(positive)
                item[family + '_unresolved'] = int(unresolved)
                item[family + '_match'], item[family + '_context'] = evidence(text, match)
            writer.writerow(item)
    if seen != expected_ids:
        raise ValueError(f'{len(seen)} of {len(expected_ids)} concepts present in {path}')
    return [dict(branch=branch, additional_tokens=tokens, family=f, n_outputs=len(seen),
                 n_positive=n, n_unresolved=u, observed_pct=100*n/len(seen), upper_pct=100*(n+u)/len(seen))
            for f, (n, u) in counts.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--stage-c', type=Path, default=SYMBOL)
    parser.add_argument('--output', type=Path, default=SYMBOL)
    args = parser.parse_args()
    baseline = args.baseline / 'shared-000000000.jsonl.gz'
    with gzip.open(baseline, 'rt') as handle:
        expected_ids = {json.loads(line)['concept_id'] for line in handle}
    if len(expected_ids) != 1378:
        raise ValueError(f'Unexpected number of reference prompts ({len(expected_ids)})')
    sources = [baseline, *sorted(args.baseline.glob('multilingual-*.jsonl.gz')),
               *sorted(args.stage_c.glob('symbol-*.jsonl.gz'))]
    args.output.mkdir(parents=True, exist_ok=True)
    indicators = 'output-symbol-indicators.csv.gz'
    rates = 'checkpoint-symbol-rates.csv'
    fields = ['branch', 'additional_tokens', 'concept_id', 'n_tokens', 'stopped_eos', 'stop_reason', 'text_sha256']
    fields += [f+'_'+k for f in FAMILIES for k in ('observed', 'unresolved', 'match', 'context')]
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        tmp = Path(scratch)
        result = []
        with gzip.open(tmp/indicators, 'wt', newline='') as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            for path in sources:
                scored = score_shard(path, expected_ids, writer)
                result.extend(scored)
                print(path.name, [(r['family'], r['n_positive'], r['n_unresolved']) for r in scored], flush=True)
        with (tmp/rates).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, result[0])
            writer.writeheader()
            writer.writerows(result)
        method = 'symbol-incidence-method.json'
        (tmp/method).write_text(json.dumps({
            'outcome': 'Each sampled continuation contributes one observation per family. Scan only generated text. '
                       'A response can contain both families. Denominators include every paired prompt.',
            'stopping': 'First sampled EOS, or the documented stopping point. Incomplete outputs lacking a match '
                        'are unresolved. observed_pct counts every observed positive; upper_pct also counts unresolved.',
            'emoji': 'An emoji sequence recognized by the emoji library with default emoji presentation, emoji-style '
                     'variation selector, keycap or a ZWJ; text-style presentation excluded. Includes flags and keycaps. '
                     'Bare digits, #, * and plain ©/®/™ do not qualify.',
            'math': 'Visible mathematical operators (Unicode Mathematical Operators and Supplemental Mathematical '
                    'Operators blocks, plus ± × ÷ ⁄), recognized LaTeX operators, Δ used as a change symbol, '
                    'or Celsius/Fahrenheit notation paired with a number. ASCII + = < > * ^ and comparisons count '
                    'between numbers or single-letter variables on one line; a standalone +, =, <, >, comparator, '
                    'Δ or temperature unit counts in a completed answer. ASCII hyphens/slashes, markup delimiters, '
                    'list markers, ordinary numbers and isolated dollar signs do not qualify on their own. '
                    'Skip HTML tags and URLs. Fullwidth equivalents of supported ASCII operators/digits count.',
            'interpretation': 'Presence of a written form; its correctness or intended meaning is not scored.',
            'emoji_package': emoji.__version__, 'regex_package': regex.__version__,
            'detector_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }, ensure_ascii=False, indent=2) + '\n')
        (tmp/indicators).replace(args.output/indicators)
        (tmp/method).replace(args.output/method)
        (tmp/rates).replace(args.output/rates)


if __name__ == '__main__':
    main()
