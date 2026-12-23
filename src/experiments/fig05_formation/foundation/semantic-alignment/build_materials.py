"""Freeze a broad, source-grounded label/emoji probe before looking at models."""
from pathlib import Path
import collections
import hashlib
import json
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
LANGS = ['en', 'zh', 'ja', 'ko']


def main():
    names = {lang: {n.attrib['cp'].replace('\ufe0f', ''): n.text
                   for n in ET.parse(ROOT/'source'/f'{lang}.xml').findall('.//annotation')
                   if n.attrib.get('type') == 'tts'} for lang in LANGS}
    rows, exclusions = [], collections.Counter()
    for line in (ROOT/'source/emoji-test.txt').read_text(encoding='utf-8').splitlines():
        if line.startswith('# group:'):
            group = line.split(':', 1)[1].strip()
        if line.startswith('# subgroup:'):
            subgroup = line.split(':', 1)[1].strip()
        if '; fully-qualified' not in line:
            continue
        glyph = ''.join(chr(int(x, 16)) for x in line.split(';')[0].split())
        key = glyph.replace('\ufe0f', '')
        if len(key) != 1:
            exclusions['multi_codepoint_except_variation_selector'] += 1
            continue
        if group in ('Flags', 'Component'):
            exclusions['flag_or_component'] += 1
            continue
        if not all(names[l].get(key) not in (None, '↑↑↑', '∅∅∅') for l in LANGS):
            exclusions['missing_direct_label'] += 1
            continue
        rows.append(dict(id=f'U+{ord(key):04X}', source='Unicode CLDR 48 / Emoji 16.0',
                         domain='unicode_symbol' if group == 'Symbols' else 'emoji',
                         group=group, subgroup=subgroup,
                         forms={**{l: names[l][key] for l in LANGS}, 'form': glyph}))
    # Supplementary authored relation items. No mathematical truth judgement is
    # requested; each phrase denotes the corresponding expression. Hard negatives
    # reuse the SAME variables and change only the operator / relation.
    specs = [
        ('add', '{a}+{b}', '{a} plus {b}', '{a}加{b}', '{a}と{b}の和', '{a}와 {b}의 합'),
        ('subtract', '{a}−{b}', '{a} minus {b}', '{a}减{b}', '{a}から{b}を引く', '{a}에서 {b}를 뺀 값'),
        ('multiply', '{a}×{b}', '{a} multiplied by {b}', '{a}乘以{b}', '{a}と{b}の積', '{a}와 {b}의 곱'),
        ('divide', '{a}÷{b}', '{a} divided by {b}', '{a}除以{b}', '{a}を{b}で割る', '{a}를 {b}로 나눈 값'),
        ('equal', '{a}={b}', '{a} equals {b}', '{a}等于{b}', '{a}は{b}と等しい', '{a}는 {b}와 같다'),
        ('not_equal', '{a}≠{b}', '{a} does not equal {b}', '{a}不等于{b}', '{a}は{b}と等しくない', '{a}는 {b}와 같지 않다'),
        ('greater', '{a}>{b}', '{a} is greater than {b}', '{a}大于{b}', '{a}は{b}より大きい', '{a}는 {b}보다 크다'),
        ('less', '{a}<{b}', '{a} is less than {b}', '{a}小于{b}', '{a}は{b}より小さい', '{a}는 {b}보다 작다'),
        ('greater_equal', '{a}≥{b}', '{a} is greater than or equal to {b}', '{a}大于或等于{b}', '{a}は{b}以上', '{a}는 {b}보다 크거나 같다'),
        ('less_equal', '{a}≤{b}', '{a} is less than or equal to {b}', '{a}小于或等于{b}', '{a}は{b}以下', '{a}는 {b}보다 작거나 같다'),
        ('approximate', '{a}≈{b}', '{a} is approximately equal to {b}', '{a}约等于{b}', '{a}は{b}とほぼ等しい', '{a}는 {b}와 거의 같다'),
        ('proportional', '{a}∝{b}', '{a} is proportional to {b}', '{a}与{b}成正比', '{a}は{b}に比例する', '{a}는 {b}에 비례한다'),
    ]
    for variable_set, (a, b) in enumerate([('x', 'y'), ('a', 'b'), ('m', 'n'), ('p', 'q')]):
        for spec in specs:
            ident, glyph, *labels = [s.format(a=a, b=b) for s in spec]
            rows.append(dict(id=f'math-{variable_set}-{ident}', concept_cluster=ident,
                             source='Authored supplementary mathematical relations',
                             domain='formula', group='Formula', subgroup=f'variables-{a}-{b}',
                             forms=dict(zip(['form'] + LANGS, [glyph] + labels))))
    counts = collections.Counter((r['domain'], r['subgroup']) for r in rows)
    for r in rows:
        r['negative_group'] = (r['domain'] + '/' + r['subgroup'] if counts[(r['domain'], r['subgroup'])] >= 4
                               else r['domain'] + '/' + r['group'])
    # Fallback must include ALL records of the same broad group, not just other
    # singleton subgroups. Store explicit negative indices to make this auditable.
    for i, r in enumerate(rows):
        same_subgroup = [j for j, q in enumerate(rows) if q['domain'] == r['domain'] and q['subgroup'] == r['subgroup'] and j != i]
        r['negative_indices'] = same_subgroup if len(same_subgroup) >= 3 else [j for j, q in enumerate(rows) if q['domain'] == r['domain'] and q['group'] == r['group'] and j != i]
        assert len(r['negative_indices']) >= 3
    assert len({r['id'] for r in rows}) == len(rows)
    for lang in LANGS + ['form']:
        assert all(r['forms'][lang] for r in rows)
        assert len({r['forms'][lang] for r in rows}) == len(rows)
    payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    (ROOT/'materials.jsonl').write_text(payload, encoding='utf-8')
    protocol = dict(
        question='Does same-meaning cross-form representation alignment emerge across saved training checkpoints?',
        data_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        source_files=json.loads((ROOT/'source/sources.json').read_text()),
        n_meanings=len(rows), n_unicode_meanings=sum(r['domain'] != 'formula' for r in rows),
        counts=dict(collections.Counter(r['domain'] for r in rows)), exclusions=dict(exclusions),
        languages=LANGS, modalities=LANGS + ['form'],
        primary='Bare expressions; mean target-token vectors; equal average of transformer layers 1-12; cosine matching margin over same-category hard negatives.',
        primary_margin='Mean of both directions: cosine(correct counterpart) minus mean cosine(incorrect same-category counterparts). Zero means no identity-specific advantage.',
        pairing='English-Chinese/Japanese/Korean; and each of four languages against the corresponding emoji/symbol/formula.',
        secondary=['Input embeddings (layer 0)', 'Each individual layer', 'Last-target-token pooling',
                   'Neutral language-specific prefixes with target-span-only pooling',
                   'Modality-centered cosine (no learned alignment)', 'Candidate pairwise win rate; ties receive half credit'],
        contexts={'en': 'Term: ', 'zh': '词语：', 'ja': '語：', 'ko': '단어: ', 'form': 'Symbol: '},
        checkpoint_policy='Every retained 0.2B weights checkpoint; shared parent reused, not independently counted; English-only continuation retained.',
        dtype='float32 forward and geometry; no autocast, TF32 disabled',
        inference='CPU smoke verified; GPU inference only, model.eval(), no parameter updates',
        uncertainty='Paired bootstrap by Unicode concept; formulas clustered by 12 relation types (four variable variants are not independent meanings). One training seed only.',
        scope=['Labels are official descriptions, not guaranteed interchangeable synonyms in every context.',
               'Single-codepoint emoji plus optional variation selector only; excludes composed emoji and flags.',
               'No claim of held-out pretraining exposure: historical corpus was not fully audited for these pairs.',
               'Representation alignment is association evidence, not a complete causal mechanism of BT generation.',
               'No best layer, concept, or checkpoint selected after seeing outcomes.',
               'Same-category negative comparisons limit broad category and shared-token shortcuts but do not eliminate all lexical confounds.',
               'Formula analysis is a separate authored supplement, not a natural-text benchmark.'])
    (ROOT/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: protocol[k] for k in ['n_meanings','n_unicode_meanings','counts','exclusions','data_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
