"""Freeze uniform test-only XL-Sum samples for source-language BT comparison."""
import hashlib
import json
from pathlib import Path
import random
import statistics

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/nature-data/xlsum'
SAMPLES = ROOT / 'outputs/nature-output/samples/xlsum-zh-ja-200-seed20260914'
SOURCE = 'https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/refs%2Fconvert%2Fparquet/'
EXPECTED = {
    'chinese_simplified': (4670, 'fd9a616c842dcc7c66a90050989c19ab83243604f1d7a70f28963a4910f8d18b'),
    'japanese': (889, 'e66697ce629b9345d4b1ac3378b0c5cbc689176fe1867af6bcf99790a57a5a60'),
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError('Preserving different existing file: ' + str(path))
    else:
        path.write_bytes(content)


def select(rows, n=200, seed=20260914):
    unique = {}
    for row in sorted(rows, key=lambda x: str(x['id'])):
        text = row['text']
        if not isinstance(text, str) or not text.strip():
            continue
        unique.setdefault(sha(text.encode()), row)
    eligible = sorted(unique.values(), key=lambda x: str(x['id']))
    chosen = random.Random(seed).sample(eligible, n)
    assert len({r['id'] for r in chosen}) == n
    return chosen, len(eligible)


def main():
    results = []
    for lang, (expected_count, expected_sha) in EXPECTED.items():
        path = DATA / lang / 'test.parquet'
        url = SOURCE + lang + '/test/0000.parquet'
        if not path.exists():
            with requests.get(url, stream=True, timeout=90) as response:
                response.raise_for_status()
                blocks = []
                with tqdm(total=int(response.headers.get('content-length', 0)) or None,
                          unit='B', unit_scale=True, desc='XL-Sum ' + lang) as bar:
                    for block in response.iter_content(1024 * 1024):
                        blocks.append(block); bar.update(len(block))
                blob = b''.join(blocks)
            assert sha(blob) == expected_sha
            write_once(path, blob)
        assert sha(path.read_bytes()) == expected_sha
        rows = pq.read_table(path).to_pylist()
        assert len(rows) == expected_count
        chosen, eligible = select(rows)
        dataset = 'xlsum-' + lang.replace('_', '-')
        records = []
        for source in chosen:
            text = source['text']
            records.append({'id': dataset + ':' + str(source['id']), 'dataset': dataset,
                'source_id': str(source['id']), 'source_url': source['url'], 'source_language': lang,
                'source_title': source['title'], 'split': 'test', 'source_sha256': sha(text.encode()),
                'nl': text, 'nl_bits': len(text.encode()) * 8, 'nl_characters': len(text),
                'input_field': 'text', 'summary_used': False, 'title_used': False})
        content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode()
        write_once(SAMPLES / dataset / 'samples.jsonl', content)
        result = {'dataset': dataset, 'source_language': lang, 'source_url': url,
            'source_file_sha256': expected_sha, 'official_test_rows': len(rows),
            'nonempty_unique_body_rows': eligible, 'selected': len(records), 'samples_sha256': sha(content),
            'mean_body_characters': statistics.mean(r['nl_characters'] for r in records),
            'mean_body_bits': statistics.mean(r['nl_bits'] for r in records),
            'min_body_bits': min(r['nl_bits'] for r in records), 'max_body_bits': max(r['nl_bits'] for r in records)}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    manifest = {'status': 'complete', 'selected_total': 400, 'seed': 20260914,
        'selection': 'uniform without replacement among nonempty unique test bodies; no length or output filtering',
        'generation_model': 'openai/gpt-5.6-luna', 'prompt': 'prompts/babeltele_default.txt',
        'input_field': 'text only', 'parallel_translations': False, 'results': results}
    write_once(SAMPLES / 'manifest.json', (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode())
    print('FROZEN', SAMPLES, flush=True)


if __name__ == '__main__':
    main()
