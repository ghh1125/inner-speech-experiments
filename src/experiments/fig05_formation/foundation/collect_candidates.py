#!/usr/bin/env python3
"""Bounded, revision-pinned public corpus preparation. Candidates, NOT train-ready.

Reads complete documents from a deterministic convenience sample of the first
20 official shards. This is a tokenizer/pipeline seed pool, not a representative
sample of the full corpus. No API generation and no GPU use.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from urllib.parse import quote

import emoji
import pyarrow.parquet as pq
import requests

LANGS = {
    'en': None, 'zh': 'cmn_Hani', 'ja': 'jpn_Jpan', 'ko': 'kor_Hang',
    'ar': 'arb_Arab', 'ru': 'rus_Cyrl', 'fr': 'fra_Latn', 'de': 'deu_Latn',
    'es': 'spa_Latn', 'pt': 'por_Latn', 'it': 'ita_Latn', 'hi': 'hin_Deva',
    'th': 'tha_Thai', 'vi': 'vie_Latn', 'tr': 'tur_Latn', 'id': 'ind_Latn',
    'he': 'heb_Hebr', 'el': 'ell_Grek', 'sw': 'swh_Latn',
}
LOCK = threading.Lock()


def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def get_json(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=(15, 90))
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class RangeReader(io.RawIOBase):
    """Validated HTTP ranges; never falls back to downloading a multi-GB shard."""
    def __init__(self, url, size):
        super().__init__()
        self.url, self.size, self.pos = url, size, 0
        self.block = 8 * 1024 * 1024
        self.cache = collections.OrderedDict()
        self.session = requests.Session()
        self.transferred = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if pos < 0:
            raise ValueError('Negative seek')
        self.pos = pos
        return pos

    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        pieces = []
        while n:
            idx, off = divmod(self.pos, self.block)
            if idx not in self.cache:
                start, end = idx * self.block, min((idx + 1) * self.block, self.size) - 1
                for attempt in range(3):
                    try:
                        # Cache-key separates ranges for intermediaries that ignore Vary.
                        with self.session.get(self.url + '?download=true&range_start=' + str(start),
                                              headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
                                              stream=True, timeout=(15, 90)) as r:
                            r.raise_for_status()
                            expected = f'bytes {start}-{end}/{self.size}'
                            if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                                raise RuntimeError(f'Range unsupported/mismatched: {r.status_code}, {r.headers.get("Content-Range")}')
                            buf = r.content
                            if len(buf) != end - start + 1: raise RuntimeError('Short range')
                        self.transferred += len(buf)
                        self.cache[idx] = buf
                        while len(self.cache) > 4: self.cache.popitem(last=False)
                        break
                    except requests.RequestException:
                        if attempt == 2: raise
                        time.sleep(2 ** attempt)
            self.cache.move_to_end(idx)
            take = min(n, len(self.cache[idx]) - off)
            pieces.append(self.cache[idx][off:off + take])
            self.pos += take
            n -= take
        return b''.join(pieces)

    def close(self):
        self.session.close()
        super().close()


def space_guard(root):
    if shutil.disk_usage(root).free < 200 * 1024**3:
        raise RuntimeError('Free-space floor 200 GiB reached')
    # This preparation pass has a stricter 10 GiB quota inside the whole-task cap.
    used = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if used > 10 * 1024**3:
        raise RuntimeError('Candidate preparation quota 10 GiB reached')


def collect(lang, root, target):
    status_path = root / f'{lang}.status.json'
    manifest_path = root / f'{lang}.source.json'
    out = root / f'{lang}.jsonl'
    stat = dict(language=lang, state='preparing', train_ready=False, target_chars=target,
                documents=0, characters=0, utf8_bytes=0, emoji_documents=0,
                math_candidate_documents=0, rejected=0, network_bytes_this_run=0)
    seen = set()
    # Remove only an incomplete final line from this job's own interrupted output.
    if out.exists():
        with out.open('rb+') as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line: break
                if not line.endswith(b'\n'):
                    f.truncate(start)
                    break
                row = json.loads(line)
                seen.add(row['text_sha256'])
                stat['documents'] += 1
                stat['characters'] += len(row['text'])
                stat['utf8_bytes'] += len(row['text'].encode())
                stat['emoji_documents'] += bool(row['emoji_sequences'])
                stat['math_candidate_documents'] += row['math_candidate']
    try:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
        else:
            repo = 'HuggingFaceFW/fineweb' if lang == 'en' else 'HuggingFaceTB/finemath' if lang == 'math_en' else 'HuggingFaceFW/fineweb-2'
            folder = 'sample/10BT' if lang == 'en' else 'finemath-4plus' if lang == 'math_en' else f'data/{LANGS[lang]}/train'
            rev = get_json(f'https://huggingface.co/api/datasets/{repo}')['sha']
            listing = get_json(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/{folder}?limit=20')
            shards = [x for x in listing if x['type'] == 'file' and x['path'].endswith('.parquet')]
            if not shards: raise RuntimeError(f'No parquet files at {folder}')
            shards.sort(key=lambda x: digest('42:' + x['path']))
            manifest = dict(repo=repo, revision=rev, folder=folder, shards=shards,
                            sample_design='seed-42 order within first API page (at most 20 shards), complete initial rows; convenience seed pool',
                            created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            save(manifest_path, manifest)
        save(status_path, stat)
        with out.open('a', encoding='utf-8') as f:
            for shard in manifest['shards']:
                if stat['characters'] >= target: break
                space_guard(root)
                url = f'https://huggingface.co/datasets/{manifest["repo"]}/resolve/{manifest["revision"]}/{quote(shard["path"], safe="/")}'
                stat['current_shard'] = shard['path']
                save(status_path, stat)
                with RangeReader(url, shard['size']) as reader:
                    parquet = pq.ParquetFile(reader)
                    names = parquet.schema_arrow.names
                    if 'text' not in names: raise RuntimeError(f'Missing text column: {names}')
                    cols = [n for n in ['text', 'id', 'url', 'URL', 'language', 'language_score'] if n in names]
                    offset = 0
                    for batch in parquet.iter_batches(batch_size=128, columns=cols, use_threads=False):
                        for row in batch.to_pylist():
                            row_index, offset = offset, offset + 1
                            text = row.pop('text')
                            if not isinstance(text, str) or not 200 <= len(text) <= 100000 or '\x00' in text or text.count('\ufffd') > 2:
                                stat['rejected'] += 1
                                continue
                            sha = digest(text)
                            if sha in seen: continue
                            seen.add(sha)
                            seqs = sorted(set(x['emoji'] for x in emoji.emoji_list(text)))
                            math = bool(re.search(r'\\(?:frac|sum|int|sqrt|begin)\b|\$\$|[∑∫√]', text))
                            record = dict(text=text, text_sha256=sha, requested_language=lang,
                                          repo=manifest['repo'], revision=manifest['revision'],
                                          shard=shard['path'], row_index=row_index, metadata=row,
                                          emoji_sequences=seqs, math_candidate=math,
                                          quality_status='candidate_unreviewed', train_ready=False)
                            f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
                            stat['documents'] += 1
                            stat['characters'] += len(text)
                            stat['utf8_bytes'] += len(text.encode())
                            stat['emoji_documents'] += bool(seqs)
                            stat['math_candidate_documents'] += math
                            if stat['characters'] >= target: break
                        f.flush()
                        stat['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                        stat['network_bytes_current_shard'] = reader.transferred
                        save(status_path, stat)
                        if stat['documents'] % 512 < 128: space_guard(root)
                        if stat['characters'] >= target: break
                    stat['network_bytes_this_run'] += reader.transferred
        stat['state'] = 'candidate_target_reached' if stat['characters'] >= target else 'available_shards_exhausted'
    except Exception as e:
        stat['state'], stat['error'] = 'failed', repr(e)
    save(status_path, stat)
    with LOCK: print(json.dumps(stat, ensure_ascii=False), flush=True)
    return stat


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--chars-per-pool', type=int, default=10000000)
    p.add_argument('--languages', default=','.join(LANGS) + ',math_en')
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    # Prevent two collectors writing the same append-only pools.
    import fcntl
    lock = (args.root / '.collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save(args.root / 'run.json', dict(pid=os.getpid(), started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                    languages=args.languages.split(','), target_chars_per_pool=args.chars_per_pool,
                                    workers=args.workers, gpu_usage=False, paid_api_usage=False,
                                    status='candidate_preparation_only', emoji_version=emoji.__version__))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(collect, lang, args.root, args.chars_per_pool) for lang in args.languages.split(',')]
        results = [f.result() for f in futures]
    save(args.root / 'summary.json', [json.loads(p.read_text()) for p in sorted(args.root.glob('*.status.json'))])
    if any(r['state'] == 'failed' for r in results): raise SystemExit(1)


if __name__ == '__main__': main()
