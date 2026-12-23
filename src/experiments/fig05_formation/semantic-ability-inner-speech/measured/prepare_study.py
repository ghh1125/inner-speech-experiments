"""Build disjoint, article-level reading-comprehension and note-generation sets."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[4] / "data/downloads/race"
QUALITY = ROOT.parents[4] / "data/downloads/quality/data/v1.0.1"
SEED = "fig5g-independent-reader-v1"
COUNTS = {"QuALITY": 72, "RACE": 144}
RACE_HASH = {
    "validation": "2b3668ef8556831d174fab9cf9a7557e565a312034bce715a28e116903fa6a53",
    "test": "442e6b5f22f525811544016552b2ee7d8d1b8ef31e989132edc86e7925f94136",
}
POSITIONAL = re.compile(r"\b(?:all|none|both|either|any|two|three) of the (?:other |options? )?(?:above|below|foregoing)|\b(?:both |either )?[A-D]\s+(?:and|or)\s+[A-D]\b|\b(?:options?|choices?)\s+[A-D]\b", re.I)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def iter_rows(dataset, split):
    if dataset == "RACE":
        path = DATA / f"race-{split}.parquet"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == RACE_HASH[split]
        for row in pq.read_table(path).to_pylist():
            answer = str(row["answer"]).strip().upper()
            gold = "ABCD".index(answer) if answer in ("A", "B", "C", "D") else -1
            yield row["article"], row["example_id"], row["question"], row["options"], gold
    else:
        path = QUALITY / f"QuALITY.v1.0.1.htmlstripped.{split}"
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            for q in row["questions"]:
                label = str(q.get("gold_label", ""))
                gold = int(label) - 1 if label in ("1", "2", "3", "4") else -1
                yield row["article"], q["question_unique_id"], q["question"], q["options"], gold


def load(dataset, split, exclusions):
    docs, by_id = {}, defaultdict(dict)
    for text, source_id, question, options, gold in iter_rows(dataset, split):
        text = text.strip()
        options = [str(o).strip() for o in options]
        if gold not in range(4) or len(options) != 4 or not all(options) or len(set(map(norm, options))) != 4:
            exclusions["missing/invalid label or options"] += 1
            continue
        if not question.strip() or not text or len(text.encode()) > 65000:
            exclusions["empty question or source outside common input window"] += 1
            continue
        if any(POSITIONAL.search(o) for o in options):
            exclusions["order-dependent answer option"] += 1
            continue
        doc = digest(norm(text))
        # A repeated generic stem such as 'What is the main idea?' is a different
        # item for each article. The item key includes the four alternative answers.
        item_key = digest(norm(question) + "\n" + "\n".join(sorted(map(norm, options))))
        seen = by_id[doc]
        if item_key in seen:
            if seen[item_key] is not None and norm(seen[item_key]["options"][seen[item_key]["gold"]]) != norm(options[gold]):
                seen[item_key] = None
                exclusions["conflicting duplicate key"] += 1
            else:
                exclusions["duplicate question within article"] += 1
            continue
        docs[doc] = text
        seen[item_key] = dict(qid=digest(doc + item_key), item_key=item_key, source_id=source_id,
                              question=question.strip(), options=options, gold=gold)
    result = []
    for doc, questions in by_id.items():
        good = [q for q in questions.values() if q is not None]
        if good:
            result.append(dict(dataset=dataset, source_split=split, doc=doc, text=docs[doc],
                               questions=sorted(good, key=lambda q: q["qid"])))
    return sorted(result, key=lambda r: digest(SEED + r["doc"]))


def main():
    out = ROOT / "study"
    out.mkdir(exist_ok=True)
    manifest = {"seed": SEED, "splits": {}, "exclusions": {}}
    used_docs, used_items = set(), set()
    by_stage = defaultdict(list)
    for dataset, src_x, src_y in [("QuALITY", "train", "dev"), ("RACE", "validation", "test")]:
        for axis, source_split in (("x", src_x), ("y", src_y)):
            skips = Counter()
            docs = load(dataset, source_split, skips)
            for stage, n_docs in ((f"dev-{axis}", 10), (f"test-{axis}", COUNTS[dataset])):
                samples = []
                for record in docs:
                    if record["doc"] in used_docs:
                        continue
                    all_q = [q for q in record["questions"] if q["item_key"] not in used_items]
                    if not all_q:
                        continue
                    samples.append(dict(record, questions=all_q))
                    used_docs.add(record["doc"])
                    used_items.update(q["item_key"] for q in all_q)
                    if len(samples) == n_docs:
                        break
                assert len(samples) == n_docs, (dataset, stage, len(samples))
                by_stage[stage].extend(samples)
                manifest["splits"][stage + "/" + dataset] = {
                    "passages": len(samples), "questions": sum(len(r["questions"]) for r in samples)}
            manifest["exclusions"][dataset + "/" + source_split] = skips
    seen_ids = list(chain.from_iterable([q["qid"] for r in rows for q in r["questions"]] for rows in by_stage.values()))
    assert len(seen_ids) == len(set(seen_ids))
    for stage, records in by_stage.items():
        path = out / (stage + ".jsonl")
        payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records).encode()
        if path.exists():
            assert path.read_bytes() == payload, f"Frozen input changed: {stage}"
        else:
            path.write_bytes(payload)
        manifest[stage + "-sha256"] = hashlib.sha256(payload).hexdigest()
    dump(out / "manifest.json", manifest)
    print(json.dumps(manifest["splits"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

