"""Matched source cohorts, word classes and MiniLM analyses for Figure 4."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from src.experiments.core import DATASETS, dump, first, read, require, sha, table
from src.experiments.native import check_model, files
from src.data.corpus import corpus, processed, public_inputs
from src.experiments.fig03_utility.qa import MODELS
from src.generation.encode import encode

DOCUMENTS = {"quality": 156, "syncontextqa": 100, "longbench-v2": 27, "locomo": 10}
MINILM = "paraphrase-multilingual-MiniLM-L12-v2"


def sources(ctx, questions):
    groups = {}
    for ds in ctx.datasets():
        # Source sizes match the study design. Select before inference, independently of model success.
        matched = {}
        for item in corpus(ctx.raw, ctx.processed, ds):
            matched.setdefault(item["source_id"], item["source_text"])
        chosen = first(list(matched), min(ctx.limit or DOCUMENTS[ds], DOCUMENTS[ds]))
        require(len(chosen) == min(ctx.limit or DOCUMENTS[ds], DOCUMENTS[ds]), "Insufficient matched texts")
        bank = defaultdict(dict)
        if questions:
            # All eligible questions about a selected document, beyond the 3a question subset.
            full = processed(ctx.processed, ds) if ctx.processed else public_inputs(ctx.raw, ds)
            for r in full:
                sid = r["source_id"]
                if sid not in chosen or not r["answer"] or r["metadata"].get("category") == 5:
                    continue
                require(r["source_text"] == matched[sid] and r["id"] not in bank[sid], "Bad question linkage")
                bank[sid][r["id"]] = r["question"]
        for sid in chosen:
            groups[ds, sid] = (matched[sid], [q for _, q in sorted(bank[sid].items())])
    return groups


def load_frames(folder, ds, sid, text):
    item = read(folder / ds / (sha(sid) + ".json"))
    require(
        item["source_sha256"] == sha(text)
        and item["source_id"] == sid
        and all(isinstance(x, str) and x for x in item["frames"]),
        f"Bad source frames for {sid}",
    )
    return item["frames"]


def frames_for(ctx, pipeline, ds, sid, text):
    from src.linguistics.surface_linguistic_ud import (
        parse_ud_chunk,
        split_natural_chunks,
    )
    from src.linguistics.local_semantics import extract_proposition_frames

    folder = ctx.run / "source-frames"
    path = folder / ds / (sha(sid) + ".json")
    if ctx.frames or path.is_file():
        return load_frames(ctx.frames or folder, ds, sid, text)
    docs = []
    for chunk in split_natural_chunks(text, max_chars=20000):
        doc, _ = parse_ud_chunk(pipeline, chunk["text"], max_sentence_tokens=512)
        docs.append(doc)
    result = [f["text"] for f in extract_proposition_frames(docs)]
    dump(path, dict(source_id=sid, source_sha256=sha(text), frames=result))
    return result


def maxima(left, right):
    if not len(right):
        return np.zeros(len(left), dtype=float)
    if not len(left):
        return np.empty(0, dtype=float)
    return np.concatenate([(left[i : i + 512] @ right.T).max(axis=1) for i in range(0, len(left), 512)])


def word_changes(inputs):
    totals, documents = defaultdict(Counter), Counter()
    for item in inputs:
        k = item["dataset"], item["model"]
        documents[k] += 1
        totals[k].update({k: item[k] for k in ("word_content", "word_function", "emoji", "other_symbol")})
    shares = {}
    for key, values in totals.items():
        vector = np.array(
            [values["word_content"] + values["emoji"], values["word_function"], values["other_symbol"]]
        )
        require(vector.sum() > 0, "No classified tokens")
        shares[key] = 100 * vector / vector.sum()
    changes = []
    for (ds, name), vector in shares.items():
        if name == "Natural language":
            continue
        baseline = shares[ds, "Natural language"]
        item = dict(dataset=DATASETS[ds], model=name, documents=documents[ds, name])
        for prefix, v, unit in (
            ("natural", baseline, "pct"),
            ("inner_speech", vector, "pct"),
            ("change", vector - baseline, "pp"),
        ):
            for k, x in zip(("content_words_plus_emoji", "function_words", "other_symbols"), v):
                item[f"{prefix}_{k}_{unit}"] = round(float(x), 6)
        changes.append(item)
    return changes


def reference_tables(observations):
    counts, samples = defaultdict(list), defaultdict(list)
    lengths = defaultdict(list)
    for r in observations:
        k = r["dataset"], r["model"]
        n = r["retained_references"]
        counts[k].append((n, 1000 * n / (8 * r["bytes"])))
        if "scores" in r:
            samples[k].extend(r["scores"])
        if r["model"] == "Natural language":
            lengths[k[0]].append(r["bytes"] / 1000)
    rel, quarts = [], []
    for (ds, name), group in counts.items():
        baseline = ds, "Natural language"
        a, b = np.mean(counts[baseline], axis=0)
        q, d = np.mean(group, axis=0)
        rel.append(
            dict(
                dataset=ds,
                model=name,
                mean_propositions_per_context=q,
                mean_propositions_per_kbit=d,
                source_mean_propositions_per_context=a,
                source_mean_propositions_per_kbit=b,
                count_percent_of_source=100 * q / a if a else "",
                density_multiple_of_source=d / b if b else "",
            )
        )
        if baseline in samples:
            source = samples[baseline]
            bw = np.std(source, ddof=1) * len(source) ** (-0.2) if len(source) > 1 else ""
            x = samples[ds, name]
            lo, hi = np.quantile(x, [0.25, 0.75], method="linear") if x else ("", "")
            quarts.append(dict(dataset=ds, model=name, propositions=len(x), p25=lo, p75=hi, kde_bandwidth=bw))
    return (
        rel,
        quarts,
        [dict(dataset=d, documents=len(x), mean_input_kB=np.mean(x)) for d, x in lengths.items()],
    )


def prepare(ctx, panels):
    groups = sources(ctx, "4d" in panels)
    models = ctx.pick(MODELS)
    refs = "4c" in panels or "4d" in panels
    if "4b" in panels:
        from .wordclasses import MODELS as TAGGERS

        files([ctx.models / "upos-models" / item["file"] for item in TAGGERS.values()])
    if refs:
        if ctx.frames:
            for (ds, sid), (text, _) in groups.items():
                load_frames(ctx.frames, ds, sid, text)
        else:
            folder = ctx.models / "stanza"
            files([folder / "resources.json"])
            processors = ("tokenize", "mwt", "pos", "lemma", "depparse", "ner")
            missing = [
                name for name in processors
                if not any(p.is_file() and p.stat().st_size for p in (folder / "en" / name).glob("*.pt"))
            ]
            require(
                not missing,
                "Missing English Stanza weights for " + ", ".join(missing) + ". Repeat --prepare --with-weights.",
            )
            import stanza  # noqa: F401
        check_model(ctx.models / MINILM)
        import torch
        from transformers import AutoModel, AutoTokenizer  # noqa: F401

        require(
            ctx.device != "cuda" or torch.cuda.is_available(),
            "No CUDA device available for Figure 4. Use --device cpu or check CUDA.",
        )
    return ctx.job(
        ",".join(panels),
        f"{len(groups)} matched sources, {len(models)} writers",
        models,
        len(groups) * len(models),
        lambda: execute(ctx, panels, groups, models, refs),
    )


def execute(ctx, panels, groups, models, refs):
    if "4b" in panels:
        from .wordclasses import counts
    pipeline = None
    if refs:
        import torch

        from src.linguistics.surface_linguistic_ud import (
            babeltele_expression_units,
            load_stanza_pipeline,
        )
        from src.linguistics.local_semantics import LocalTextEncoder

        cuda = ctx.device == "cuda" or (ctx.device == "auto" and torch.cuda.is_available())
        if not ctx.frames:
            pipeline, _ = load_stanza_pipeline(ctx.models / "stanza", use_gpu=cuda)
        encoder = LocalTextEncoder(
            ctx.models / MINILM, device="cuda" if cuda else "cpu", batch_size=64, max_length=256
        )
    words, records = [], []
    for (ds, sid), (text, questions) in groups.items():
        if refs:
            frames = frames_for(ctx, pipeline, ds, sid, text)
            left = encoder.encode(frames) if frames else np.empty((0, 0))
            if "4d" in panels:
                # Missing questions are not evidence of zero similarity.
                scores = maxima(left, encoder.encode(questions)) if questions else None
        for model in [None, *models]:
            rep = encode(ctx.client, model, text) if model else text
            name = ctx.name(model) if model else "Natural language"
            if "4b" in panels:
                c = counts(rep, ctx.models / "upos-models")["counts"]
                words.append(
                    dict(
                        dataset=ds,
                        source_id_sha256=sha(sid),
                        source_sha256=sha(text),
                        model=name,
                        text_sha256=sha(rep),
                        **{
                            k: c.get(k, 0) for k in ("word_content", "word_function", "emoji", "other_symbol")
                        },
                    )
                )
            if refs:
                if model:
                    units = babeltele_expression_units(rep, dataset=ds)
                    mask = (
                        maxima(left, encoder.encode(units)) >= 0.50
                        if units
                        else np.zeros(len(frames), dtype=bool)
                    )
                else:
                    mask = np.ones(len(frames), dtype=bool)
                r = dict(
                    dataset=DATASETS[ds],
                    source_id=sid,
                    model=name,
                    bytes=len(rep.encode()),
                    source_references=len(frames),
                    retained_references=int(mask.sum()),
                )
                if "4d" in panels:
                    r["eligible_questions"] = len(questions)
                    r["scores"] = scores[mask].tolist() if scores is not None else []
                records.append(r)
    if words:
        table(ctx.out("4b") / "word-class-per-document.csv", words)
        table(ctx.out("4b") / "word-class-changes.csv", word_changes(words))
    if refs:
        rel, quarts, lengths = reference_tables(records)
        if "4c" in panels:
            table(
                ctx.out("4c") / "reference-counts-by-text.csv",
                [{k: v for k, v in r.items() if k != "scores"} for r in records],
            )
            table(ctx.out("4c") / "relative-references.csv", rel)
            table(ctx.out("4c") / "source-lengths.csv", lengths)
        if "4d" in panels:
            table(ctx.out("4d") / "quartiles.csv", quarts)
            with gzip.open(ctx.out("4d") / "similarity.jsonl.gz", "wt", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    return dict(documents=len(groups), writers=len(models))
