"""Local Universal-Dependencies analysis for NL-to-BabelTele compression.

Only the natural-language source is parsed with Stanza.  BabelTele may mix
languages, symbols, equations, and layout, so its observable realization is
measured with normalized words, abbreviations, numbers, and explicit symbolic
predicate mappings instead of forcing it through an English parser.

This stage never calls an external inference API.  Its metrics describe
linguistic compression form; semantic recoverability is evaluated separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.linguistics.surface_linguistic_analysis import (
    compression_form_signals,
    deduplicate_sources,
    numeric_anchors,
    surface_units,
)
from src.linguistics.local_semantics import (
    LocalTextEncoder,
    best_source_to_target_alignments,
    extract_named_entities,
    extract_proposition_frames,
    normalize_text,
)
from src.utils.io import iter_jsonl


ANALYSIS_VERSION = "surface-linguistic-ud-v2"
DEFAULT_STANZA_MODEL_DIR = PROJECT_ROOT / "models/stanza"
DEFAULT_ALIGNER_MODEL_DIR = PROJECT_ROOT / "models/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_ALIGNMENT_THRESHOLDS = (0.40, 0.50, 0.60)
DEFAULT_PRIMARY_ALIGNMENT_THRESHOLD = 0.50
EXECUTION_VERSION = "gpu-safe-ud-v1"

CONTENT_UPOS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})
FUNCTION_UPOS = frozenset(
    {"DET", "AUX", "ADP", "PRON", "CCONJ", "SCONJ", "PART"}
)
CLAUSAL_DEPRELS = frozenset(
    {"root", "ccomp", "xcomp", "advcl", "acl", "parataxis", "conj"}
)
ARGUMENT_DEPRELS = frozenset({"nsubj", "csubj", "obj", "iobj", "obl"})
QUALIFIER_DEPRELS = frozenset(
    {"neg", "nummod", "advmod", "amod", "mark", "aux", "cop"}
)

STANDARD_ABBREVIATIONS: dict[str, tuple[str, ...]] = {
    "approximately": ("approx",),
    "average": ("avg",),
    "department": ("dept",),
    "government": ("gov", "govt"),
    "information": ("info",),
    "maximum": ("max",),
    "minimum": ("min",),
    "number": ("no", "num"),
    "percent": ("pct", "%"),
    "percentage": ("pct", "%"),
    "quarter": ("q1", "q2", "q3", "q4", "qtr"),
    "versus": ("vs",),
}

SYMBOLIC_PREDICATES: dict[str, tuple[str, ...]] = {
    "increase": ("+", "↑", "↗"),
    "rise": ("+", "↑", "↗"),
    "grow": ("+", "↑", "↗"),
    "decrease": ("-", "−", "↓", "↘"),
    "fall": ("-", "−", "↓", "↘"),
    "decline": ("-", "−", "↓", "↘"),
    "cause": ("→", "=>", "⇒"),
    "lead": ("→", "=>", "⇒"),
    "equal": ("=",),
    "multiply": ("×", "*"),
    "divide": ("÷", "/"),
    "exceed": (">", "≥"),
}

_LATIN_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*")
_CLAUSE_BOUNDARY_PATTERN = re.compile(r"(?:[;；]+|(?<=[.!?。！？])\s+)")
_LOCOMO_SPEAKER_PATTERN = re.compile(r"^\s*([A-Za-z][\w-]{0,20}:)\s*(.*)$")


def _normalize_token(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip("._'-")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def split_natural_chunks(text: str, *, max_chars: int) -> list[dict[str, Any]]:
    """Split long NL without dropping characters, preferring paragraph/sentence ends."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if not text:
        return []
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(text):
        hard_end = min(start + max_chars, len(text))
        end = hard_end
        forced = False
        if hard_end < len(text):
            window = text[start:hard_end]
            lower = max(1, int(len(window) * 0.55))
            candidates: list[int] = []
            for pattern in (r"\n\s*\n", r"\n", r"[.!?]\s+"):
                matches = list(re.finditer(pattern, window))
                if matches:
                    candidates.append(matches[-1].end())
            usable = [offset for offset in candidates if offset >= lower]
            if usable:
                end = start + max(usable)
            else:
                forced = True
        chunks.append(
            {
                "chunk_index": len(chunks),
                "char_start": start,
                "char_end": end,
                "forced_split": forced,
                "text": text[start:end],
            }
        )
        start = end
    if "".join(chunk["text"] for chunk in chunks) != text:
        raise AssertionError("UD chunking changed the source passage.")
    return chunks


def split_oversized_sentences(
    sentences: list[list[dict[str, Any]]], raw_text: str, *, max_tokens: int = 512,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Preserve every token, bounding pathological parser sentences.

    Normal sentences are unchanged.  For oversized sentences (often CSV/code
    mistaken for prose), use original line breaks first, then punctuation,
    and only finally a token boundary.  All added boundaries are auditable;
    this bounds dependency scope and is not claimed to preserve a full tree.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    rebuilt: list[list[dict[str, Any]]] = []
    boundaries: list[dict[str, Any]] = []
    changed = 0
    for sentence_index, tokens in enumerate(sentences):
        if len(tokens) <= max_tokens:
            rebuilt.append(tokens)
            continue
        changed += 1
        cut_reasons: dict[int, str] = {}
        for index in range(1, len(tokens)):
            left = tokens[index - 1].get("end_char")
            right = tokens[index].get("start_char")
            if left is not None and right is not None and "\n" in raw_text[left:right]:
                cut_reasons[index] = "original_newline"
        native_cuts = [0, *sorted(cut_reasons), len(tokens)]
        for left, right in zip(native_cuts, native_cuts[1:]):
            start = left
            while right - start > max_tokens:
                hard_end = start + max_tokens
                punctuation = [
                    index for index in range(start + max_tokens // 2, hard_end + 1)
                    if index > start and tokens[index - 1].get("text") in {";", ",", ":", ".", "!", "?"}
                ]
                end = punctuation[-1] if punctuation else hard_end
                cut_reasons[end] = "punctuation" if punctuation else "token_limit"
                start = end
        cuts = [0, *sorted(cut_reasons), len(tokens)]
        for left, right in zip(cuts, cuts[1:]):
            rebuilt.append([{**token, "id": (index + 1,)}
                            for index, token in enumerate(tokens[left:right])])
        boundaries.extend({
            "original_sentence_index": sentence_index,
            "token_index": index,
            "char_offset": tokens[index].get("start_char"),
            "reason": reason,
        } for index, reason in sorted(cut_reasons.items()))
    if [t["text"] for s in sentences for t in s] != [t["text"] for s in rebuilt for t in s]:
        raise AssertionError("Parser sentence bounding changed input tokens.")
    return rebuilt, {
        "max_tokens": max_tokens,
        "original_max_sentence_tokens": max((len(s) for s in sentences), default=0),
        "parsed_max_sentence_tokens": max((len(s) for s in rebuilt), default=0),
        "changed_sentences": changed,
        "added_boundaries": boundaries,
    }


def parse_ud_chunk(pipeline: Any, text: str, *, max_sentence_tokens: int) -> tuple[Any, dict[str, Any]]:
    if not hasattr(pipeline, "processors"):
        return pipeline(text), {"changed_sentences": 0, "added_boundaries": []}
    import stanza

    # Pipeline(..., processors=["tokenize"]) automatically also runs MWT.
    # Split before MWT so token IDs are unexpanded and MWT is applied once.
    tokenized = pipeline.processors["tokenize"].process(text)
    sentences, audit = split_oversized_sentences(
        tokenized.to_dict(), text, max_tokens=max_sentence_tokens,
    )
    if audit["changed_sentences"]:
        tokenized = stanza.Document(sentences, text=text)
        print(f"[external-judgment-exp1][parser-boundaries] "
              f"original_max_tokens={audit['original_max_sentence_tokens']} "
              f"parsed_max_tokens={audit['parsed_max_sentence_tokens']} "
              f"added_boundaries={len(audit['added_boundaries'])}", flush=True)
    document = pipeline(tokenized, processors=["mwt", "pos", "lemma", "depparse", "ner"])
    return document, audit


def summarize_ud_documents(documents: Sequence[Any]) -> dict[str, Any]:
    """Aggregate Stanza documents into auditable UD counts and token records."""

    upos_counts: Counter[str] = Counter()
    deprel_counts: Counter[str] = Counter()
    content_words: list[dict[str, str]] = []
    function_words: list[dict[str, str]] = []
    proposition_heads: list[dict[str, str]] = []
    argument_count = 0
    qualifier_count = 0
    sentence_count = 0
    for document in documents:
        for sentence in document.sentences:
            sentence_count += 1
            for word in sentence.words:
                upos = str(word.upos or "X")
                deprel = str(word.deprel or "dep")
                base_deprel = deprel.split(":", 1)[0]
                lemma = _normalize_token(str(word.lemma or word.text or ""))
                token = str(word.text or "")
                upos_counts[upos] += 1
                deprel_counts[deprel] += 1
                item = {
                    "text": token,
                    "lemma": lemma,
                    "upos": upos,
                    "deprel": deprel,
                }
                if upos in CONTENT_UPOS:
                    content_words.append(item)
                elif upos in FUNCTION_UPOS:
                    function_words.append(item)
                if base_deprel in ARGUMENT_DEPRELS:
                    argument_count += 1
                if base_deprel in QUALIFIER_DEPRELS:
                    qualifier_count += 1
                is_clause = (
                    base_deprel in CLAUSAL_DEPRELS
                    and upos in {"VERB", "AUX", "ADJ"}
                ) or (base_deprel == "root" and upos in {"NOUN", "PROPN"})
                if is_clause:
                    proposition_heads.append(item)
    return {
        "sentence_count": sentence_count,
        "word_count": sum(upos_counts.values()),
        "upos_counts": dict(sorted(upos_counts.items())),
        "deprel_counts": dict(sorted(deprel_counts.items())),
        "content_word_count": len(content_words),
        "function_word_count": len(function_words),
        "argument_candidate_count": argument_count,
        "qualifier_candidate_count": qualifier_count,
        "proposition_candidate_count": len(proposition_heads),
        "content_words": content_words,
        "function_words": function_words,
        "proposition_heads": proposition_heads,
    }


def babeltele_expression_units(
    text: str,
    *,
    dataset: str | None = None,
) -> list[str]:
    """Segment BT according to the observable structure of each dataset family.

    The policies are registered rather than learned: narrative data uses
    sentence/clause units; compact fact and arithmetic data preserves each line
    as one atomic record; conversation data propagates the speaker label to each
    utterance unit; long documents preserve headings and list records.
    """

    name = str(dataset or "").casefold()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines and text.strip():
        lines = [text.strip()]
    if name in {"syncontextqa", "simgsm8k", "longbench-v2"}:
        return lines
    units: list[str] = []
    if name == "locomo":
        for line in lines:
            speaker = _LOCOMO_SPEAKER_PATTERN.match(line)
            if speaker:
                label, content = speaker.groups()
                pieces = [
                    piece.strip()
                    for piece in _CLAUSE_BOUNDARY_PATTERN.split(content)
                    if piece.strip()
                ]
                units.extend(f"{label} {piece}" for piece in pieces)
            else:
                units.append(line)
        return units
    for line in lines:
        units.extend(
            piece.strip()
            for piece in _CLAUSE_BOUNDARY_PATTERN.split(line)
            if piece.strip()
        )
    return units


def segmentation_policy(dataset: str | None) -> str:
    name = str(dataset or "").casefold()
    return {
        "quality": "narrative_sentence_or_semicolon_clause",
        "syncontextqa": "atomic_fact_line",
        "simgsm8k": "quantity_or_equation_line",
        "locomo": "session_header_or_speaker_labeled_utterance_clause",
        "longbench-v2": "heading_or_list_record_line",
    }.get(name, "sentence_or_semicolon_clause")


def _bt_forms(text: str) -> set[str]:
    return {
        _normalize_token(match.group(0))
        for match in _LATIN_TOKEN_PATTERN.finditer(text)
        if _normalize_token(match.group(0))
    }


def _bt_form_counts(text: str) -> Counter[str]:
    return Counter(
        _normalize_token(match.group(0))
        for match in _LATIN_TOKEN_PATTERN.finditer(text)
        if _normalize_token(match.group(0))
    )


def _consume_word_realization(
    word: dict[str, str],
    babeltele: str,
    form_counts: Counter[str],
    number_counts: Counter[str],
    symbol_counts: Counter[str],
) -> dict[str, Any] | None:
    token = _normalize_token(word.get("text", ""))
    lemma = _normalize_token(word.get("lemma", ""))
    for form in dict.fromkeys((token, lemma)):
        if form and form_counts[form] > 0:
            form_counts[form] -= 1
            return {"method": "exact_or_lemma", "matched_form": form}
    if word.get("upos") == "NUM":
        for form in dict.fromkeys((token, lemma)):
            if form and number_counts[form] > 0:
                number_counts[form] -= 1
                return {"method": "numeric", "matched_form": form}
    for abbreviation in STANDARD_ABBREVIATIONS.get(lemma, ()):
        if form_counts[abbreviation] > 0:
            form_counts[abbreviation] -= 1
            return {"method": "abbreviation", "matched_form": abbreviation}
        if symbol_counts[abbreviation] > 0:
            symbol_counts[abbreviation] -= 1
            return {"method": "abbreviation", "matched_form": abbreviation}
    if len(lemma) >= 6:
        for form in list(form_counts):
            if form_counts[form] > 0 and 3 <= len(form) < len(lemma) and lemma.startswith(form):
                form_counts[form] -= 1
                return {"method": "prefix_abbreviation", "matched_form": form}
    for symbol in SYMBOLIC_PREDICATES.get(lemma, ()):
        if symbol_counts[symbol] > 0:
            symbol_counts[symbol] -= 1
            return {"method": "symbolic_predicate", "matched_form": symbol}
    return None


def _word_realization_detail(
    word: dict[str, str], babeltele: str, forms: set[str]
) -> dict[str, Any] | None:
    token = _normalize_token(word.get("text", ""))
    lemma = _normalize_token(word.get("lemma", ""))
    for form in (token, lemma):
        if form and form in forms:
            return {"method": "exact_or_lemma", "matched_form": form}
    if word.get("upos") == "NUM":
        normalized_numbers = set(numeric_anchors(babeltele))
        if token in normalized_numbers or lemma in normalized_numbers:
            return {"method": "numeric", "matched_form": token or lemma}
    for abbreviation in STANDARD_ABBREVIATIONS.get(lemma, ()):
        if abbreviation in forms or abbreviation in babeltele:
            return {"method": "abbreviation", "matched_form": abbreviation}
    if len(lemma) >= 6:
        for form in forms:
            if 3 <= len(form) < len(lemma) and lemma.startswith(form):
                return {"method": "prefix_abbreviation", "matched_form": form}
    for symbol in SYMBOLIC_PREDICATES.get(lemma, ()):
        if symbol in babeltele:
            return {"method": "symbolic_predicate", "matched_form": symbol}
    return None


def _word_is_realized(word: dict[str, str], babeltele: str, forms: set[str]) -> str | None:
    detail = _word_realization_detail(word, babeltele, forms)
    return str(detail["method"]) if detail else None


def form_realization(ud: dict[str, Any], babeltele: str) -> dict[str, Any]:
    """Measure explicit surface realization, not semantic equivalence."""

    result: dict[str, Any] = {}
    for group in ("content_words", "function_words"):
        words = list(ud[group])
        form_counts = _bt_form_counts(babeltele)
        number_counts = Counter(numeric_anchors(babeltele))
        symbol_counts = Counter(babeltele)
        methods: Counter[str] = Counter()
        examples: list[dict[str, str]] = []
        abbreviation_source_bits = 0
        abbreviation_realized_bits = 0
        for word in words:
            detail = _consume_word_realization(
                word,
                babeltele,
                form_counts,
                number_counts,
                symbol_counts,
            )
            if detail:
                method = str(detail["method"])
                methods[method] += 1
                if method in {"abbreviation", "prefix_abbreviation"}:
                    source_form = str(word.get("lemma") or word.get("text") or "")
                    realized_form = str(detail.get("matched_form") or "")
                    abbreviation_source_bits += len(source_form.encode("utf-8")) * 8
                    abbreviation_realized_bits += len(realized_form.encode("utf-8")) * 8
                if len(examples) < 50:
                    examples.append(
                        {
                            **word,
                            "realization_method": method,
                            "matched_form": str(detail.get("matched_form") or ""),
                        }
                    )
        realized = sum(methods.values())
        label = "content" if group == "content_words" else "function"
        result[label] = {
            "source_count": len(words),
            "realized_count": realized,
            "surface_realization_rate": realized / len(words) if words else None,
            "method_counts": dict(sorted(methods.items())),
            "abbreviation_source_bits": abbreviation_source_bits,
            "abbreviation_realized_bits": abbreviation_realized_bits,
            "abbreviation_bits_saved": (
                abbreviation_source_bits - abbreviation_realized_bits
            ),
            "examples": examples,
        }
    content_rate = result["content"]["surface_realization_rate"]
    function_rate = result["function"]["surface_realization_rate"]
    result["ellipsis_gap"] = (
        content_rate - function_rate
        if content_rate is not None and function_rate is not None
        else None
    )
    return result


def _threshold_key(value: float) -> str:
    return f"{value:.2f}"


def _alignment_threshold_metrics(
    alignments: Sequence[dict[str, Any]],
    *,
    threshold: float,
    source_count: int,
    target_count: int,
    natural_bits: int,
    babeltele_bits: int,
) -> dict[str, Any]:
    supported = [
        alignment
        for alignment in alignments
        if alignment.get("cosine") is not None
        and float(alignment["cosine"]) >= threshold
        and alignment.get("target_index") is not None
    ]
    carrier_counts: Counter[int] = Counter(
        int(alignment["target_index"]) for alignment in supported
    )
    aligned_count = len(supported)
    carrier_count = len(carrier_counts)
    source_density = 1000.0 * source_count / natural_bits if natural_bits else None
    retained_density = (
        1000.0 * aligned_count / babeltele_bits if babeltele_bits else None
    )
    density_gain = (
        retained_density / source_density
        if source_density not in {None, 0.0} and retained_density is not None
        else None
    )
    return {
        "threshold": threshold,
        "source_proposition_count": source_count,
        "babeltele_unit_count": target_count,
        "aligned_source_proposition_count": aligned_count,
        "aligned_proposition_recall": aligned_count / source_count if source_count else None,
        "carrier_unit_count": carrier_count,
        "carrier_unit_rate": carrier_count / target_count if target_count else None,
        "propositions_per_carrier_unit": (
            aligned_count / carrier_count if carrier_count else None
        ),
        "multi_proposition_carrier_rate": (
            sum(count >= 2 for count in carrier_counts.values()) / carrier_count
            if carrier_count
            else None
        ),
        "source_propositions_per_nl_kbit": source_density,
        "aligned_source_propositions_per_bt_kbit": retained_density,
        "retained_proposition_density_gain": density_gain,
        "carrier_histogram": dict(sorted(Counter(carrier_counts.values()).items())),
    }


def _group_semantic_realization(
    words: Sequence[dict[str, str]],
    alignments_by_text: dict[str, dict[str, Any]],
    thresholds: Sequence[float],
    *,
    babeltele: str,
) -> dict[str, Any]:
    forms = _bt_forms(babeltele)
    rows: list[dict[str, Any]] = []
    unique_words: dict[str, dict[str, str]] = {}
    for word in words:
        normalized = normalize_text(word.get("lemma") or word.get("text") or "")
        if normalized:
            unique_words.setdefault(normalized, word)
    for normalized, word in unique_words.items():
        alignment = alignments_by_text.get(normalized, {})
        rows.append(
            {
                "explicit": _word_realization_detail(word, babeltele, forms) is not None,
                "cosine": alignment.get("cosine"),
            }
        )
    scores = [float(row["cosine"]) for row in rows if row["cosine"] is not None]
    return {
        "source_type_count": len(rows),
        "mean_best_cosine": statistics.fmean(scores) if scores else None,
        "rates_by_threshold": {
            _threshold_key(threshold): (
                sum(
                    bool(row["explicit"])
                    or (
                        row["cosine"] is not None
                        and float(row["cosine"]) >= threshold
                    )
                    for row in rows
                )
                / len(rows)
                if rows
                else None
            )
            for threshold in thresholds
        },
    }


def _entity_alignment_metrics(
    entities: Sequence[dict[str, str]],
    alignments: Sequence[dict[str, Any]],
    babeltele: str,
    thresholds: Sequence[float],
) -> dict[str, Any]:
    normalized_bt = normalize_text(babeltele)
    rows: list[dict[str, Any]] = []
    for entity, alignment in zip(entities, alignments):
        exact = bool(normalize_text(entity["text"])) and normalize_text(entity["text"]) in normalized_bt
        rows.append(
            {
                **entity,
                "exact_surface_match": exact,
                "best_bt_unit_index": alignment.get("target_index"),
                "best_bt_unit": alignment.get("target_text"),
                "best_cosine": alignment.get("cosine"),
            }
        )
    per_type: dict[str, Any] = {}
    for entity_type in sorted({row["type"] for row in rows}):
        selected = [row for row in rows if row["type"] == entity_type]
        per_type[entity_type] = {
            "source_count": len(selected),
            "exact_surface_recall": sum(row["exact_surface_match"] for row in selected) / len(selected),
            "semantic_recall_by_threshold": {
                _threshold_key(threshold): sum(
                    row["exact_surface_match"]
                    or (
                        row["best_cosine"] is not None
                        and float(row["best_cosine"]) >= threshold
                    )
                    for row in selected
                )
                / len(selected)
                for threshold in thresholds
            },
        }
    return {"source_count": len(rows), "per_type": per_type, "examples": rows[:100]}


def _operation_profile(units: Sequence[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for unit in units:
        counts.update(
            {str(item["label"]) for item in compression_form_signals("", unit)}
        )
    return {
        "unit_count": len(units),
        "unit_counts_by_operation": dict(sorted(counts.items())),
        "unit_rates_by_operation": {
            name: count / len(units) if units else None
            for name, count in sorted(counts.items())
        },
    }


def analyze_record(
    record: dict[str, Any],
    *,
    pipeline: Any,
    encoder: Any,
    alignment_thresholds: Sequence[float],
    primary_alignment_threshold: float,
    max_chunk_chars: int,
    stanza_version: str,
    max_sentence_tokens: int = 512,
    target_field: str = "babeltele_text",
) -> dict[str, Any]:
    started = time.perf_counter()
    source_id = str(record.get("source_id") or record.get("id") or "")
    natural = str(record.get("source_text") or "")
    babeltele = str(record.get(target_field) or "")
    if not natural.strip() or not babeltele.strip():
        raise ValueError(f"UD analysis requires non-empty NL and {target_field} text.")
    chunks = split_natural_chunks(natural, max_chars=max_chunk_chars)
    documents, parser_audits = [], []
    print(f"[external-judgment-exp1][start] source={source_id} chunks={len(chunks)} "
          f"stanza_device={getattr(pipeline, 'device', 'test')} "
          f"alignment_device={getattr(encoder, 'device', 'test')}", flush=True)
    for chunk in chunks:
        chunk_started = time.perf_counter()
        print(f"[external-judgment-exp1][ud] source={source_id} "
              f"chunk={chunk['chunk_index'] + 1}/{len(chunks)}", flush=True)
        document, audit = parse_ud_chunk(
            pipeline, chunk["text"], max_sentence_tokens=max_sentence_tokens,
        )
        documents.append(document)
        parser_audits.append({**audit, "chunk_index": chunk["chunk_index"],
                              "source_char_start": chunk["char_start"]})
        print(f"[external-judgment-exp1][ud-done] source={source_id} "
              f"chunk={chunk['chunk_index'] + 1} seconds={time.perf_counter() - chunk_started:.2f}", flush=True)
    print(f"[external-judgment-exp1][extract-and-align] source={source_id}", flush=True)
    ud = summarize_ud_documents(documents)
    proposition_frames = extract_proposition_frames(documents)
    named_entities = extract_named_entities(documents)
    realization = form_realization(ud, babeltele)
    bt_units = babeltele_expression_units(
        babeltele,
        dataset=str(record.get("dataset") or ""),
    )
    proposition_alignments, _ = best_source_to_target_alignments(
        [frame["text"] for frame in proposition_frames],
        bt_units,
        encoder,
    )
    unique_word_texts = sorted(
        {
            normalize_text(word.get("lemma") or word.get("text") or "")
            for group in (ud["content_words"], ud["function_words"])
            for word in group
            if normalize_text(word.get("lemma") or word.get("text") or "")
        }
    )
    word_alignments, _ = best_source_to_target_alignments(
        unique_word_texts,
        bt_units,
        encoder,
    )
    word_alignment_lookup = {
        str(alignment["source_text"]): alignment for alignment in word_alignments
    }
    entity_alignments, _ = best_source_to_target_alignments(
        [entity["text"] for entity in named_entities],
        bt_units,
        encoder,
    )
    proposition_count = len(proposition_frames)
    natural_bits = len(natural.encode("utf-8")) * 8
    babeltele_bits = len(babeltele.encode("utf-8")) * 8
    threshold_metrics = {
        _threshold_key(threshold): _alignment_threshold_metrics(
            proposition_alignments,
            threshold=threshold,
            source_count=proposition_count,
            target_count=len(bt_units),
            natural_bits=natural_bits,
            babeltele_bits=babeltele_bits,
        )
        for threshold in alignment_thresholds
    }
    compact_ud = {
        key: value
        for key, value in ud.items()
        if key not in {"content_words", "function_words", "proposition_heads"}
    }
    primary_key = _threshold_key(primary_alignment_threshold)
    return {
        "analysis_version": ANALYSIS_VERSION,
        "comparison": (
            "nl_vs_bt" if target_field == "babeltele_text" else "nl_vs_recovered"
        ),
        "comparison_target_field": target_field,
        "status": "ok",
        "execution_version": EXECUTION_VERSION,
        "runtime": {
            "stanza_device": str(getattr(pipeline, "device", "test")),
            "alignment_device": str(getattr(encoder, "device", "test")),
            "parser_sentence_audit": parser_audits,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "id": str(record.get("source_id") or record.get("id") or ""),
        "source_id": str(record.get("source_id") or record.get("id") or ""),
        "dataset": record.get("dataset"),
        "generator_model": record.get("generator_model")
        or record.get("generator_alias"),
        "source_sha256": _sha256(natural),
        "babeltele_sha256": _sha256(babeltele),
        "stanza_version": stanza_version,
        "chunk_count": len(chunks),
        "forced_split_count": sum(bool(chunk["forced_split"]) for chunk in chunks),
        "ud": compact_ud,
        "surface_realization": realization,
        "multilingual_lexeme_type_alignment": {
            "content": _group_semantic_realization(
                ud["content_words"],
                word_alignment_lookup,
                alignment_thresholds,
                babeltele=babeltele,
            ),
            "function": _group_semantic_realization(
                ud["function_words"],
                word_alignment_lookup,
                alignment_thresholds,
                babeltele=babeltele,
            ),
        },
        "named_entity_retention": _entity_alignment_metrics(
            named_entities,
            entity_alignments,
            babeltele,
            alignment_thresholds,
        ),
        "compression_operation_profile": _operation_profile(bt_units),
        "babeltele_expression_unit_count": len(bt_units),
        "babeltele_segmentation_policy": segmentation_policy(record.get("dataset")),
        "proposition_frames": proposition_frames,
        "proposition_to_bt_alignments": proposition_alignments,
        "proposition_alignment_by_threshold": threshold_metrics,
        "primary_alignment_threshold": primary_alignment_threshold,
        "primary_proposition_metrics": threshold_metrics[primary_key],
        "metric_scope": {
            "surface_realization_is_not_semantic_retention": True,
            "fusion_is_alignment_supported_many_to_one": True,
            "bt_density_counts_only_aligned_source_propositions": True,
            "threshold_sensitivity_is_saved": True,
        },
    }


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _mean(values: Iterable[float]) -> float | None:
    selected = [value for value in values if math.isfinite(value)]
    return statistics.fmean(selected) if selected else None


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        latest[str(record.get("source_id") or record.get("id") or "")] = record
    ok = [record for record in latest.values() if record.get("status") == "ok"]
    metrics = {
        "content_surface_realization_rate": _mean(
            float(record["surface_realization"]["content"]["surface_realization_rate"])
            for record in ok
            if record["surface_realization"]["content"]["surface_realization_rate"]
            is not None
        ),
        "function_surface_realization_rate": _mean(
            float(record["surface_realization"]["function"]["surface_realization_rate"])
            for record in ok
            if record["surface_realization"]["function"]["surface_realization_rate"]
            is not None
        ),
        "ellipsis_gap": _mean(
            float(record["surface_realization"]["ellipsis_gap"])
            for record in ok
            if record["surface_realization"]["ellipsis_gap"] is not None
        ),
    }
    auxiliary_metrics = {
        "content_lexeme_type_alignment_rate": _mean(
            float(record["multilingual_lexeme_type_alignment"]["content"]["rates_by_threshold"][_threshold_key(record["primary_alignment_threshold"])])
            for record in ok
            if record["multilingual_lexeme_type_alignment"]["content"]["rates_by_threshold"][_threshold_key(record["primary_alignment_threshold"])] is not None
        ),
        "function_lexeme_type_alignment_rate": _mean(
            float(record["multilingual_lexeme_type_alignment"]["function"]["rates_by_threshold"][_threshold_key(record["primary_alignment_threshold"])])
            for record in ok
            if record["multilingual_lexeme_type_alignment"]["function"]["rates_by_threshold"][_threshold_key(record["primary_alignment_threshold"])] is not None
        ),
    }
    metrics.update(
        {
        "aligned_proposition_recall": _mean(
            float(record["primary_proposition_metrics"]["aligned_proposition_recall"])
            for record in ok
            if record["primary_proposition_metrics"]["aligned_proposition_recall"] is not None
        ),
        "propositions_per_carrier_unit": _mean(
            float(record["primary_proposition_metrics"]["propositions_per_carrier_unit"])
            for record in ok
            if record["primary_proposition_metrics"]["propositions_per_carrier_unit"] is not None
        ),
        "retained_proposition_density_gain": _mean(
            float(record["primary_proposition_metrics"]["retained_proposition_density_gain"])
            for record in ok
            if record["primary_proposition_metrics"]["retained_proposition_density_gain"] is not None
        ),
        }
    )
    return {
        "analysis_version": ANALYSIS_VERSION,
        "dataset": ok[0].get("dataset") if ok else None,
        "source_records": len(latest),
        "successful_records": len(ok),
        "error_records": sum(record.get("status") == "error" for record in latest.values()),
        "forced_split_records": sum(bool(record.get("forced_split_count")) for record in ok),
        "parser_runtime_audit": {
            "execution_versions": dict(Counter(record.get("execution_version", "legacy") for record in ok)),
            "records_with_extra_sentence_boundaries": sum(
                any(chunk.get("changed_sentences", 0) for chunk in record.get("runtime", {}).get("parser_sentence_audit", []))
                for record in ok
            ),
            "added_boundary_reasons": dict(Counter(
                boundary["reason"] for record in ok
                for chunk in record.get("runtime", {}).get("parser_sentence_audit", [])
                for boundary in chunk.get("added_boundaries", [])
            )),
        },
        "metrics": metrics,
        "auxiliary_metrics": auxiliary_metrics,
        "confidence_intervals": "not computed by registered design",
        "api_calls": 0,
    }


def _write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for name, value in summary["metrics"].items():
            writer.writerow([name, value])


def _completed_sources(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(record.get("source_id"))
        for record in iter_jsonl(path)
        if record.get("analysis_version") == ANALYSIS_VERSION
        and record.get("status") == "ok"
    }


def load_stanza_pipeline(model_dir: Path, *, use_gpu: bool) -> tuple[Any, str]:
    try:
        import stanza
    except ImportError as exc:
        raise RuntimeError("Install stanza before running UD analysis.") from exc
    if use_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("--use-gpu requires CUDA; refusing silent CPU fallback.")
    pipeline = stanza.Pipeline(
        lang="en",
        processors="tokenize,mwt,pos,lemma,depparse,ner",
        model_dir=str(model_dir.expanduser().resolve()),
        use_gpu=use_gpu,
        device="cuda" if use_gpu else "cpu",
        depparse_batch_size=1000,
        download_method=None,
        verbose=False,
    )
    return pipeline, str(stanza.__version__)


def run(args: argparse.Namespace) -> None:
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    records = deduplicate_sources(iter_jsonl(input_path))
    datasets = {str(record.get("dataset") or "unknown") for record in records}
    if len(datasets) != 1:
        raise ValueError(f"One UD run must contain one dataset, got {datasets}.")
    completed = _completed_sources(output_path)
    pending = [
        record
        for record in records
        if str(record.get("source_id") or record.get("id") or "") not in completed
    ]
    if args.limit is not None:
        pending = pending[: args.limit]
    pipeline, stanza_version = load_stanza_pipeline(
        args.stanza_model_dir,
        use_gpu=args.use_gpu,
    )
    encoder = LocalTextEncoder(
        args.aligner_model_dir,
        device=args.device,
        batch_size=args.aligner_batch_size,
        max_length=args.aligner_max_length,
    )
    progress = tqdm(pending, desc=f"UD/{next(iter(datasets))}", unit="context")
    for record in progress:
        source_id = str(record.get("source_id") or record.get("id") or "")
        try:
            result = analyze_record(
                record,
                pipeline=pipeline,
                encoder=encoder,
                alignment_thresholds=args.alignment_thresholds,
                primary_alignment_threshold=args.primary_alignment_threshold,
                max_chunk_chars=args.max_chunk_characters,
                stanza_version=stanza_version,
                max_sentence_tokens=args.max_sentence_tokens,
                target_field=args.target_field,
            )
        except Exception as exc:
            if args.fail_fast:
                raise
            result = {
                "analysis_version": ANALYSIS_VERSION,
                "status": "error",
                "id": source_id,
                "source_id": source_id,
                "dataset": record.get("dataset"),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        _append_jsonl(output_path, result)
    all_records = list(iter_jsonl(output_path)) if output_path.exists() else []
    summary = summarize(all_records)
    summary.update(
        {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "stanza_model_dir": str(args.stanza_model_dir.expanduser().resolve()),
            "stanza_version": stanza_version,
            "use_gpu": args.use_gpu,
            "aligner_model_dir": str(args.aligner_model_dir.expanduser().resolve()),
            "aligner_device": args.device,
            "alignment_thresholds": args.alignment_thresholds,
            "primary_alignment_threshold": args.primary_alignment_threshold,
            "max_chunk_characters": args.max_chunk_characters,
            "max_sentence_tokens": args.max_sentence_tokens,
            "execution_version": EXECUTION_VERSION,
            "comparison": (
                "nl_vs_bt"
                if args.target_field == "babeltele_text"
                else "nl_vs_recovered"
            ),
            "comparison_target_field": args.target_field,
            "length_and_density_interpretation": (
                "BT compression density"
                if args.target_field == "babeltele_text"
                else "BT-to-English readable translation length and density relative to source NL"
            ),
        }
    )
    summary_path = args.summary or output_path.with_suffix(".summary.json")
    _write_json(summary_path, summary)
    _write_summary_csv(summary_path.with_suffix(".csv"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local Stanza UD analysis for NL-to-BabelTele compression."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--stanza-model-dir", type=Path, default=DEFAULT_STANZA_MODEL_DIR)
    parser.add_argument("--aligner-model-dir", type=Path, default=DEFAULT_ALIGNER_MODEL_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aligner-batch-size", type=int, default=64)
    parser.add_argument("--aligner-max-length", type=int, default=256)
    parser.add_argument(
        "--alignment-thresholds",
        type=lambda value: tuple(float(item) for item in value.split(",")),
        default=DEFAULT_ALIGNMENT_THRESHOLDS,
    )
    parser.add_argument(
        "--primary-alignment-threshold",
        type=float,
        default=DEFAULT_PRIMARY_ALIGNMENT_THRESHOLD,
    )
    parser.add_argument("--max-chunk-characters", type=int, default=20000)
    parser.add_argument("--max-sentence-tokens", type=int, default=512)
    parser.add_argument(
        "--target-field",
        choices=("babeltele_text", "recovered_text"),
        default="babeltele_text",
        help="Align NL linguistic units to BabelTele or independently recovered text.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")
    if args.primary_alignment_threshold not in args.alignment_thresholds:
        raise ValueError("Primary alignment threshold must be included in threshold list.")
    if not all(-1.0 <= value <= 1.0 for value in args.alignment_thresholds):
        raise ValueError("Alignment thresholds must lie in [-1, 1].")
    run(args)


if __name__ == "__main__":
    main()
