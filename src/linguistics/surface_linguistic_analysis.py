"""Language-neutral surface analysis for paired NL and BabelTele contexts.

This module deliberately avoids hidden states, model gradients, and embedding
similarity.  It measures only observable properties of the paired texts and
prepares a deterministic sample for proposition-level linguistic annotation.

The automatic metrics are descriptive.  Exact-form overlap is not semantic
equivalence, and script switching is not semantic loss.  Proposition retention
must be established from the separately audited annotation sample.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.experiment_paths import ExperimentIdentity
from src.utils.io import iter_jsonl, write_jsonl


ANALYSIS_VERSION = "surface-linguistic-analysis-v2"
ANNOTATION_SCHEMA_VERSION = "surface-linguistic-annotation-v1"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "linguistics"

DATASET_ANNOTATION_FOCUS = {
    "quality": (
        "narrative events, participant roles, temporal/causal links, negation, "
        "and discourse order"
    ),
    "syncontextqa": (
        "atomic entity-relation facts, attributes, predicates, and argument roles"
    ),
    "simgsm8k": (
        "quantities, units, arithmetic relations, comparison, and operator recoding"
    ),
    "locomo": (
        "speaker attribution, session/time anchors, events, relations, and coreference"
    ),
    "longbench-v2": (
        "section hierarchy, definitions, claims, evidence relations, and cross-section links"
    ),
}

_NUMBER_PATTERN = re.compile(
    r"(?<![\w])[-+]?\d+(?:[.,:/-]\d+)*(?:%|[A-Za-z]+)?(?![\w])"
)
_LATIN_WORD_PATTERN = re.compile(
    r"[A-Za-z0-9]+(?:[._:/+\-'’][A-Za-z0-9]+)*"
)
_SENTENCE_BOUNDARIES = frozenset(".!?。！？")
_STRUCTURAL_SYMBOLS = frozenset(
    "=:+×÷/|@#<>≤≥¬±→⇒⇢↔∴∵&%$*{}[]()【】（）《》「」『』"
)
_LIST_MARKER_PATTERN = re.compile(
    r"(?m)^\s*(?:[-*•‣▪◦]|\d+[.)]|[A-Za-z][.)]|\[[^\]\n]{1,24}\])\s*"
)
_KEY_VALUE_PATTERN = re.compile(
    r"(?:^|[\s;|\[])\s*[A-Za-z_\u3400-\u9fff][\w\-\u3400-\u9fff]{0,30}\s*[:=]",
    flags=re.MULTILINE,
)
_RELATION_SYMBOL_PATTERN = re.compile(r"(?:→|⇒|⇢|↔|<-|->|=>|≤|≥|≠)")
_MATH_FORMULA_PATTERN = re.compile(
    r"(?:\d(?:[\d.,]*\d)?\s*(?:[+\-×÷*/=<>≤≥])\s*"
    r"(?:[$€£¥₹]?\s*)?\d)"
)
_SESSION_SPEAKER_PATTERN = re.compile(
    r"(?im)(?:^|\n)\s*(?:\[(?:s\d+|session[^\]]*|spkr[^\]]*|speaker[^\]]*)\]|"
    r"(?:speaker|session|spkr)[ _-]*\w+\s*:|\d{4}[-/]\d{1,2}[-/]\d{1,2})"
)
_HIERARCHY_PATTERN = re.compile(
    r"(?im)^\s*(?:part|chapter|section|article|appendix|book|title)\s+"
    r"(?:[ivxlcdm]+|\d+|[a-z])\b"
)
_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:[A-Z]{2,8}|Q[1-4]|QoQ|YoY|MoM|[A-Za-z]{1,5}\.)\b"
)
_LATIN_FUNCTION_WORDS = frozenset(
    "a an the this that these those am is are was were be been being have has had "
    "do does did of to in on at by for from with and or but if because while as "
    "who which whose it its he she they them their his her we our you your".split()
)


def _script_of(char: str) -> str:
    """Return a coarse Unicode script class used only for surface auditing."""

    if char.isdigit():
        return "digit"
    codepoint = ord(char)
    if 0x3400 <= codepoint <= 0x4DBF or 0x4E00 <= codepoint <= 0x9FFF:
        return "han"
    if 0x3040 <= codepoint <= 0x309F:
        return "hiragana"
    if 0x30A0 <= codepoint <= 0x30FF:
        return "katakana"
    name = unicodedata.name(char, "")
    for needle, label in (
        ("LATIN", "latin"),
        ("CYRILLIC", "cyrillic"),
        ("ARABIC", "arabic"),
        ("DEVANAGARI", "devanagari"),
    ):
        if needle in name:
            return label
    if char.isalpha():
        return "other_letter"
    return "non_letter"


def script_profile(text: str) -> dict[str, Any]:
    """Count visible letters and digits by coarse writing-system class."""

    counts: Counter[str] = Counter()
    for char in text:
        script = _script_of(char)
        if script != "non_letter":
            counts[script] += 1
    total = sum(counts.values())
    shares = {
        name: (count / total if total else 0.0)
        for name, count in sorted(counts.items())
    }
    letter_counts = {
        name: count for name, count in counts.items() if name != "digit"
    }
    dominant = (
        max(letter_counts, key=letter_counts.get) if letter_counts else "none"
    )
    return {
        "counts": dict(sorted(counts.items())),
        "shares": shares,
        "dominant_letter_script": dominant,
    }


def _flush_buffer(buffer: list[str], tokens: list[str]) -> None:
    if buffer:
        tokens.append("".join(buffer))
        buffer.clear()


def surface_units(text: str) -> list[str]:
    """Tokenize without assuming that BabelTele follows one language.

    Latin-like alphanumeric spans are grouped. Han, Hiragana, and Katakana are
    kept as individual visible units because whitespace cannot be assumed to
    mark word boundaries. Punctuation and symbols are also individual units.
    These are *surface units*, not tokens from any inference-model tokenizer.
    """

    tokens: list[str] = []
    buffer: list[str] = []
    buffer_script: str | None = None
    for char in text:
        if char.isspace():
            _flush_buffer(buffer, tokens)
            buffer_script = None
            continue
        script = _script_of(char)
        category = unicodedata.category(char)
        if script in {"han", "hiragana", "katakana"}:
            _flush_buffer(buffer, tokens)
            buffer_script = None
            tokens.append(char)
        elif category.startswith(("P", "S")):
            _flush_buffer(buffer, tokens)
            buffer_script = None
            tokens.append(char)
        elif char.isalnum() or char in {"_", "'", "’", "-"}:
            if buffer and script != buffer_script:
                _flush_buffer(buffer, tokens)
            buffer.append(char)
            buffer_script = script
        else:
            _flush_buffer(buffer, tokens)
            buffer_script = None
            tokens.append(char)
    _flush_buffer(buffer, tokens)
    return tokens


def _cjk_bigrams(text: str) -> list[str]:
    runs: list[list[str]] = []
    current: list[str] = []
    for char in text:
        if _script_of(char) in {"han", "hiragana", "katakana"}:
            current.append(char)
        else:
            if current:
                runs.append(current)
                current = []
    if current:
        runs.append(current)
    return [
        "".join(run[index : index + 2]).casefold()
        for run in runs
        for index in range(len(run) - 1)
    ]


def lexical_anchors(text: str) -> list[str]:
    """Extract exact-form anchors without interpreting them as semantics."""

    latin = [match.casefold() for match in _LATIN_WORD_PATTERN.findall(text)]
    return [token for token in latin if len(token) >= 2 or token.isdigit()] + _cjk_bigrams(text)


def numeric_anchors(text: str) -> list[str]:
    """Extract numbers, dates, percentages, and compact numeric units."""

    return [match.casefold().replace(",", "") for match in _NUMBER_PATTERN.findall(text)]


def _multiset_overlap(
    reference: Sequence[str], candidate: Sequence[str]
) -> dict[str, float | int | None]:
    reference_counts = Counter(reference)
    candidate_counts = Counter(candidate)
    overlap = sum((reference_counts & candidate_counts).values())
    recall = overlap / len(reference) if reference else None
    precision = overlap / len(candidate) if candidate else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = None if precision is None or recall is None else 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "overlap_count": overlap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _inversion_count(values: Sequence[int]) -> int:
    if not values:
        return 0
    size = max(values) + 2
    tree = [0] * (size + 1)

    def query(index: int) -> int:
        total = 0
        index += 1
        while index > 0:
            total += tree[index]
            index -= index & -index
        return total

    def update(index: int) -> None:
        index += 1
        while index < len(tree):
            tree[index] += 1
            index += index & -index

    inversions = 0
    for seen, value in enumerate(values):
        inversions += seen - query(value)
        update(value)
    return inversions


def unique_anchor_order(
    natural_anchors: Sequence[str], babeltele_anchors: Sequence[str]
) -> dict[str, float | int | None]:
    """Measure order only for anchors occurring once in both texts."""

    natural_counts = Counter(natural_anchors)
    babeltele_counts = Counter(babeltele_anchors)
    babeltele_positions = {
        token: index
        for index, token in enumerate(babeltele_anchors)
        if babeltele_counts[token] == 1 and natural_counts[token] == 1
    }
    positions = [
        babeltele_positions[token]
        for token in natural_anchors
        if natural_counts[token] == 1 and token in babeltele_positions
    ]
    count = len(positions)
    if count < 2:
        return {"comparable_anchor_count": count, "kendall_tau": None}
    inversions = _inversion_count(positions)
    pair_count = count * (count - 1) / 2
    tau = 1.0 - 2.0 * inversions / pair_count
    return {"comparable_anchor_count": count, "kendall_tau": tau}


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def describe_text(text: str) -> dict[str, Any]:
    visible_chars = sum(not char.isspace() for char in text)
    units = surface_units(text)
    structural_symbols = sum(char in _STRUCTURAL_SYMBOLS for char in text)
    return {
        "characters": len(text),
        "visible_characters": visible_chars,
        "utf8_bytes": len(text.encode("utf-8")),
        "utf8_bits": len(text.encode("utf-8")) * 8,
        "surface_units": len(units),
        "line_count": len(text.splitlines()) if text else 0,
        "sentence_boundary_count": sum(char in _SENTENCE_BOUNDARIES for char in text),
        "structural_symbol_count": structural_symbols,
        "structural_symbols_per_100_visible_chars": (
            100.0 * structural_symbols / visible_chars if visible_chars else 0.0
        ),
        "list_marker_count": len(_LIST_MARKER_PATTERN.findall(text)),
        "script": script_profile(text),
    }


def compression_form_signals(
    natural_text: str,
    babeltele_text: str,
) -> list[dict[str, Any]]:
    """Detect auditable surface-form candidates without semantic judgment."""

    description = describe_text(babeltele_text)
    forms: list[dict[str, Any]] = []

    def add(label: str, evidence: dict[str, Any]) -> None:
        forms.append({"label": label, "evidence": evidence})

    abbreviation_count = len(_ABBREVIATION_PATTERN.findall(babeltele_text))
    if abbreviation_count:
        add("LEXICAL_ABBREVIATION", {"match_count": abbreviation_count})

    key_value_count = len(_KEY_VALUE_PATTERN.findall(babeltele_text))
    if key_value_count:
        add("KEY_VALUE", {"match_count": key_value_count})

    relation_count = len(_RELATION_SYMBOL_PATTERN.findall(babeltele_text))
    if relation_count:
        add("RELATIONAL_SYMBOL", {"match_count": relation_count})

    formula_count = len(_MATH_FORMULA_PATTERN.findall(babeltele_text))
    if formula_count:
        add("MATHEMATICAL_FORMULA", {"match_count": formula_count})

    session_count = len(_SESSION_SPEAKER_PATTERN.findall(babeltele_text))
    if session_count:
        add("TIMELINE_OR_SPEAKER_LOG", {"match_count": session_count})

    list_count = int(description["list_marker_count"])
    hierarchy_count = len(_HIERARCHY_PATTERN.findall(babeltele_text))
    if list_count >= 2 or hierarchy_count:
        add(
            "HIERARCHICAL_OUTLINE",
            {"list_marker_count": list_count, "heading_count": hierarchy_count},
        )

    script_counts = description["script"]["counts"]
    active_letter_scripts = [
        script
        for script, count in script_counts.items()
        if script != "digit" and count >= 2
    ]
    if len(active_letter_scripts) >= 2:
        add("CODE_SWITCHING", {"scripts": sorted(active_letter_scripts)})

    latin_words = [token.casefold() for token in _LATIN_WORD_PATTERN.findall(babeltele_text)]
    function_count = sum(token in _LATIN_FUNCTION_WORDS for token in latin_words)
    function_share = function_count / len(latin_words) if latin_words else None
    if len(latin_words) >= 5 and function_share is not None and function_share <= 0.10:
        add(
            "TELEGRAPHIC_FRAGMENT_CANDIDATE",
            {
                "latin_word_count": len(latin_words),
                "function_word_share": function_share,
            },
        )

    natural_visible = sum(not char.isspace() for char in natural_text)
    babeltele_visible = int(description["visible_characters"])
    visible_retention = babeltele_visible / natural_visible if natural_visible else None
    if (
        visible_retention is not None
        and visible_retention <= 0.02
        and babeltele_visible <= 80
    ):
        add(
            "DEGENERATE_OUTPUT_CANDIDATE",
            {
                "visible_character_retention": visible_retention,
                "babeltele_visible_characters": babeltele_visible,
            },
        )

    if not forms and int(description["sentence_boundary_count"]) > 0:
        add(
            "NATURAL_LANGUAGE_SUMMARY",
            {"sentence_boundary_count": description["sentence_boundary_count"]},
        )
    return forms


def analyze_pair(
    record: dict[str, Any],
    *,
    target_field: str = "babeltele_text",
) -> dict[str, Any]:
    natural = str(record.get("source_text") or "")
    target = str(record.get(target_field) or "")
    if not natural.strip() or not target.strip():
        raise ValueError(f"Empty paired text for source {record.get('source_id')!r}.")

    natural_description = describe_text(natural)
    target_description = describe_text(target)
    natural_lexical = lexical_anchors(natural)
    target_lexical = lexical_anchors(target)
    natural_numeric = numeric_anchors(natural)
    target_numeric = numeric_anchors(target)
    exact_overlap = _multiset_overlap(natural_lexical, target_lexical)
    numeric_overlap = _multiset_overlap(natural_numeric, target_numeric)
    order = unique_anchor_order(natural_lexical, target_lexical)

    compression: dict[str, float | None] = {}
    for name in ("characters", "visible_characters", "utf8_bytes", "surface_units"):
        retention = _ratio(target_description[name], natural_description[name])
        compression[f"{name}_retention_ratio"] = retention
        compression[f"{name}_compression_rate"] = (
            1.0 - retention if retention is not None else None
        )

    natural_script = natural_description["script"]["dominant_letter_script"]
    target_script = target_description["script"]["dominant_letter_script"]
    comparison_name = (
        "nl_vs_bt" if target_field == "babeltele_text" else "nl_vs_recovered"
    )
    return {
        "analysis_version": ANALYSIS_VERSION,
        "comparison": comparison_name,
        "comparison_target_field": target_field,
        "id": str(record.get("id") or record.get("source_id") or "unknown"),
        "source_id": str(record.get("source_id") or record.get("id") or "unknown"),
        "dataset": str(record.get("dataset") or "unknown"),
        "generator_model": str(
            record.get("generator_model")
            or record.get("generator_alias")
            or "unknown"
        ),
        "natural": natural_description,
        "target": target_description,
        # Retained for compatibility with existing result readers. The
        # comparison_target_field above is authoritative for new runs.
        "babeltele": target_description,
        "compression": compression,
        "exact_form_overlap": exact_overlap,
        "numeric_form_overlap": numeric_overlap,
        "exact_unique_anchor_order": order,
        "surface_change": {
            "dominant_script_changed": natural_script != target_script,
            "natural_dominant_script": natural_script,
            "target_dominant_script": target_script,
            "babeltele_dominant_script": target_script,
            "structural_symbol_density_delta": (
                target_description["structural_symbols_per_100_visible_chars"]
                - natural_description["structural_symbols_per_100_visible_chars"]
            ),
        },
        "compression_form_signals": compression_form_signals(natural, target),
    }


def deduplicate_sources(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one paired context per source and reject inconsistent duplicates."""

    unique: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("status") not in {None, "ok"}:
            continue
        metadata = record.get("metadata")
        if isinstance(metadata, dict) and metadata.get("compression_eligible") is False:
            continue
        source_id = str(record.get("source_id") or record.get("id") or "")
        if not source_id:
            raise ValueError("Every paired row must contain source_id or id.")
        if source_id in unique:
            previous = unique[source_id]
            for field in ("source_text", "babeltele_text"):
                if str(previous.get(field) or "") != str(record.get(field) or ""):
                    raise ValueError(
                        f"Inconsistent {field} across duplicate source {source_id!r}."
                    )
            continue
        unique[source_id] = record
    return list(unique.values())


_SUMMARY_FIELDS = {
    "character_retention_ratio": ("compression", "characters_retention_ratio"),
    "utf8_byte_retention_ratio": ("compression", "utf8_bytes_retention_ratio"),
    "surface_unit_retention_ratio": ("compression", "surface_units_retention_ratio"),
    "exact_form_recall": ("exact_form_overlap", "recall"),
    "exact_form_precision": ("exact_form_overlap", "precision"),
    "numeric_form_recall": ("numeric_form_overlap", "recall"),
    "unique_anchor_order_tau": ("exact_unique_anchor_order", "kendall_tau"),
    "structural_symbol_density_delta": (
        "surface_change",
        "structural_symbol_density_delta",
    ),
}


def _nested_value(record: dict[str, Any], path: Sequence[str]) -> float | None:
    value: Any = record
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def bootstrap_mean(
    values: Sequence[float], *, samples: int, seed: int
) -> dict[str, float | int | None]:
    """Return registered raw descriptives without resampling intervals.

    ``samples`` and ``seed`` remain in the signature so old launch scripts and
    audit notebooks do not break.  The external semantic-consistency protocol
    explicitly reports observed sample sizes and values without bootstrap CIs.
    """

    if not values:
        return {"n": 0, "mean": None, "median": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
    }


def summarize_results(
    results: Sequence[dict[str, Any]], *, bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for offset, (name, path) in enumerate(_SUMMARY_FIELDS.items()):
        values = [
            value
            for record in results
            if (value := _nested_value(record, path)) is not None
        ]
        metrics[name] = bootstrap_mean(
            values,
            samples=bootstrap_samples,
            seed=seed + offset,
        )
    script_changes = [
        bool(record["surface_change"]["dominant_script_changed"])
        for record in results
    ]
    metrics["dominant_script_change_rate"] = bootstrap_mean(
        [float(value) for value in script_changes],
        samples=bootstrap_samples,
        seed=seed + len(_SUMMARY_FIELDS),
    )
    form_counts: Counter[str] = Counter()
    for record in results:
        form_counts.update(
            str(form["label"])
            for form in record.get("compression_form_signals", [])
        )
    return {
        "analysis_version": ANALYSIS_VERSION,
        "analysis_scope": "observable paired text only; no hidden states or embeddings",
        "statistical_unit": "one unique source/context",
        "confidence_intervals": "not computed by registered design",
        "source_count": len(results),
        "metrics": metrics,
        "form_prevalence": {
            label: {
                "context_count": count,
                "context_share": count / len(results) if results else None,
            }
            for label, count in sorted(form_counts.items())
        },
        "evidence_boundary": {
            "exact_form_overlap_is_not_semantic_equivalence": True,
            "script_change_is_not_semantic_loss": True,
            "proposition_retention_requires_audited_annotation": True,
        },
    }


def select_annotation_sample(
    records: Sequence[dict[str, Any]],
    results: Sequence[dict[str, Any]],
    *,
    size: int,
) -> list[dict[str, Any]]:
    """Select deterministic coverage across compression and source length."""

    if size <= 0 or not records:
        return []
    result_by_source = {record["source_id"]: record for record in results}
    ordered = sorted(
        records,
        key=lambda record: (
            float(
                result_by_source[str(record.get("source_id") or record.get("id"))][
                    "compression"
                ]["utf8_bytes_retention_ratio"]
            ),
            len(str(record.get("source_text") or "")),
            str(record.get("source_id") or record.get("id")),
        ),
    )
    size = min(size, len(ordered))
    if size == 1:
        selected_indices = [len(ordered) // 2]
    else:
        selected_indices = sorted(
            {
                round(index * (len(ordered) - 1) / (size - 1))
                for index in range(size)
            }
        )
    selected = []
    for record_index in selected_indices:
        record = ordered[record_index]
        source_id = str(record.get("source_id") or record.get("id"))
        selected.append(
            {
                "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
                "selection_rule": (
                    "deterministic coverage of UTF-8 byte retention and source length"
                ),
                "source_id": source_id,
                "dataset": record.get("dataset"),
                "dataset_annotation_focus": DATASET_ANNOTATION_FOCUS.get(
                    str(record.get("dataset") or "unknown"),
                    "general predicate-argument propositions and semantic qualifiers",
                ),
                "generator_model": record.get("generator_model")
                or record.get("generator_alias"),
                "source_text": record.get("source_text"),
                "babeltele_text": record.get("babeltele_text"),
                "surface_metrics": result_by_source[source_id],
            }
        )
    return selected


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("metric", "n", "mean", "median"),
        )
        writer.writeheader()
        for name, values in summary["metrics"].items():
            writer.writerow({"metric": name, **values})


def _write_form_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("form", "context_count", "context_share"),
        )
        writer.writeheader()
        for label, values in summary.get("form_prevalence", {}).items():
            writer.writerow({"form": label, **values})


def _identity(records: Sequence[dict[str, Any]]) -> ExperimentIdentity:
    datasets = {str(record.get("dataset") or "unknown") for record in records}
    generators = {
        str(record.get("generator_model") or record.get("generator_alias") or "unknown")
        .rstrip("/")
        .split("/")[-1]
        for record in records
    }
    if len(datasets) != 1 or len(generators) != 1:
        raise ValueError(
            "One run must contain exactly one dataset and BabelTele generator; "
            f"datasets={sorted(datasets)}, generators={sorted(generators)}"
        )
    return ExperimentIdentity(
        dataset=next(iter(datasets)),
        babeltele_model=next(iter(generators)),
        inference_model="surface-only",
        experiment="surface-linguistic-analysis",
    )


def run_analysis(
    *,
    input_path: Path,
    output_root: Path,
    output: Path | None,
    annotation_sample_size: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    overwrite: bool,
    target_field: str = "babeltele_text",
) -> Path:
    records = deduplicate_sources(iter_jsonl(input_path.expanduser().resolve()))
    if not records:
        raise ValueError(f"No successful paired contexts found in {input_path}.")
    identity = _identity(records)
    output_dir = (
        output.expanduser().resolve()
        if output is not None
        else output_root.expanduser().resolve() / identity.run_name
    )
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite non-empty {output_dir}; pass --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    results = [analyze_pair(record, target_field=target_field) for record in records]
    summary = summarize_results(
        results,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    summary["identity"] = identity.as_dict()
    summary["input_path"] = str(input_path.expanduser().resolve())
    summary["annotation_sample_size"] = min(annotation_sample_size, len(records))
    summary["comparison"] = (
        "nl_vs_bt" if target_field == "babeltele_text" else "nl_vs_recovered"
    )
    summary["comparison_target_field"] = target_field
    summary["length_metric_interpretation"] = (
        "compression retention ratio"
        if target_field == "babeltele_text"
        else "BT-to-English readable translation retention ratio relative to source NL"
    )

    write_jsonl(output_dir / "results.jsonl", results, overwrite=overwrite)
    _write_json(output_dir / "summary.json", summary)
    _write_summary_csv(output_dir / "summary.csv", summary)
    _write_form_csv(output_dir / "form_prevalence.csv", summary)
    sample = select_annotation_sample(
        records,
        results,
        size=annotation_sample_size,
    )
    if sample:
        write_jsonl(
            output_dir / "annotation_sample.jsonl",
            sample,
            overwrite=overwrite,
        )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure observable surface compression and prepare an audited "
            "linguistic-annotation sample for paired NL/BabelTele contexts."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--annotation-sample-size", type=int, default=30)
    parser.add_argument(
        "--target-field",
        choices=("babeltele_text", "recovered_text"),
        default="babeltele_text",
        help="Compare source_text with BabelTele or with independently recovered text.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=0,
        help="Deprecated compatibility option; confidence intervals are not computed.",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = run_analysis(
        input_path=args.input,
        output_root=args.output_root,
        output=args.output,
        annotation_sample_size=args.annotation_sample_size,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        overwrite=args.overwrite,
        target_field=args.target_field,
    )
    print(f"surface linguistic analysis written to {output_dir}")


if __name__ == "__main__":
    main()
