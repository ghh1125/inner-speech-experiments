"""Build controlled QA prompts and score generated answers."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


PROMPT_VERSION = "qa-v3"
SCORE_VERSION = "qa-score-v5"
_OPTION_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

MULTIPLE_CHOICE_ACCURACY = "multiple_choice_accuracy"
KEYWORD_EXACT_MATCH = "keyword_exact_match"
NUMERIC_ACCURACY = "numeric_accuracy"
OPEN_QA_MATCH = "open_qa_match"
LOCOMO_OFFICIAL_F1 = "locomo_official_f1"

# Keep confirmed dataset-specific evaluation policy in one place.  Datasets
# not listed here fall back to their explicit task schema below.
DATASET_EVALUATION_METHODS = {
    "quality": MULTIPLE_CHOICE_ACCURACY,
    "syncontextqa": KEYWORD_EXACT_MATCH,
    "simgsm8k": NUMERIC_ACCURACY,
    "longbench-v2": MULTIPLE_CHOICE_ACCURACY,
    "locomo": LOCOMO_OFFICIAL_F1,
}

CONTEXT_FIELDS = {
    "natural": "source_text",
    "babeltele": "babeltele_text",
    "recovered": "recovered_text",
}


def evaluation_method(record: Mapping[str, Any]) -> str:
    """Resolve the official scoring policy for one normalized record."""

    dataset = str(record.get("dataset") or "").strip().casefold()
    configured = DATASET_EVALUATION_METHODS.get(dataset)
    if configured is not None:
        return configured

    choices = record.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
        return MULTIPLE_CHOICE_ACCURACY
    if str(record.get("task_type") or "").strip() == "arithmetic_reasoning":
        return NUMERIC_ACCURACY
    return OPEN_QA_MATCH


def mechanism_analysis_eligible(record: Mapping[str, Any]) -> bool:
    """Return whether a paired row contains a real Context to compare.

    Some public SimGSM8K rows use ``.`` as a placeholder Context and place the
    entire math problem in ``question``.  Their generated BabelTele text is not
    a compression of the problem, so they must not enter Context-level
    mechanism experiments.
    """

    metadata = record.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("compression_eligible") is False:
        return False
    return all(
        isinstance(record.get(field), str) and bool(str(record.get(field)).strip())
        for field in ("source_text", "babeltele_text", "question")
    ) and record.get("answer") is not None


@dataclass(frozen=True)
class QAPrompt:
    """One model-facing prompt with the selected context representation."""

    text: str
    input_variant: str
    context: str


def _as_references(value: Any) -> list[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip() if value is not None else ""
    return [text] if text else []


def build_qa_prompt(
    record: Mapping[str, Any],
    *,
    input_variant: str,
    store_context: bool = True,
) -> QAPrompt:
    """Build one invariant QA scaffold around the requested context condition."""

    valid_variants = {*CONTEXT_FIELDS, "question_only"}
    if input_variant not in valid_variants:
        choices = ", ".join(sorted(valid_variants))
        raise ValueError(f"input_variant must be one of: {choices}.")

    if input_variant == "question_only":
        context = ""
    else:
        context_field = CONTEXT_FIELDS[input_variant]
        context = record.get(context_field)
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"Record {record.get('id')!r} has no {context_field}.")

    question = record.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Record {record.get('id')!r} has no question.")

    choices = record.get("choices")
    method = evaluation_method(record)
    if input_variant == "question_only":
        sections = [
            "Answer the question. No supporting context is supplied.",
            "Question:",
            question.strip(),
        ]
    else:
        sections = [
            "Answer the question using the supplied context.",
            "Context:",
            context.strip(),
            "Question:",
            question.strip(),
        ]

    if method == MULTIPLE_CHOICE_ACCURACY:
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
            raise ValueError(
                f"Record {record.get('id')!r} uses multiple-choice evaluation "
                "but has no choices."
            )
        rendered_choices = [
            f"{_OPTION_LABELS[index]}. {str(choice).strip()}"
            for index, choice in enumerate(choices)
        ]
        sections.extend(
            [
                "Choices:",
                "\n".join(rendered_choices),
                "Return only the letter of the correct choice.",
            ]
        )
    elif method == NUMERIC_ACCURACY:
        sections.append("Return only the final answer, without an explanation.")
    elif method == LOCOMO_OFFICIAL_F1:
        category = _locomo_category(record)
        if category == 1:
            sections.append(
                "Return every required answer as short spans separated by commas."
            )
        elif category == 5:
            sections.append(
                "If the answer is not stated in the context, return exactly: "
                "No information available."
            )
        else:
            sections.append("Return only the shortest answer span.")
    else:
        sections.append("Return only the shortest exact span from the context.")

    return QAPrompt(
        text="\n\n".join(sections),
        input_variant=input_variant,
        context=context.strip() if store_context else "",
    )


def normalize_text(value: str) -> str:
    """Normalize a free-form answer for strict but format-tolerant matching."""

    text = unicodedata.normalize("NFKC", value).casefold().strip()
    text = re.sub(
        r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|=)?\s*",
        "",
        text,
    )
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s./%+-]", "", text)
    return text.strip(" \t\n\r.,;:!?")


def _contains_normalized_reference(prediction: str, reference: str) -> bool:
    """Match a short answer inside a longer response at word boundaries."""

    normalized_prediction = normalize_text(prediction)
    normalized_reference = normalize_text(reference)
    if not normalized_prediction or not normalized_reference:
        return False
    return re.search(
        rf"(?<!\w){re.escape(normalized_reference)}(?!\w)",
        normalized_prediction,
    ) is not None


def _answer_text(response: str) -> str:
    """Prefer content after a closed thinking block or explicit final marker."""

    text = response.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    explicit = re.findall(
        r"(?:final\s+answer|answer)\b\s*(?:is|:|=)\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].strip()
    nonempty = [line.strip() for line in text.splitlines() if line.strip()]
    return nonempty[-1] if nonempty else text


def resolve_target_text(record: Mapping[str, Any]) -> str:
    """Return one deterministic teacher-forced target for mechanism analysis.

    Behavioral evaluation always considers every reference.  Gradient and
    log-probability experiments need one identical continuation for NL and BT,
    so they use the first curated reference (or the correct option label).
    """

    references = _as_references(record.get("answer"))
    if not references:
        raise ValueError(f"Record {record.get('id')!r} has no reference answer.")

    method = evaluation_method(record)
    if method == LOCOMO_OFFICIAL_F1:
        category = _locomo_category(record)
        if category == 5:
            return "No information available"
        if category == 3:
            return references[0].split(";", 1)[0].strip()
    if method != MULTIPLE_CHOICE_ACCURACY:
        return references[0]

    choices = record.get("choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        raise ValueError(
            f"Record {record.get('id')!r} uses multiple-choice evaluation "
            "but has no choices."
        )
    answer = references[0]
    label = answer.strip().upper()
    if label in _OPTION_LABELS[: len(choices)]:
        return label
    normalized_answer = normalize_text(answer)
    for index, choice in enumerate(choices):
        if normalized_answer == normalize_text(str(choice)):
            return _OPTION_LABELS[index]
    raise ValueError(
        f"Multiple-choice answer {answer!r} does not match a label or choice."
    )


def parse_multiple_choice(response: str, choices: Sequence[str] | None) -> str:
    answer_text = _answer_text(response)
    normalized = answer_text.strip().upper()
    direct = re.fullmatch(r"[\[(]?\s*([A-Z])\s*[\])]?[.\s]*", normalized)
    if direct:
        return direct.group(1)

    markdown_direct = re.fullmatch(
        r"\s*\*\*\s*([A-Z])\s*\*\*\s*[.\s]*",
        normalized,
    )
    if markdown_direct:
        return markdown_direct.group(1)

    labelled = re.search(
        r"(?:ANSWER|OPTION|CHOICE)\b\s*(?:IS|:|=)?\s*[\[(]?([A-Z])",
        answer_text,
        flags=re.IGNORECASE,
    )
    if labelled:
        return labelled.group(1).upper()

    if choices:
        normalized_response = normalize_text(answer_text)
        for index, choice in enumerate(choices):
            if normalized_response == normalize_text(str(choice)):
                return _OPTION_LABELS[index]

    leading = re.match(
        r"^\s*[\[(]?([A-Z])[\])]?[.:)](?:\s|$)",
        normalized,
    )
    return leading.group(1) if leading else normalized


def _canonical_number(value: str) -> Fraction | None:
    cleaned = value.casefold().replace(",", "").strip()
    cleaned = re.sub(r"^[\$£€¥]", "", cleaned)
    cleaned = cleaned.rstrip(".%")
    multiplier = 1
    if cleaned and cleaned[-1:] in {"k", "m", "b"}:
        multiplier = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[
            cleaned[-1]
        ]
        cleaned = cleaned[:-1]
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:/[-+]?\d+(?:\.\d+)?)?", cleaned):
        return None
    try:
        if "/" in cleaned:
            numerator, denominator = cleaned.split("/", 1)
            return Fraction(numerator) / Fraction(denominator) * multiplier
        return Fraction(cleaned) * multiplier
    except (ValueError, ZeroDivisionError):
        return None


def parse_arithmetic(response: str) -> str:
    answer_text = _answer_text(response)
    numbers = re.findall(
        r"[\$£€¥]?[-+]?\d[\d,]*(?:\.\d+)?(?:/[-+]?\d+(?:\.\d+)?)?[kKmMbB]?%?",
        answer_text,
    )
    return numbers[-1] if numbers else normalize_text(answer_text)


def _token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_text(prediction).split()
    reference_tokens = normalize_text(reference).split()
    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)
    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _locomo_normalize_answer(value: str) -> list[str]:
    """Match the normalization in LoCoMo's official ``evaluation.py``."""

    try:
        from nltk.stem import PorterStemmer
    except ModuleNotFoundError as exc:  # pragma: no cover - server dependency gate.
        raise RuntimeError(
            "LoCoMo official evaluation requires nltk; install requirements.txt."
        ) from exc

    text = value.replace(",", "").casefold()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(?:a|an|the|and)\b", " ", text)
    words = " ".join(text.split()).split()
    stemmer = PorterStemmer()
    return [stemmer.stem(word) for word in words]


def _locomo_token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = _locomo_normalize_answer(prediction)
    reference_tokens = _locomo_normalize_answer(reference)
    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)
    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _locomo_multi_answer_f1(prediction: str, reference: str) -> float:
    """Official category-1 score: cover each comma-separated gold sub-answer."""

    predicted_parts = [part.strip() for part in prediction.split(",") if part.strip()]
    reference_parts = [part.strip() for part in reference.split(",") if part.strip()]
    if not predicted_parts or not reference_parts:
        return float(predicted_parts == reference_parts)
    return sum(
        max(_locomo_token_f1(part, gold) for part in predicted_parts)
        for gold in reference_parts
    ) / len(reference_parts)


def _locomo_category(record: Mapping[str, Any]) -> int:
    metadata = record.get("metadata")
    value = metadata.get("category") if isinstance(metadata, Mapping) else None
    try:
        category = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"LoCoMo record {record.get('id')!r} has no QA category.") from exc
    if category not in {1, 2, 3, 4, 5}:
        raise ValueError(
            f"LoCoMo record {record.get('id')!r} has invalid category {category}."
        )
    return category


def score_answer(record: Mapping[str, Any], response: str) -> dict[str, Any]:
    """Parse one response and score it against one or more references."""

    references = _as_references(record.get("answer"))
    if not references:
        raise ValueError(f"Record {record.get('id')!r} has no reference answer.")

    choices = record.get("choices")
    method = evaluation_method(record)
    if method == MULTIPLE_CHOICE_ACCURACY:
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
            raise ValueError(
                f"Record {record.get('id')!r} uses multiple-choice evaluation "
                "but has no choices."
            )
        parsed = parse_multiple_choice(response, [str(choice) for choice in choices])
        normalized_references = []
        for reference in references:
            normalized = reference.strip().upper()
            if normalized in _OPTION_LABELS[: len(choices)]:
                normalized_references.append(normalized)
                continue
            for index, choice in enumerate(choices):
                if normalize_text(reference) == normalize_text(str(choice)):
                    normalized_references.append(_OPTION_LABELS[index])
                    break
        correct = parsed in normalized_references
        best_f1 = float(correct)
        matched_reference = parsed if correct else None
        match_type = "choice" if correct else "none"
        primary_metric = "accuracy"
        primary_score = float(correct)
    elif method == NUMERIC_ACCURACY:
        parsed = parse_arithmetic(response)
        parsed_number = _canonical_number(parsed)
        correct = False
        matched_reference = None
        match_type = "none"
        for reference in references:
            reference_number = _canonical_number(parse_arithmetic(reference))
            if parsed_number is not None and reference_number == parsed_number:
                correct = True
                matched_reference = reference
                match_type = "numeric"
                break
            if normalize_text(parsed) == normalize_text(reference):
                correct = True
                matched_reference = reference
                match_type = "exact"
                break
        best_f1 = max(_token_f1(parsed, reference) for reference in references)
        primary_metric = "accuracy"
        primary_score = float(correct)
    elif method == LOCOMO_OFFICIAL_F1:
        parsed = _answer_text(response)
        category = _locomo_category(record)
        if category == 5:
            lowered = parsed.casefold()
            primary_score = float(
                "no information available" in lowered
                or "not mentioned" in lowered
            )
        else:
            category_references = references
            if category == 3:
                category_references = [
                    reference.split(";", 1)[0].strip() for reference in references
                ]
            scorer = _locomo_multi_answer_f1 if category == 1 else _locomo_token_f1
            primary_score = max(
                scorer(parsed, reference) for reference in category_references
            )
        correct = bool(primary_score == 1.0)
        best_f1 = float(primary_score)
        matched_reference = references[0] if correct else None
        match_type = f"locomo_category_{category}_full" if correct else f"locomo_category_{category}_partial"
        primary_metric = "official_f1"
    else:
        parsed = _answer_text(response)
        normalized_prediction = normalize_text(parsed)
        exact_reference = next(
            (
                reference
                for reference in references
                if normalized_prediction == normalize_text(reference)
            ),
            None,
        )
        contained_reference = next(
            (
                reference
                for reference in references
                if _contains_normalized_reference(parsed, reference)
            ),
            None,
        )
        parsed_number = _canonical_number(parse_arithmetic(parsed))
        numeric_reference = next(
            (
                reference
                for reference in references
                if parsed_number is not None
                and _canonical_number(parse_arithmetic(reference)) == parsed_number
            ),
            None,
        )
        matched_reference = exact_reference or contained_reference or numeric_reference
        correct = matched_reference is not None
        match_type = (
            "exact"
            if exact_reference is not None
            else "contained"
            if contained_reference is not None
            else "numeric"
            if numeric_reference is not None
            else "none"
        )
        best_f1 = max(_token_f1(parsed, reference) for reference in references)
        primary_metric = "accuracy"
        primary_score = float(correct)

    return {
        "evaluation_method": method,
        "primary_metric": primary_metric,
        "primary_score": primary_score,
        "parsed_answer": parsed,
        "references": references,
        "correct": correct,
        "match_type": match_type,
        "token_f1": best_f1,
        "matched_reference": matched_reference,
    }
