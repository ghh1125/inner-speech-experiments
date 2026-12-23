"""Normalize the five research datasets into one auditable sample schema."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.utils.io import iter_records


DATASET_NAMES = (
    "syncontextqa",
    "simgsm8k",
    "quality",
    "longbench-v2",
    "locomo",
)


@dataclass
class ResearchExample:
    """One task example before or after BabelTele generation."""

    id: str
    dataset: str
    source_id: str
    task_type: str
    source_text: str
    question: str
    choices: list[str] | None
    answer: str | list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    babeltele_text: str | None = None
    generator_model: str | None = None
    token_usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _first(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts = [_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    if isinstance(value, Mapping):
        speaker = _first(value, ("speaker", "role", "name"))
        content = _first(value, ("text", "content", "utterance", "message"))
        if content is not None:
            prefix = f"{speaker}: " if speaker is not None else ""
            return prefix + _text(content)
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def _stable_id(dataset: str, value: Any, fallback: str) -> str:
    raw = _text(value) or fallback
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-")
    return f"{dataset}_{normalized or fallback}"


def _content_id(dataset: str, kind: str, *values: Any) -> str:
    """Build a compact deterministic ID from record content."""

    canonical = "\x1e".join(_text(value) for value in values)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{dataset}_{kind}_{digest}"


def _has_meaningful_context(value: str) -> bool:
    """Return whether a context contains more than punctuation or whitespace."""

    return re.search(r"[A-Za-z0-9]", value) is not None


def _choices(record: Mapping[str, Any]) -> list[str] | None:
    value = _first(record, ("choices", "options", "candidates"))
    if isinstance(value, Mapping):
        ordered = [value[key] for key in sorted(value)]
        return [_text(item) for item in ordered]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_text(item) for item in value]

    lettered = [record.get(f"choice_{letter}") for letter in "ABCD"]
    if any(item is not None for item in lettered):
        return [_text(item) for item in lettered if item is not None]
    return None


def _answer(value: Any) -> str | list[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_text(item) for item in value]
    return _text(value)


def _multiple_choice_answer(value: Any, choices: list[str] | None) -> str:
    if isinstance(value, int) and choices:
        if 1 <= value <= len(choices):
            return chr(ord("A") + value - 1)
        if 0 <= value < len(choices):
            return chr(ord("A") + value)
    normalized = _text(value).strip()
    if normalized.isdigit() and choices:
        return _multiple_choice_answer(int(normalized), choices)
    return normalized.upper() if normalized.upper() in set("ABCD") else normalized


def _metadata(record: Mapping[str, Any], excluded: set[str]) -> dict[str, Any]:
    """Keep compact annotations without duplicating long source fields."""

    result: dict[str, Any] = {}
    for key, value in record.items():
        if key in excluded or value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = value
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) <= 20 and all(
                isinstance(item, (str, int, float, bool, type(None)))
                for item in value
            ):
                result[key] = list(value)
    return result


def _require(example: ResearchExample) -> ResearchExample:
    missing = [
        name
        for name, value in (
            ("id", example.id),
            ("source_id", example.source_id),
            ("source_text", example.source_text),
            ("question", example.question),
            ("answer", example.answer),
        )
        if value is None or value == "" or value == []
    ]
    if missing:
        raise ValueError(
            f"{example.dataset} example {example.id!r} is missing: {', '.join(missing)}"
        )
    return example


def _normalize_context_qa(
    dataset: str,
    record: Mapping[str, Any],
    record_index: int,
) -> Iterator[ResearchExample]:
    source = _text(_first(record, ("context", "source_text", "passage", "text")))
    question = _text(_first(record, ("question", "query", "problem")))
    choices = _choices(record)
    raw_answer = _first(record, ("answer", "answers", "label", "target", "solution"))
    answer = (
        _multiple_choice_answer(raw_answer, choices)
        if choices
        else _answer(raw_answer)
    )
    identifier = _first(record, ("id", "_id", "uid", "example_id"))
    source_identifier = _first(
        record,
        ("context_id", "article_id", "passage_id", "document_id", "id", "_id"),
    )
    excluded = {
        "context", "source_text", "passage", "text", "question", "query",
        "problem", "choices", "options", "candidates", "answer", "answers",
        "label", "target", "solution",
    }
    yield _require(
        ResearchExample(
            id=_stable_id(dataset, identifier, str(record_index)),
            dataset=dataset,
            source_id=_stable_id(dataset, source_identifier, f"source_{record_index}"),
            task_type="multiple_choice" if choices else "question_answering",
            source_text=source or question,
            question=question,
            choices=choices,
            answer=answer,
            metadata=_metadata(record, excluded),
        )
    )


def _normalize_unnatural_language_qa(
    dataset: str,
    record: Mapping[str, Any],
    record_index: int,
) -> Iterator[ResearchExample]:
    """Normalize the public Unnatural Language QA datasets.

    These datasets contain an existing ``unnatural_context`` produced by the
    Unnatural Languages work. It is retained as a labelled reference baseline
    and must not be confused with BabelTele generated by this project.
    """

    source = _text(record.get("natural_context"))
    reference_unnatural = _text(record.get("unnatural_context"))
    question = _text(record.get("question"))
    answer = _answer(record.get("keywords"))
    compression_eligible = _has_meaningful_context(source)

    if compression_eligible:
        source_id = _content_id(dataset, "source", source)
    else:
        # Some SimGSM8K rows use punctuation-only placeholder contexts and put
        # the full problem in the question. Keep them auditable, but do not
        # merge unrelated placeholders or treat them as compression inputs.
        source_id = f"{dataset}_source_placeholder_{record_index}"

    metadata = _metadata(
        record,
        {
            "natural_context",
            "unnatural_context",
            "question",
            "keywords",
        },
    )
    metadata.update(
        {
            "compression_eligible": compression_eligible,
            "reference_representation_type": "unnatural_language",
            "reference_unnatural_text": reference_unnatural,
        }
    )

    yield _require(
        ResearchExample(
            id=_content_id(dataset, "qa", source_id, question),
            dataset=dataset,
            source_id=source_id,
            task_type=(
                "arithmetic_reasoning"
                if dataset == "simgsm8k"
                else "question_answering"
            ),
            source_text=source,
            question=question,
            choices=None,
            answer=answer,
            metadata=metadata,
        )
    )


def _normalize_quality(
    record: Mapping[str, Any], record_index: int
) -> Iterator[ResearchExample]:
    article = _text(_first(record, ("article", "context", "passage", "text")))
    article_id = _first(record, ("article_id", "id", "_id")) or record_index
    questions = record.get("questions")
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        yield from _normalize_context_qa("quality", record, record_index)
        return

    for question_index, item in enumerate(questions):
        if not isinstance(item, Mapping):
            continue
        choices = _choices(item)
        raw_answer = _first(item, ("gold_label", "answer", "label"))
        answer = _multiple_choice_answer(raw_answer, choices)
        # QuALITY's public files may repeat an article across annotation
        # batches. ``question_unique_id`` is the dataset-level identifier;
        # falling back to an article-local index produces duplicate IDs when
        # all labelled records are normalized together.
        question_id = _first(
            item,
            ("question_unique_id", "question_id", "id"),
        )
        metadata = _metadata(
            item,
            {"question", "query", "options", "choices", "gold_label", "answer", "label"},
        )
        title = _first(record, ("title", "source"))
        if title is not None:
            metadata["title"] = title
        yield _require(
            ResearchExample(
                id=_stable_id(
                    "quality",
                    question_id,
                    f"{article_id}_{question_index}",
                ),
                dataset="quality",
                source_id=_stable_id("quality", article_id, f"article_{record_index}"),
                task_type="multiple_choice",
                source_text=article,
                question=_text(_first(item, ("question", "query"))),
                choices=choices,
                answer=answer,
                metadata=metadata,
            )
        )


def _normalize_longbench_v2(
    record: Mapping[str, Any], record_index: int
) -> Iterator[ResearchExample]:
    choices = _choices(record)
    answer = _multiple_choice_answer(
        _first(record, ("answer", "label", "target")), choices
    )
    identifier = _first(record, ("_id", "id", "question_id"))
    excluded = {
        "context", "source_text", "passage", "question", "query", "answer",
        "label", "target", "choices", "options", "choice_A", "choice_B",
        "choice_C", "choice_D",
    }
    yield _require(
        ResearchExample(
            id=_stable_id("longbench-v2", identifier, str(record_index)),
            dataset="longbench-v2",
            source_id=_stable_id("longbench-v2", identifier, f"source_{record_index}"),
            task_type="multiple_choice",
            source_text=_text(
                _first(record, ("context", "source_text", "passage", "text"))
            ),
            question=_text(_first(record, ("question", "query"))),
            choices=choices,
            answer=answer,
            metadata=_metadata(record, excluded),
        )
    )


def _locomo_conversation(record: Mapping[str, Any]) -> str:
    conversation = _first(record, ("conversation", "conversations", "sessions"))
    if isinstance(conversation, Mapping):
        parts: list[str] = []
        for session_name, turns in conversation.items():
            parts.append(f"[{session_name}]")
            parts.append(_text(turns))
        return "\n".join(part for part in parts if part)
    return _text(conversation)


def _normalize_locomo(
    record: Mapping[str, Any], record_index: int
) -> Iterator[ResearchExample]:
    source = _locomo_conversation(record)
    conversation_id = _first(record, ("sample_id", "conversation_id", "id", "_id"))
    qa_items = _first(record, ("qa", "questions", "qas"))
    if not isinstance(qa_items, Sequence) or isinstance(qa_items, (str, bytes)):
        yield from _normalize_context_qa("locomo", record, record_index)
        return

    for question_index, item in enumerate(qa_items):
        if not isinstance(item, Mapping):
            continue
        identifier = _first(item, ("id", "question_id"))
        choices = _choices(item)
        # LoCoMo category-5 adversarial questions use ``adversarial_answer``
        # as their labelled answer field rather than ``answer``.
        raw_answer = _first(
            item,
            ("answer", "answers", "label", "adversarial_answer"),
        )
        answer = (
            _multiple_choice_answer(raw_answer, choices)
            if choices
            else _answer(raw_answer)
        )
        yield _require(
            ResearchExample(
                id=_stable_id(
                    "locomo",
                    identifier,
                    f"{conversation_id or record_index}_{question_index}",
                ),
                dataset="locomo",
                source_id=_stable_id(
                    "locomo",
                    conversation_id,
                    f"conversation_{record_index}",
                ),
                task_type="multiple_choice" if choices else "question_answering",
                source_text=source,
                question=_text(_first(item, ("question", "query"))),
                choices=choices,
                answer=answer,
                metadata=_metadata(
                    item,
                    {
                        "question",
                        "query",
                        "answer",
                        "answers",
                        "label",
                        "adversarial_answer",
                        "choices",
                        "options",
                    },
                ),
            )
        )


def normalize_record(
    dataset: str,
    record: Mapping[str, Any],
    record_index: int,
) -> Iterator[ResearchExample]:
    """Normalize one source record, which may expand to multiple questions."""

    if dataset not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASET_NAMES}.")
    if dataset in {"syncontextqa", "simgsm8k"}:
        if "natural_context" in record:
            yield from _normalize_unnatural_language_qa(
                dataset,
                record,
                record_index,
            )
        else:
            # Preserve compatibility with locally constructed context-QA
            # records that already use the project's normalized field names.
            yield from _normalize_context_qa(dataset, record, record_index)
    elif dataset == "quality":
        yield from _normalize_quality(record, record_index)
    elif dataset == "longbench-v2":
        yield from _normalize_longbench_v2(record, record_index)
    elif dataset == "locomo":
        yield from _normalize_locomo(record, record_index)


def iter_examples(
    dataset: str,
    input_path: Path,
    *,
    limit: int | None = None,
) -> Iterator[ResearchExample]:
    """Yield normalized examples from a downloaded dataset path."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive.")
    emitted = 0
    for record_index, record in enumerate(iter_records(input_path)):
        for example in normalize_record(dataset, record, record_index):
            if limit is not None and emitted >= limit:
                return
            yield example
            emitted += 1
