"""Local proposition extraction and multilingual text alignment utilities."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


CLAUSE_RELATIONS = frozenset(
    {"root", "ccomp", "xcomp", "advcl", "acl", "parataxis", "conj"}
)
SUBJECT_RELATIONS = frozenset({"nsubj", "csubj"})
OBJECT_RELATIONS = frozenset({"obj", "iobj", "obl"})
CONTENT_UPOS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})
TIME_ENTITY_TYPES = frozenset({"DATE", "TIME"})
LOCATION_ENTITY_TYPES = frozenset({"GPE", "LOC", "FAC"})
SPEECH_LEMMAS = frozenset(
    {"say", "tell", "ask", "reply", "report", "claim", "state", "write", "announce"}
)
MODAL_LEMMAS = frozenset(
    {"can", "could", "may", "might", "must", "shall", "should", "will", "would"}
)
CAUSE_MARKERS = frozenset(
    {"because", "therefore", "thus", "hence", "cause", "result", "due", "since"}
)
CONDITION_MARKERS = frozenset({"if", "unless", "provided", "when", "whenever"})
COMPARISON_MARKERS = frozenset(
    {"more", "less", "greater", "smaller", "higher", "lower", "than", "least", "most"}
)
NEGATION_MARKERS = frozenset({"not", "no", "never", "neither", "nor", "without"})

_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,:/-]\d+)*(?:%|[A-Za-z]+)?")
_NUMBER_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")
_SMALL_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}


def normalize_text(value: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", value).casefold(),
    ).strip()


def _format_number(value: float | int) -> str:
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return format(numeric, ".12g")


def numeric_signatures(text: str) -> set[str]:
    """Normalize digit forms and ordinary English number words for comparison."""

    signatures = {
        normalize_text(value).replace(",", "")
        for value in _NUMBER_RE.findall(text)
    }
    tokens: list[str] = []
    for match in _NUMBER_WORD_RE.finditer(text.casefold()):
        tokens.extend(match.group(0).split("-"))
    current = 0
    total = 0
    active = False

    def flush() -> None:
        nonlocal current, total, active
        if active:
            signatures.add(_format_number(total + current))
        current = 0
        total = 0
        active = False

    for token in tokens:
        if token == "and" and active:
            continue
        if token in _SMALL_NUMBERS:
            current += _SMALL_NUMBERS[token]
            active = True
        elif token in _TENS:
            current += _TENS[token]
            active = True
        elif token == "hundred" and active:
            current = max(1, current) * 100
        elif token in {"thousand", "million", "billion"} and active:
            scale = _SCALES[token]
            total += max(1, current) * scale
            current = 0
        else:
            flush()
    flush()
    return signatures


def _base_deprel(value: Any) -> str:
    return str(value or "dep").split(":", 1)[0]


def _children(words: Sequence[Any]) -> dict[int, list[Any]]:
    children: dict[int, list[Any]] = defaultdict(list)
    for word in words:
        head = int(getattr(word, "head", 0) or 0)
        children[head].append(word)
    return children


def _subtree(
    head: Any,
    words: Sequence[Any],
    *,
    stop_at_nested_clauses: bool = False,
) -> list[Any]:
    by_head = _children(words)
    selected: dict[int, Any] = {}
    stack = [head]
    while stack:
        word = stack.pop()
        word_id = int(getattr(word, "id", 0) or 0)
        if word_id in selected:
            continue
        selected[word_id] = word
        for child in by_head.get(word_id, []):
            child_relation = _base_deprel(getattr(child, "deprel", ""))
            if stop_at_nested_clauses and child_relation in CLAUSE_RELATIONS:
                continue
            stack.append(child)
    return [selected[index] for index in sorted(selected)]


def _phrase(words: Sequence[Any]) -> str:
    return " ".join(str(getattr(word, "text", "")) for word in words).strip()


def _dependent_phrase(head_word: Any, words: Sequence[Any]) -> str:
    return _phrase(_subtree(head_word, words, stop_at_nested_clauses=True))


def extract_proposition_frames(documents: Sequence[Any]) -> list[dict[str, Any]]:
    """Extract deterministic predicate-argument proposition candidates from UD."""

    frames: list[dict[str, Any]] = []
    for document_index, document in enumerate(documents):
        for sentence_index, sentence in enumerate(document.sentences):
            words = list(sentence.words)
            by_head = _children(words)
            for word in words:
                upos = str(getattr(word, "upos", "X") or "X")
                deprel = _base_deprel(getattr(word, "deprel", "dep"))
                is_clause = (
                    deprel in CLAUSE_RELATIONS
                    and upos in {"VERB", "AUX", "ADJ"}
                ) or (deprel == "root" and upos in {"NOUN", "PROPN"})
                if not is_clause:
                    continue
                word_id = int(getattr(word, "id", 0) or 0)
                subtree = _subtree(word, words, stop_at_nested_clauses=True)
                lemmas = [
                    normalize_text(
                        str(getattr(item, "lemma", None) or getattr(item, "text", ""))
                    )
                    for item in subtree
                ]
                direct = by_head.get(word_id, [])
                subjects = [
                    _dependent_phrase(item, words)
                    for item in direct
                    if _base_deprel(getattr(item, "deprel", ""))
                    in SUBJECT_RELATIONS
                ]
                objects = [
                    _dependent_phrase(item, words)
                    for item in direct
                    if _base_deprel(getattr(item, "deprel", ""))
                    in OBJECT_RELATIONS
                ]
                negated = any(
                    _base_deprel(getattr(item, "deprel", "")) == "neg"
                    or normalize_text(str(getattr(item, "lemma", "")))
                    in NEGATION_MARKERS
                    for item in subtree
                )
                quantities = sorted(
                    set(_NUMBER_RE.findall(_phrase(subtree))),
                    key=lambda value: (_phrase(subtree).find(value), value),
                )
                modals = sorted(set(lemmas) & MODAL_LEMMAS)
                causes = sorted(set(lemmas) & CAUSE_MARKERS)
                conditions = sorted(set(lemmas) & CONDITION_MARKERS)
                comparisons = sorted(set(lemmas) & COMPARISON_MARKERS)
                predicate = str(getattr(word, "text", ""))
                predicate_lemma = normalize_text(
                    str(getattr(word, "lemma", None) or predicate)
                )
                text = _phrase(subtree)
                content_lemmas = sorted(
                    {
                        normalize_text(
                            str(
                                getattr(item, "lemma", None)
                                or getattr(item, "text", "")
                            )
                        )
                        for item in subtree
                        if str(getattr(item, "upos", "X") or "X") in CONTENT_UPOS
                    }
                    - {""}
                )
                frames.append(
                    {
                        "frame_id": f"d{document_index}s{sentence_index}p{len(frames)}",
                        "text": text,
                        "predicate": predicate,
                        "predicate_lemma": predicate_lemma,
                        "subjects": subjects,
                        "objects": objects,
                        "content_lemmas": content_lemmas,
                        "qualifiers": {
                            "negated": negated,
                            "quantities": quantities,
                            "modality": modals,
                            "cause_markers": causes,
                            "condition_markers": conditions,
                            "comparison_markers": comparisons,
                        },
                        "sentence_text": str(getattr(sentence, "text", "") or text),
                        "is_attribution": predicate_lemma in SPEECH_LEMMAS,
                    }
                )
    return frames


def extract_named_entities(documents: Sequence[Any]) -> list[dict[str, str]]:
    entities: list[dict[str, str]] = []
    for document in documents:
        for entity in getattr(document, "ents", []) or []:
            entities.append(
                {
                    "text": str(getattr(entity, "text", "")),
                    "type": str(getattr(entity, "type", "UNKNOWN")),
                }
            )
    return entities


def extract_reference_expressions(documents: Sequence[Any]) -> list[dict[str, str]]:
    """Extract explicit pronouns and possessives as a reproducible coreference cue.

    This deliberately does not claim to solve coreference.  It records whether
    recovery preserves or replaces the surface expressions that carry reference.
    Entity and argument preservation are measured separately.
    """

    expressions: list[dict[str, str]] = []
    for document in documents:
        for sentence in document.sentences:
            for word in sentence.words:
                upos = str(getattr(word, "upos", "X") or "X")
                features = str(getattr(word, "feats", "") or "")
                if upos == "PRON" or "Poss=Yes" in features:
                    expressions.append(
                        {
                            "text": str(getattr(word, "text", "")),
                            "lemma": normalize_text(
                                str(
                                    getattr(word, "lemma", None)
                                    or getattr(word, "text", "")
                                )
                            ),
                            "upos": upos,
                            "features": features,
                        }
                    )
    return expressions


class LocalTextEncoder:
    """Mean-pooled normalized encoder loaded only from a local model path."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str,
        batch_size: int = 64,
        max_length: int = 256,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        resolved = model_dir.expanduser().resolve()
        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            resolved,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            hidden_size = int(getattr(self.model.config, "hidden_size", 0) or 0)
            return np.zeros((0, hidden_size), dtype=np.float32)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                output = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(output.dtype)
                pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
            batches.append(pooled.float().cpu().numpy())
        return np.concatenate(batches, axis=0)


def cosine_matrix(
    left: Sequence[str],
    right: Sequence[str],
    encoder: Any,
) -> np.ndarray:
    if not left or not right:
        return np.zeros((len(left), len(right)), dtype=np.float32)
    left_vectors = np.asarray(encoder.encode(left), dtype=np.float32)
    right_vectors = np.asarray(encoder.encode(right), dtype=np.float32)
    return left_vectors @ right_vectors.T


def best_source_to_target_alignments(
    source_texts: Sequence[str],
    target_texts: Sequence[str],
    encoder: Any,
    *,
    return_matrix: bool = False,
    block_size: int = 512,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    """Find each source unit's nearest target without requiring a huge matrix."""

    if not source_texts or not target_texts:
        matrix = (
            np.zeros((len(source_texts), len(target_texts)), dtype=np.float32)
            if return_matrix
            else None
        )
        return [
            {
                "source_index": index,
                "source_text": text,
                "target_index": None,
                "target_text": None,
                "cosine": None,
            }
            for index, text in enumerate(source_texts)
        ], matrix

    source_vectors = np.asarray(encoder.encode(source_texts), dtype=np.float32)
    target_vectors = np.asarray(encoder.encode(target_texts), dtype=np.float32)
    matrix = (
        np.empty((len(source_texts), len(target_texts)), dtype=np.float32)
        if return_matrix
        else None
    )
    alignments: list[dict[str, Any]] = []
    on_gpu = getattr(getattr(encoder, "device", None), "type", None) == "cuda"
    if on_gpu:
        torch = encoder.torch
        source_gpu = torch.as_tensor(source_vectors, device=encoder.device)
        target_gpu = torch.as_tensor(target_vectors, device=encoder.device)
    for start in range(0, len(source_texts), block_size):
        if on_gpu:
            with torch.inference_mode():
                scores_gpu = source_gpu[start : start + block_size] @ target_gpu.T
                values, indices = scores_gpu.max(dim=1)
            best_indices = indices.cpu().numpy()
            best_scores = values.cpu().numpy()
            if matrix is not None:
                matrix[start : start + len(best_scores)] = scores_gpu.cpu().numpy()
        else:
            scores = source_vectors[start : start + block_size] @ target_vectors.T
            if matrix is not None:
                matrix[start : start + len(scores)] = scores
            best_indices = np.argmax(scores, axis=1)
            best_scores = np.max(scores, axis=1)
        for offset, (target_index, score) in enumerate(
            zip(best_indices.tolist(), best_scores.tolist())
        ):
            source_index = start + offset
            alignments.append(
                {
                    "source_index": source_index,
                    "source_text": source_texts[source_index],
                    "target_index": int(target_index),
                    "target_text": target_texts[int(target_index)],
                    "cosine": float(score),
                }
            )
    return alignments, matrix


def greedy_text_pairs(
    left_texts: Sequence[str],
    right_texts: Sequence[str],
    encoder: Any,
    *,
    minimum_cosine: float,
    candidates_per_left: int = 4,
    block_size: int = 512,
) -> list[tuple[int, int, float]]:
    """Memory-bounded greedy one-to-one matching from local text embeddings."""

    if not left_texts or not right_texts:
        return []
    left_vectors = np.asarray(encoder.encode(left_texts), dtype=np.float32)
    right_vectors = np.asarray(encoder.encode(right_texts), dtype=np.float32)
    candidate_rows: list[tuple[float, int, int]] = []
    keep = max(1, min(candidates_per_left, len(right_texts)))
    for start in range(0, len(left_texts), block_size):
        scores = left_vectors[start : start + block_size] @ right_vectors.T
        indices = np.argpartition(scores, -keep, axis=1)[:, -keep:]
        for offset in range(scores.shape[0]):
            left = start + offset
            for right in indices[offset].tolist():
                score = float(scores[offset, right])
                if score >= minimum_cosine:
                    candidate_rows.append((score, left, int(right)))
    candidate_rows.sort(reverse=True)
    used_left: set[int] = set()
    used_right: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for score, left, right in candidate_rows:
        if left in used_left or right in used_right:
            continue
        used_left.add(left)
        used_right.add(right)
        pairs.append((left, right, score))
    return sorted(pairs)


def greedy_one_to_one_pairs(
    matrix: np.ndarray,
    *,
    minimum_cosine: float,
) -> list[tuple[int, int, float]]:
    candidates = [
        (float(matrix[left, right]), left, right)
        for left in range(matrix.shape[0])
        for right in range(matrix.shape[1])
        if float(matrix[left, right]) >= minimum_cosine
    ]
    candidates.sort(reverse=True)
    used_left: set[int] = set()
    used_right: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for score, left, right in candidates:
        if left in used_left or right in used_right:
            continue
        used_left.add(left)
        used_right.add(right)
        pairs.append((left, right, score))
    return sorted(pairs)


def normalized_numbers(text: str) -> set[str]:
    return numeric_signatures(text)


def classify_frame_pair(
    source: dict[str, Any],
    recovered: dict[str, Any],
    *,
    cosine: float,
    complete_cosine: float,
    predicate_similarity: float | None = None,
    subject_similarity: float | None = None,
    object_similarity: float | None = None,
    component_complete_cosine: float = 0.50,
) -> tuple[str, list[str]]:
    """Classify a matched frame and expose every reason used.

    CONTRADICTED is reserved for directly testable polarity or quantity changes.
    Low embedding agreement for predicate/arguments is marked PARTIAL because a
    similarity model alone cannot distinguish paraphrase from role reversal.
    """

    source_q = source["qualifiers"]
    recovered_q = recovered["qualifiers"]
    changed: list[str] = []
    contradicted: list[str] = []
    if bool(source_q["negated"]) != bool(recovered_q["negated"]):
        contradicted.append("negation")
    source_numbers = normalized_numbers(source["text"])
    recovered_numbers = normalized_numbers(recovered["text"])
    if source_numbers and recovered_numbers and not source_numbers.issubset(
        recovered_numbers
    ):
        contradicted.append("quantity")
    elif source_numbers and not source_numbers.issubset(recovered_numbers):
        changed.append("quantity_missing")
    for name in ("modality", "cause_markers", "condition_markers", "comparison_markers"):
        source_values = set(source_q[name])
        recovered_values = set(recovered_q[name])
        if source_values and not recovered_values:
            changed.append(name)
    if source["subjects"] and not recovered["subjects"]:
        changed.append("subject_missing")
    elif (
        source["subjects"]
        and recovered["subjects"]
        and subject_similarity is not None
        and subject_similarity < component_complete_cosine
    ):
        changed.append("subject_mismatch_candidate")
    if source["objects"] and not recovered["objects"]:
        changed.append("object_missing")
    elif (
        source["objects"]
        and recovered["objects"]
        and object_similarity is not None
        and object_similarity < component_complete_cosine
    ):
        changed.append("object_mismatch_candidate")
    if (
        predicate_similarity is not None
        and predicate_similarity < component_complete_cosine
    ):
        changed.append("predicate_mismatch_candidate")
    if contradicted:
        return "CONTRADICTED", contradicted + changed
    if cosine >= complete_cosine and not changed:
        return "COMPLETE", []
    return "PARTIAL", changed or ["semantic_match_below_complete_threshold"]
