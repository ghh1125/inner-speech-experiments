"""Input and output helpers shared by project modules."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any


JSONL_SUFFIXES = {".jsonl", ".train", ".dev", ".test", ".validation"}
SUPPORTED_DATA_SUFFIXES = {".json", ".parquet", *JSONL_SUFFIXES}
IGNORED_JSON_NAMES = {
    "dataset_info.json",
    "dataset_infos.json",
    "state.json",
}


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a UTF-8 JSONL file."""

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}.")
            yield value


def _records_from_json_value(value: Any, path: Path) -> Iterator[dict[str, Any]]:
    if isinstance(value, list):
        for index, record in enumerate(value):
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}[{index}].")
            yield record
        return

    if not isinstance(value, dict):
        raise ValueError(f"Expected an object or array in {path}.")

    for container_key in ("data", "records", "examples", "items"):
        nested = value.get(container_key)
        if isinstance(nested, list):
            yield from _records_from_json_value(nested, path)
            return

    for split_key in ("train", "validation", "dev", "test"):
        nested = value.get(split_key)
        if isinstance(nested, list):
            for record in _records_from_json_value(nested, path):
                record.setdefault("_source_split", split_key)
                yield record
            return

    yield value


def iter_json(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records from a JSON array, wrapper object, or single object."""

    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    yield from _records_from_json_value(value, path)


def iter_parquet(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records from a parquet shard without loading model code."""

    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "Reading parquet requires pyarrow, which is installed with datasets."
        ) from exc

    table = parquet.read_table(path)
    yield from table.to_pylist()


def iter_data_files(path: Path) -> Iterator[Path]:
    """Yield supported data files from one file or directory."""

    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_DATA_SUFFIXES:
            raise ValueError(f"Unsupported data file: {path}")
        yield path
        return

    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and candidate.suffix.lower() in SUPPORTED_DATA_SUFFIXES
        and candidate.name not in IGNORED_JSON_NAMES
        # Hugging Face snapshot downloads keep JSON lock/metadata files under
        # a hidden .cache directory. They are not dataset records and must not
        # be passed to dataset adapters before the actual parquet shards.
        and not any(part.startswith(".") for part in candidate.relative_to(path).parts)
    )
    if not files:
        raise FileNotFoundError(f"No supported data files found under {path}.")
    yield from files


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records from every supported file under ``path``."""

    for data_file in iter_data_files(path):
        suffix = data_file.suffix.lower()
        if suffix in JSONL_SUFFIXES:
            records = iter_jsonl(data_file)
        elif suffix == ".json":
            records = iter_json(data_file)
        elif suffix == ".parquet":
            records = iter_parquet(data_file)
        else:
            continue

        inferred_split = (
            suffix.lstrip(".") if suffix in JSONL_SUFFIXES - {".jsonl"} else None
        )
        for record in records:
            enriched = dict(record)
            enriched.setdefault("_source_file", data_file.name)
            if inferred_split is not None:
                enriched.setdefault("_source_split", inferred_split)
            yield enriched


def write_jsonl(
    path: Path,
    records: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> int:
    """Atomically write JSONL records and return the number written."""

    path = path.expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --overwrite.")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
                count += 1
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return count
