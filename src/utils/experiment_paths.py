"""Stable, self-describing output paths for reusable experiment artifacts."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.utils.io import iter_jsonl


_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


def slugify(value: object) -> str:
    """Convert one identity field into a filesystem-safe stable slug."""

    text = str(value or "unknown").strip().casefold().replace("/", "-")
    text = _SLUG_PATTERN.sub("-", text).strip("-")
    return text or "unknown"


@dataclass(frozen=True)
class ExperimentIdentity:
    dataset: str
    babeltele_model: str
    inference_model: str
    experiment: str

    @property
    def run_name(self) -> str:
        return "__".join(
            (
                slugify(self.dataset),
                slugify(self.babeltele_model),
                slugify(self.inference_model),
                slugify(self.experiment),
            )
        )

    def as_dict(self) -> dict[str, str]:
        return {**asdict(self), "run_name": self.run_name}


def identity_from_manifest(
    manifest_path: Path,
    *,
    experiment: str,
) -> ExperimentIdentity:
    """Read and validate the identity shared by successful manifest rows."""

    manifest_path = manifest_path.expanduser().resolve()
    datasets: set[str] = set()
    babeltele_models: set[str] = set()
    inference_models: set[str] = set()
    for row in iter_jsonl(manifest_path):
        if row.get("status") != "ok":
            continue
        datasets.add(str(row.get("dataset") or "unknown"))
        generator_model = str(
            row.get("generator_model")
            or row.get("generator_alias")
            or "unknown"
        )
        # Provider-qualified API names such as ``deepseek/model-name`` should
        # identify the actual generation model rather than duplicate provider.
        babeltele_models.add(generator_model.rstrip("/").split("/")[-1])
        inference_models.add(
            str(
                row.get("mechanism_model")
                or row.get("inference_model")
                or "unknown"
            )
        )
    if not datasets:
        raise ValueError(f"No successful rows found in {manifest_path}.")
    fields: dict[str, set[str]] = {
        "dataset": datasets,
        "BabelTele model": babeltele_models,
        "inference model": inference_models,
    }
    mixed = {name: values for name, values in fields.items() if len(values) != 1}
    if mixed:
        details = "; ".join(
            f"{name}={sorted(values)}" for name, values in mixed.items()
        )
        raise ValueError(
            "One reusable experiment directory must have one identity; " + details
        )
    return ExperimentIdentity(
        dataset=next(iter(datasets)),
        babeltele_model=next(iter(babeltele_models)),
        inference_model=next(iter(inference_models)),
        experiment=experiment,
    )


def resolve_experiment_output(
    *,
    manifest_path: Path,
    experiment: str,
    output: Path | None,
    output_root: Path,
) -> tuple[Path, ExperimentIdentity]:
    """Return an explicit output or the standard identity-based directory."""

    identity = identity_from_manifest(manifest_path, experiment=experiment)
    if output is None:
        resolved = output_root.expanduser().resolve() / identity.run_name
    else:
        resolved = output.expanduser().resolve()
    return resolved, identity


def identity_metadata(
    identity: ExperimentIdentity,
    *,
    manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Reusable metadata block embedded in every experiment summary."""

    return {
        **identity.as_dict(),
        "manifest": str(manifest_path.expanduser().resolve()),
        "output_dir": str(output_dir.expanduser().resolve()),
    }
