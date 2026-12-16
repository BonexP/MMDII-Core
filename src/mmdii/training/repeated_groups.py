"""Frozen v0.3.5 photo partitions over the validated r2 release."""

from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np

from mmdii.data.training_dataset import DatasetIndex, WeldRecord


SPLIT_PATH = Path(__file__).resolve().parents[3] / "configs/repeated_image_group_v0_3_5.csv"
_SHA256 = "821ce974988e6cf92f8709bfc3067822529b01d4eee772e90666e08f00bf7326"
_KEYS = {(n, repeat) for n in (5, 3) for repeat in range(1, 21)}


class RepeatedGroupIndex(DatasetIndex):
    """A photo partition validated independently of the release's fixed folds."""


def _checked_text(path: Path) -> str:
    # Universal newline decoding keeps the digest stable across Git checkouts.
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != _SHA256:
        raise ValueError(f"Frozen photo partitions failed SHA-256 verification: {path}")
    return text


def split_digest(path: Path = SPLIT_PATH) -> str:
    """Verify the frozen CSV and return its SHA-256 after LF normalization."""
    _checked_text(path)
    return _SHA256


def _photo_partition(
    records: tuple[WeldRecord, ...], nfold: int
) -> frozenset[frozenset[str]]:
    photos = [set() for _ in range(nfold)]
    for record in records:
        if record.fold not in range(nfold):
            raise ValueError(f"Fold outside 0..{nfold - 1} for {record.sample_id}")
        photos[record.fold].add(record.image_group)
    sizes = [len(fold) for fold in photos]
    if sum(sizes) != 24:
        raise ValueError("An image group crosses folds.")
    if max(sizes) - min(sizes) > 1:
        raise ValueError("Photo counts must be balanced across folds.")
    # Fold numbers are arbitrary when testing partition uniqueness.
    return frozenset(frozenset(fold) for fold in photos)


def _check_support(truth: np.ndarray, folds: np.ndarray, nfold: int) -> None:
    if len(np.unique(folds[truth[:, 2] == 1])) != 3:
        raise ValueError("The three Tunnel-positive photos must occupy distinct folds.")
    for fold in range(nfold):
        held = folds == fold
        if (np.ptp(truth[~held], axis=0) == 0).any():
            raise ValueError(f"Training fold {fold} lacks one class for a label.")
        # Some five-fold test sets have no positives or no negatives by design.
        if nfold == 3 and (np.ptp(truth[held], axis=0) == 0).any():
            raise ValueError(f"Three-fold validation fold {fold} lacks one class for a label.")


def load_partitions(
    index: DatasetIndex, path: Path = SPLIT_PATH
) -> dict[tuple[int, int], DatasetIndex]:
    """Apply all 40 audit splits to a verified r2 image_group index, in memory."""
    rows = csv.reader(_checked_text(path).splitlines())
    header = next(rows)
    ids = header[2:]
    records = index.records
    if (
        header[:2] != ["nfold", "repeat"]
        or len(ids) != len(set(ids))
        or len(ids) != 101
        or len(records) != 101
        or {r.sample_id for r in records} != set(ids)
        or len({r.weld_id for r in records}) != 101
    ):
        raise ValueError("Expected 101 distinct r2 sample IDs and welds matching the split CSV.")
    groups = {r.image_group for r in records}
    if len(groups) != 24 or "" in groups:
        raise ValueError("Expected 24 non-empty image groups.")
    if index.target_codes != ("flash", "blur", "tunnel"):
        raise ValueError("Expected the r2 target order flash, blur, tunnel.")
    truth = np.asarray([r.target for r in records])
    if len({r.image_group for r in records if r.target[2] == 1}) != 3:
        raise ValueError("Expected three Tunnel-positive photos.")

    seen = {_photo_partition(records, 5)}
    partitions: dict[tuple[int, int], DatasetIndex] = {}
    for n, repeat, *values in rows:
        nfold = int(n)
        key = nfold, int(repeat)
        if key not in _KEYS or key in partitions:
            raise ValueError(f"Unexpected or duplicate split key {key}.")
        assignments = dict(zip(ids, map(int, values), strict=True))
        projected = tuple(replace(r, fold=assignments[r.sample_id]) for r in records)
        partition = _photo_partition(projected, nfold)
        if partition in seen:
            raise ValueError(f"Duplicate photo partition at {key}.")
        seen.add(partition)
        _check_support(truth, np.array([r.fold for r in projected]), nfold)
        partitions[key] = RepeatedGroupIndex(index.release_directory, index.target_codes, projected)
    if partitions.keys() != _KEYS:
        raise ValueError("Expected 20 five-fold and 20 three-fold photo partitions.")
    return partitions
