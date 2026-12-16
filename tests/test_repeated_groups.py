"""Check the frozen photo experiment using the tracked v0.3.4 label metadata."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest


CORE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE_ROOT / "src"))

from mmdii.data.training_dataset import DatasetIndex, WeldRecord, target_vector
from mmdii.training.cross_validation import (
    ExperimentConfig,
    _validate_config,
    _validate_index,
    validate_experiment_config,
)
from mmdii.training.repeated_groups import SPLIT_PATH, load_partitions, split_digest


def original_index() -> DatasetIndex:
    path = (CORE_ROOT / "outputs/image-group-robustness-v0-3-4"
            / "seed-7-extra_trees_stats18/oof_predictions.csv")
    codes = ("flash", "blur", "tunnel")
    records = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            defects = tuple(json.loads(row["target_codes_json"]))
            records.append(WeldRecord(
                sample_id=row["sample_id"], weld_id=row["weld_id"],
                image_group=row["image_group"], fold=int(row["fold"]),
                target=target_vector(defects, codes), defect_codes=defects,
                is_normal=not defects, signal_path=Path(row["sample_id"]), metadata=(),
            ))
    return DatasetIndex(Path("release"), codes, tuple(records))


class RepeatedGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = original_index()
        cls.partitions = load_partitions(cls.index)

    def test_fixed_partitions_preserve_records_and_single_class_test_folds(self):
        self.assertEqual(set(self.partitions), {(n, r) for n in (5, 3) for r in range(1, 21)})
        for (nfold, _), part in self.partitions.items():
            for src, out in zip(self.index.records, part.records, strict=True):
                self.assertEqual(src, replace(out, fold=src.fold))
            sizes = [len({r.image_group for r in part.records if r.fold == f}) for f in range(nfold)]
            self.assertEqual(sorted(sizes), [8, 8, 8] if nfold == 3 else [4, 5, 5, 5, 5])
        held = [r.target for r in self.partitions[5, 16].records if r.fold == 4]
        self.assertEqual(held, [(1, 0, 0)] * 19)

    def test_hash_handles_git_newlines_and_rejects_modified_folds(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "copy.csv"
            text = SPLIT_PATH.read_text(encoding="utf-8")
            path.write_bytes(text.replace("\n", "\r\n").encode())
            self.assertEqual(split_digest(path), split_digest())
            path.write_text(text.replace("\n5,1,1,", "\n5,1,2,", 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                split_digest(path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_partitions(self.index, path)

    def test_missing_or_duplicate_weld_is_rejected(self):
        rows = self.index.records
        for records in (rows[1:], (rows[1], *rows[1:])):
            with self.assertRaisesRegex(ValueError, "101 distinct"):
                load_partitions(DatasetIndex(Path("release"), self.index.target_codes, records))

    def test_invalid_source_partition_and_relabelled_duplicate_are_rejected(self):
        rows = self.index.records
        repeated = self.partitions[5, 1].records
        for records, expected in (
            ((replace(rows[0], fold=-1), *rows[1:]), "outside"),
            ((*rows[:2], replace(rows[2], fold=0), *rows[3:]), "crosses"),
            (tuple(replace(r, fold=(r.fold + 1) % 5) for r in repeated), "Duplicate photo"),
        ):
            with self.assertRaisesRegex(ValueError, expected):
                load_partitions(DatasetIndex(Path("release"), self.index.target_codes, records))

    def test_training_without_negative_class_is_rejected(self):
        records = tuple(replace(r, target=(1, *r.target[1:])) for r in self.index.records)
        with self.assertRaisesRegex(ValueError, "Training fold"):
            load_partitions(DatasetIndex(Path("release"), self.index.target_codes, records))

    def test_three_folds_require_external_group_index_and_compatible_settings(self):
        base = replace(ExperimentConfig.for_test(), fold_scheme="image_group")
        _validate_config(base)
        _validate_index(self.index, base)
        three = replace(base, fold_count=3)
        validate_experiment_config(three)
        part = self.partitions[3, 1]
        _validate_index(part, three)
        plain = DatasetIndex(part.release_directory, part.target_codes, part.records)
        with self.assertRaisesRegex(ValueError, "validated repeated"):
            _validate_index(plain, three)
        with self.assertRaisesRegex(ValueError, "fold_count"):
            _validate_config(three)
        with self.assertRaisesRegex(ValueError, "fold_count"):
            validate_experiment_config(replace(three, fold_scheme="weld_independent"))
        with self.assertRaisesRegex(ValueError, "inner_folds"):
            validate_experiment_config(replace(three, mode="second_stage"))
        with self.assertRaisesRegex(ValueError, "image_group"):
            _validate_index(self.partitions[5, 1], ExperimentConfig.for_test())
