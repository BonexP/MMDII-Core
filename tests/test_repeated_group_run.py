"""Check v0.3.5 protocol compatibility and verification against real archived OOFs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import repeated_group_run as run
from test_repeated_groups import original_index


class RepeatedRunTests(unittest.TestCase):
    def setUp(self):
        self.index = original_index()
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)

    def archive(self, model):
        return ROOT / "outputs/image-group-robustness-v0-3-4" / f"seed-7-{model}"

    def test_resolved_configs_match_both_historical_arms(self):
        for model in run.MODELS:
            cfg = run.build_config(self.index, self.output, 7, model)
            saved = json.loads((self.archive(model) / "run_config.json").read_text())
            saved.update(run._identity(1, model, False))
            run._check_config(saved, cfg, 1, model, False)
            saved["seed"] = 17
            with self.assertRaisesRegex(ValueError, "seed"):
                run._check_config(saved, cfg, 1, model, False)
            self.assertEqual(run.build_config(self.index, self.output, 7, model, True).run_folds, (0,))

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "needs the training extra")
    def test_validation_rejects_stale_config_bad_digest_and_wrong_partition(self):
        # Replay a known fold assignment in a temporary directory. The new
        # all-label Brier fields did not exist in the historical archive.
        import csv
        for model in run.MODELS:
            source = self.archive(model)
            for name in run.OUTPUTS:
                shutil.copyfile(source / name, self.output / name)
            config = self.output / "run_config.json"
            saved = json.loads(config.read_text())
            saved.update(run._identity(1, model, False))
            config.write_text(json.dumps(saved))
            summary = self.output / "training_summary.json"
            payload = json.loads(summary.read_text())
            with (source / "oof_predictions.csv").open(encoding="utf-8", newline="") as handle:
                rows = {r["sample_id"]: r for r in csv.DictReader(handle)}
            for fold in payload["fold_metrics"]:
                subset = [r for r in self.index.records if r.fold == fold["fold"]]
                errors = []
                for j, code in enumerate(run.TARGETS):
                    err = np.mean([(r.target[j] - float(rows[r.sample_id]["prob_" + code])) ** 2 for r in subset])
                    fold["per_code"][code]["brier_all"] = err
                    errors.append(err)
                fold["macro_brier_all"] = np.mean(errors)
            summary.write_text(json.dumps(payload))
            (self.output / "fold_metrics.json").write_text(json.dumps(payload["fold_metrics"]))
            marker = self.output / ".complete"
            marker.write_text(run._hash_files(self.output / name for name in run.OUTPUTS))
            run.validate_result(self.index, self.output, 1, 7, model)
            with self.assertRaisesRegex(ValueError, "repeat"):
                run.validate_result(self.index, self.output, 2, 7, model)
            with self.assertRaisesRegex(ValueError, "photo, fold"):
                run.validate_result(run.load_partitions(self.index)[5, 1], self.output, 1, 7, model)
            config.write_text(config.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "digest"):
                run.validate_result(self.index, self.output, 1, 7, model)
            marker.unlink()
            with self.assertRaisesRegex(ValueError, "missing .complete"):
                run.validate_result(self.index, self.output, 1, 7, model)
