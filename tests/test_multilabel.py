from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


CORE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE_ROOT / "src"))

from mmdii.evaluation.multilabel import (
    compute_positive_class_weights,
    evaluate_multilabel,
)


class MultilabelEvaluationTests(unittest.TestCase):
    def test_positive_weights_use_only_training_targets(self) -> None:
        targets = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            dtype=np.float64,
        )

        weights = compute_positive_class_weights(targets)

        np.testing.assert_allclose(weights, [0.5, 2.0])

    def test_rejects_training_target_without_both_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "one class"):
            compute_positive_class_weights(np.zeros((3, 1), dtype=np.float64))

    def test_rejects_non_binary_truth_before_loading_optional_metrics(self) -> None:
        with self.assertRaisesRegex(ValueError, "zero and one"):
            evaluate_multilabel(
                np.array([[2.0]], dtype=np.float64),
                np.array([[0.5]], dtype=np.float64),
                target_codes=("flash",),
            )

    def test_rejects_ranking_scores_with_a_shape_different_from_probabilities(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid shapes"):
            evaluate_multilabel(
                np.array([[0.0], [1.0]]),
                np.array([[0.2], [0.8]]),
                target_codes=("flash",),
                ranking_scores=np.array([[0.1, 0.2], [0.3, 0.4]]),
            )

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn") is not None,
        "scikit-learn train extra is not installed",
    )
    def test_ranking_scores_drive_ap_but_probabilities_drive_brier_and_threshold_metrics(self) -> None:
        truth = np.array([[0.0], [1.0], [0.0]])
        probabilities = np.array([[0.9], [0.8], [0.1]])
        ranking_scores = np.array([[-1.0], [2.0], [0.0]])

        report = evaluate_multilabel(
            truth,
            probabilities,
            target_codes=("flash",),
            ranking_scores=ranking_scores,
        )

        self.assertEqual(report["per_code"]["flash"]["pr_auc"], 1.0)
        self.assertEqual(report["per_code"]["flash"]["recall"], 1.0)
        self.assertAlmostEqual(report["per_code"]["flash"]["brier"], 0.2866666667)
        self.assertAlmostEqual(report["macro_brier"], 0.2866666667)

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn") is not None,
        "scikit-learn train extra is not installed",
    )
    def test_reports_per_code_metrics_and_undefined_positive_code(self) -> None:
        truth = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            dtype=np.float64,
        )
        probabilities = np.array(
            [[0.1, 0.2], [0.9, 0.4], [0.8, 0.3]],
            dtype=np.float64,
        )

        report = evaluate_multilabel(
            truth,
            probabilities,
            target_codes=("flash", "pore"),
            threshold=0.5,
        )

        self.assertGreater(report["per_code"]["flash"]["pr_auc"], 0.9)
        self.assertEqual(report["per_code"]["flash"]["recall"], 1.0)
        self.assertIsNone(report["per_code"]["pore"]["pr_auc"])
        self.assertIsNone(report["per_code"]["pore"]["brier"])
        self.assertEqual(report["per_code"]["pore"]["valid_positive_count"], 0)
        self.assertEqual(report["valid_code_count"], 1)
        self.assertAlmostEqual(report["per_code"]["pore"]["brier_all"], 0.29 / 3)
        self.assertAlmostEqual(report["macro_brier"], 0.06 / 3)
        self.assertAlmostEqual(report["macro_brier_all"], 0.35 / 6)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn not installed")
    def test_single_class_folds_keep_probability_errors_and_ap_conventions(self) -> None:
        report = evaluate_multilabel(
            np.array([[1, 0], [1, 0]]),
            np.array([[0.5, 1], [0.0, 1]]),
            target_codes=("flash", "tunnel"),
        )
        self.assertEqual(report["macro_pr_auc"], 1.0)
        self.assertEqual(report["macro_recall"], 0.5)
        self.assertAlmostEqual(report["macro_f1"], 2 / 3)
        self.assertIsNone(report["per_code"]["tunnel"]["pr_auc"])
        self.assertEqual(report["per_code"]["tunnel"]["brier_all"], 1.0)
        self.assertEqual(report["macro_brier_all"], 3.25 / 4)


if __name__ == "__main__":
    unittest.main()
