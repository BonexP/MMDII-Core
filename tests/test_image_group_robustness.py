from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import unittest


CORE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = CORE_ROOT / "scripts" / "run_image_group_robustness_suite.sh"
TREE_CONFIG = CORE_ROOT / "configs" / "tree_interval_v0_3_3.toml"
DEEP_CONFIG = CORE_ROOT / "configs" / "time_frequency_v0_3_1_pure_deep.toml"

import sys

sys.path.insert(0, str(CORE_ROOT / "scripts"))
import summarize_image_group_robustness as summary  # noqa: E402


def _bash() -> str | None:
    for candidate in (
        shutil.which("bash"),
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files\Git\bin\bash.exe",
    ):
        if candidate and Path(candidate).exists() and "WindowsApps" not in candidate:
            try:
                result = subprocess.run(
                    [candidate, "--version"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0:
                return candidate
    return None


def _rows() -> list[dict[str, str]]:
    rows = []
    for fold in range(5):
        for offset in range(2):
            flash = (fold + offset) % 2 == 0
            tunnel = fold == 0 and offset == 0
            rows.append(
                {
                    "sample_id": f"s-{fold}-{offset}",
                    "weld_id": f"w-{fold}-{offset}",
                    "image_group": f"g-{fold}",
                    "fold": str(fold),
                    "target_codes_json": json.dumps(
                        [code for code, present in (("flash", flash), ("tunnel", tunnel)) if present]
                    ),
                    "prob_flash": "0.8" if flash else "0.2",
                    "prob_blur": "0.75" if offset == 0 else "0.25",
                    "prob_tunnel": "0.9" if tunnel else "0.1",
                }
            )
    return rows


class ImageGroupRobustnessTests(unittest.TestCase):
    def test_existing_configs_support_the_declared_model_arms(self) -> None:
        tree = tomllib.loads(TREE_CONFIG.read_text(encoding="utf-8"))
        deep = tomllib.loads(DEEP_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(tree["tree"]["feature_set"], "stats18")
        self.assertEqual(tree["tree"]["learner"], "extra_trees")
        self.assertEqual(deep["representation"]["name"], "dwt_swt_db4")
        self.assertEqual(deep["representation"]["fusion"], "raw_plus_dwt")
        self.assertIn("convnext2d_lite", deep["matrix"]["encoders"])
        self.assertEqual(deep["experiment"]["aggregator"], "mean")
        self.assertIn("--encoder convnext2d_lite", SCRIPT.read_text(encoding="utf-8"))

    def test_fold_without_positive_keeps_ap_undefined(self) -> None:
        metrics = summary.calculate_run_metrics(_rows(), ("flash", "blur", "tunnel"))
        tunnel = metrics["folds"][1]
        self.assertEqual(tunnel["positive_counts"]["tunnel"], 0)
        self.assertIsNone(tunnel["per_code_ap"]["tunnel"])
        self.assertEqual(metrics["defined_fold_count_per_code"]["tunnel"], 1)
        self.assertIsNotNone(metrics["pooled_per_code_ap"]["tunnel"])
        self.assertEqual(metrics["fold_count"], 5)
        self.assertEqual(metrics["image_group_count"], 5)

    def test_average_precision_groups_tied_scores(self) -> None:
        value = summary._ap(
            summary.np.asarray([1, 0], dtype=int),
            summary.np.asarray([0.5, 0.5], dtype=float),
        )
        self.assertEqual(value, 0.5)
        self.assertEqual(
            summary._ap(
                summary.np.asarray([1, 0], dtype=int),
                summary.np.asarray([0.9, 0.1], dtype=float),
            ),
            1.0,
        )
        self.assertEqual(
            summary._ap(
                summary.np.asarray([1, 0], dtype=int),
                summary.np.asarray([0.1, 0.9], dtype=float),
            ),
            0.5,
        )

    def test_rejects_image_group_split_across_folds(self) -> None:
        rows = _rows()
        rows[0]["image_group"] = "shared"
        rows[2]["image_group"] = "shared"
        with self.assertRaisesRegex(ValueError, "image groups cross folds"):
            summary.calculate_run_metrics(rows)

    def test_rejects_non_finite_or_out_of_range_probability(self) -> None:
        rows = _rows()
        rows[0]["prob_flash"] = "nan"
        with self.assertRaisesRegex(ValueError, "invalid probability"):
            summary.calculate_run_metrics(rows)

    def test_summarize_writes_six_run_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for seed in (7, 17, 27):
                for model in summary.MODEL_NAMES:
                    run = root / f"seed-{seed}-{model}"
                    run.mkdir()
                    (run / ".complete").touch()
                    config = {
                        "seed": seed,
                        "fold_scheme": "image_group",
                        "fold_count": 5,
                        "release_directory": f"/datasets/{summary.RELEASE_NAME}",
                        "target_codes": list(summary.TARGET_CODES),
                    }
                    if model == "extra_trees_stats18":
                        config.update(
                            mode="random_forest",
                            tree={
                                "learner": "extra_trees",
                                "feature_set": "stats18",
                            },
                        )
                    else:
                        config.update(
                            mode="window_mil",
                            aggregator="mean",
                            representation={
                                "name": "dwt_swt_db4",
                                "encoder": "convnext2d_lite",
                                "fusion": "raw_plus_dwt",
                            },
                        )
                    (run / "run_config.json").write_text(
                        json.dumps(config), encoding="utf-8"
                    )
                    (run / "training_summary.json").write_text(
                        json.dumps({"sample_count": 101}), encoding="utf-8"
                    )
                    (run / "fold_metrics.json").write_text(
                        json.dumps([{} for _ in range(5)]), encoding="utf-8"
                    )
                    fields = (
                        "sample_id",
                        "weld_id",
                        "image_group",
                        "fold",
                        "target_codes_json",
                        "prob_flash",
                        "prob_blur",
                        "prob_tunnel",
                    )
                    with (run / "oof_predictions.csv").open(
                        "w", newline="", encoding="utf-8"
                    ) as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        writer.writeheader()
                        sample = 0
                        for fold in range(5):
                            fold_size = 21 if fold == 0 else 20
                            groups_in_fold = 4 if fold == 4 else 5
                            for offset in range(fold_size):
                                defects = []
                                if (sample + seed) % 2 == 0:
                                    defects.append("flash")
                                if sample % 3 == 0:
                                    defects.append("blur")
                                if fold == 0 and offset < 3:
                                    defects.append("tunnel")
                                writer.writerow(
                                    {
                                        "sample_id": f"s-{sample}",
                                        "weld_id": f"w-{sample}",
                                        "image_group": f"g-{fold}-{offset % groups_in_fold}",
                                        "fold": fold,
                                        "target_codes_json": json.dumps(defects),
                                        "prob_flash": "0.8" if "flash" in defects else "0.2",
                                        "prob_blur": "0.8" if "blur" in defects else "0.2",
                                        "prob_tunnel": "0.9" if "tunnel" in defects else "0.1",
                                    }
                                )
                                sample += 1

            payload = summary.summarize(root)

            self.assertEqual(payload["run_count"], 6)
            self.assertEqual(len(payload["seed_summary"]), 2)
            self.assertTrue((root / "run_metrics.csv").is_file())
            self.assertTrue((root / "seed_summary.csv").is_file())
            self.assertTrue((root / "summary.json").is_file())
            tunnel_runs = [
                run for run in payload["runs"] if run["model"] == "extra_trees_stats18"
            ]
            self.assertTrue(
                all(run["defined_fold_count_per_code"]["tunnel"] == 1 for run in tunnel_runs)
            )
            changed_run = (
                root / "seed-7-extra_trees_stats18" / "oof_predictions.csv"
            )
            with changed_run.open(newline="", encoding="utf-8") as handle:
                changed_rows = list(csv.DictReader(handle))
            for row in changed_rows:
                if row["image_group"] == "g-0-0":
                    row["image_group"] = "renamed-g-0-0"
            with changed_run.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=changed_rows[0])
                writer.writeheader()
                writer.writerows(changed_rows)
            with self.assertRaisesRegex(ValueError, "identical sample, label"):
                summary.summarize(root)

    def test_runner_declares_two_arms_and_validates_before_marker(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('SEEDS="${SEEDS:-7 17 27}"', text)
        self.assertIn("run_one \"$seed\" extra_trees_stats18", text)
        self.assertIn("run_one \"$seed\" raw_dwt_convnext2d_lite_mean", text)
        self.assertIn('--expected-run-count "$PLANNED"', text)
        self.assertIn('--expected-fold-scheme "$FOLD_SCHEME"', text)
        self.assertIn("scripts/summarize_image_group_robustness.py", text)
        self.assertIn('"weld-independent-v0-2-1-r2"', text)
        self.assertIn("len(image_groups) != 24", text)
        training = text.index('"$PYTHON" scripts/train_baseline.py "${args[@]}"')
        validation = text.index('validate_run "$destination" "$seed" "$model" true', training)
        marker = text.index('touch "$destination/.complete"', validation)
        self.assertLess(training, validation)
        self.assertLess(validation, marker)
        self.assertIn("tree.get(key) != value", text)
        self.assertIn("representation.get(key) != value", text)

    def test_runner_embedded_validator_accepts_both_pinned_models(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        validator = text.split("<<'PY'\n", maxsplit=1)[1].split("\nPY\n", maxsplit=1)[0]
        compile(validator, str(SCRIPT), "exec")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            release = root / summary.RELEASE_NAME
            oof_path = root / "oof_predictions.csv"
            with oof_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("sample_id", "image_group"))
                writer.writeheader()
                for index in range(101):
                    writer.writerow(
                        {
                            "sample_id": f"s-{index}",
                            "image_group": f"g-{index % 24}",
                        }
                    )
            for model in summary.MODEL_NAMES:
                config = {
                    "seed": 7,
                    "fold_scheme": "image_group",
                    "fold_count": 5,
                    "release_directory": str(release.resolve()),
                    "target_codes": list(summary.TARGET_CODES),
                }
                if model == "extra_trees_stats18":
                    config.update(
                        mode="random_forest",
                        aggregator="mean",
                        tree={
                            "learner": "extra_trees",
                            "n_estimators": 300,
                            "min_samples_leaf": 1,
                            "max_features": "sqrt",
                            "max_depth": None,
                            "criterion": "gini",
                            "class_weight": "balanced",
                            "bootstrap": False,
                            "feature_set": "stats18",
                            "interval_features": False,
                            "process_features": False,
                            "duration_feature": False,
                            "tune": False,
                            "statistical_features": {"feature_count": 18},
                        },
                    )
                else:
                    config.update(
                        mode="window_mil",
                        aggregator="mean",
                        epochs=20,
                        batch_size=4,
                        learning_rate=0.001,
                        weight_decay=0.0001,
                        optimizer="adamw",
                        early_stopping_patience=0,
                        device="auto",
                        pipeline_backend="cuda",
                        target_fs=5400.0,
                        window_seconds=2.0,
                        stride_seconds=1.0,
                        augmentation={"enabled": False},
                        model={
                            "hidden_channels": 32,
                            "embedding_dim": 64,
                            "kernel_size": 31,
                            "block_count": 2,
                            "dropout": 0.1,
                        },
                        representation={
                            "name": "dwt_swt_db4",
                            "encoder": "convnext2d_lite",
                            "fusion": "raw_plus_dwt",
                            "normalization": "per_channel_zscore",
                            "dwt_wavelet": "db4",
                            "dwt_level": 5,
                        },
                    )
                config_path = root / f"{model}.json"
                config_path.write_text(json.dumps(config), encoding="utf-8")
                result = subprocess.run(
                    [
                        sys.executable,
                        "-",
                        str(config_path),
                        str(release),
                        "7",
                        model,
                        str(oof_path),
                    ],
                    input=validator,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(_bash(), "bash is not available")
    def test_runner_shell_syntax_and_usage(self) -> None:
        bash = _bash()
        assert bash is not None
        result = subprocess.run(
            [bash, "-n", str(SCRIPT)], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(
            [bash, str(SCRIPT)], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
