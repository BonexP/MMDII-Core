"""Run or verify one v0.3.5 photograph partition, fitting seed and model."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mmdii.data.training_dataset import DatasetIndex
from mmdii.evaluation.multilabel import evaluate_multilabel
from mmdii.reporting import configure_logging
from mmdii.training.cross_validation import (
    ExperimentConfig, load_experiment_config, run_cross_validation, validate_experiment_config,
)
from mmdii.training.repeated_groups import load_partitions, split_digest
from validate_tracked_outputs import validate_run

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("extra_trees_stats18", "raw_dwt_convnext2d_lite_mean")
SEEDS = (7, 17, 27)
TARGETS = ("flash", "blur", "tunnel")
RELEASE = "weld-independent-v0-2-1-r2"
# Hash the artifact inventory, excluding machine-specific publication paths.
ARTIFACTS_SHA256 = "6f750575d4674918d1cb596c0d84a3bea00ec2bb4bf2c6dd4fb2fd113a9003d9"
BASES = {
    MODELS[0]: ("tree_interval_v0_3_3.toml", "445de42c9135992f50e8e7959b0b5c01c0ebdcf0016d018eaa133534422af91a"),
    MODELS[1]: ("time_frequency_v0_3_1_pure_deep.toml", "423107bf6f4dfdbb28260b5635b5d0e98831640a348541633017e1841f8c4223"),
}
OUTPUTS = ("run_config.json", "oof_predictions.csv", "fold_metrics.json", "training_summary.json")


def _hash_files(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        # Git checkouts on Windows can have CRLF even if the Pod wrote LF.
        digest.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=1)
def training_digest() -> str:
    src = ROOT / "src/mmdii"
    paths = [src / "evaluation/multilabel.py", Path(__file__)]
    for folder in ("training", "models", "data"):
        paths.extend(sorted((src / folder).rglob("*.py")))
    return _hash_files(paths)


def load_study(release: Path) -> dict[tuple[int, int], DatasetIndex]:
    release = release.resolve()
    manifest = json.loads((release / "dataset_manifest.json").read_text(encoding="utf-8"))
    inventory = json.dumps(manifest["artifacts"], sort_keys=True).encode()
    if manifest["release_id"] != RELEASE or hashlib.sha256(inventory).hexdigest() != ARTIFACTS_SHA256:
        raise ValueError(f"Expected the published {RELEASE} artifact inventory")
    index = DatasetIndex.from_release(release, TARGETS, fold_scheme="image_group")
    return load_partitions(index)


def build_config(index: DatasetIndex, destination: Path, seed: int, model: str,
                 smoke: bool = False) -> ExperimentConfig:
    if seed not in SEEDS or model not in MODELS:
        raise ValueError("Unexpected seed or model for v0.3.5")
    name, expected = BASES[model]
    path = ROOT / "configs" / name
    if hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() != expected:
        raise ValueError(f"Base config differs from v0.3.4: {name}")
    base = load_experiment_config(path)
    config = replace(
        base, release_directory=index.release_directory, output_directory=destination.resolve(),
        fold_scheme="image_group", fold_count=len({r.fold for r in index.records}),
        seed=seed, run_folds=(0,) if smoke else (),
    )
    if model == MODELS[1]:
        config = replace(config, epochs=1 if smoke else 20,
                         representation=replace(base.representation, encoder="convnext2d_lite"))
    validate_experiment_config(config)
    return config


def _identity(repeat: int, model: str, smoke: bool) -> dict:
    return {"repeat": repeat, "study_model": model, "smoke": smoke,
            "split_sha256": split_digest(), "training_sha256": training_digest(),
            "artifacts_sha256": ARTIFACTS_SHA256, "base_sha256": BASES[model][1]}


def _check_config(saved: dict, config: ExperimentConfig, repeat: int, model: str, smoke: bool) -> None:
    expected = json.loads(json.dumps(asdict(config), default=str))
    # Results can be pulled into a different checkout. Inputs are identified by digest.
    for key in ("release_directory", "output_directory", "config_path"):
        expected.pop(key)
    expected.update(_identity(repeat, model, smoke))
    tree = saved.get("tree", {})
    for key, value in expected.pop("tree").items():
        if key not in tree or tree[key] != value:
            raise ValueError(f"Unexpected tree.{key}")
    for key, value in expected.items():
        if key not in saved or saved[key] != value:
            raise ValueError(f"Unexpected run_config.{key}")
    if model == MODELS[1]:
        if saved.get("model_metadata", {}).get("parameter_count") != 307843:
            raise ValueError("Unexpected neural parameter count")
    elif tree.get("effective_bootstrap") is not False or tree.get("statistical_features", {}).get("feature_count") != 18:
        raise ValueError("Expected non-bootstrap stats18 ExtraTrees")


def _check_metrics(saved, expected, field="fold_metrics"):
    if isinstance(expected, dict):
        for key, value in expected.items():
            _check_metrics(saved[key], value, f"{field}.{key}")
    elif isinstance(expected, float):
        if not math.isclose(saved, expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Inconsistent {field}")
    elif saved != expected:
        raise ValueError(f"Inconsistent {field}")


def _verify(index, destination, repeat, seed, model, smoke, require_marker):
    config = build_config(index, destination, seed, model, smoke)
    folds = list(config.run_folds or range(config.fold_count))
    records = {r.sample_id: r for r in index.records if r.fold in folds}
    result = validate_run(destination, allow_partial=smoke, allow_unmarked=not require_marker,
                          expected_weld_count=len(records), expected_fold_count=len(folds),
                          expected_fold_scheme="image_group")
    if result["errors"]:
        raise ValueError(", ".join(result["errors"]))
    if require_marker and (destination / ".complete").read_text().strip() != _hash_files(destination / n for n in OUTPUTS):
        raise ValueError("Output digest mismatch")
    saved, reports, summary = [json.loads((destination / path).read_text(encoding="utf-8"))
                               for path in (OUTPUTS[0], OUTPUTS[2], OUTPUTS[3])]
    _check_config(saved, config, repeat, model, smoke)
    _check_metrics(summary, {"mode": config.mode, "aggregator": config.aggregator,
                             "fold_count": config.fold_count, "completed_fold_count": len(folds),
                             "run_folds": folds, "fold_scheme": "image_group", "sample_count": len(records)},
                   "training_summary")
    if reports != summary["fold_metrics"] or [r["fold"] for r in reports] != folds:
        raise ValueError("Missing or inconsistent fold reports")
    with (destination / "oof_predictions.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        names = ["sample_id", "weld_id", "image_group", "fold", "target_codes_json",
                 *(f"prob_{code}" for code in TARGETS)]
        if reader.fieldnames != names:
            raise ValueError("Unexpected OOF columns")
        rows = {row["sample_id"]: row for row in reader}
    if rows.keys() != records.keys():
        raise ValueError("OOF IDs differ from the frozen partition")
    for key, record in records.items():
        row = rows[key]
        if (row["weld_id"] != record.weld_id or row["image_group"] != record.image_group
                or int(row["fold"]) != record.fold or json.loads(row["target_codes_json"]) != list(record.defect_codes)):
            raise ValueError(f"Incorrect weld, photo, fold or labels for {key}")
    for fold, report in zip(folds, reports, strict=True):
        held = [r for r in records.values() if r.fold == fold]
        truth = np.asarray([r.target for r in held])
        scores = np.asarray([[float(rows[r.sample_id][f"prob_{code}"]) for code in TARGETS] for r in held])
        metrics = evaluate_multilabel(truth, scores, target_codes=TARGETS)
        if model == MODELS[0]:
            metrics.update(model_family="extra_trees", feature_count=18, effective_bootstrap=False)
        else:
            metrics.update(epochs_ran=config.epochs, best_epoch=config.epochs, scheduler="none",
                           amp_enabled=False, augmentation_enabled=False, early_stopping_monitor=None)
            if len(report["training_history"]) != config.epochs:
                raise ValueError("Incomplete neural training history")
        _check_metrics(report, metrics)


def validate_result(index: DatasetIndex, destination: Path, repeat: int,
                    seed: int, model: str, smoke: bool = False) -> None:
    """Fail closed on missing, stale, ill-formed or incorrectly paired records."""
    try:
        _verify(index, destination, repeat, seed, model, smoke, require_marker=not smoke)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, IndexError, csv.Error) as exc:
        raise ValueError(f"Invalid result {destination.name}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nfold", type=int, choices=(5, 3), required=True)
    parser.add_argument("--repeat", type=int, choices=range(1, 21), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    configure_logging()
    dest = args.output_dir.resolve()
    if any((dest / name).exists() for name in (*OUTPUTS, ".complete")):
        raise ValueError("Existing experiment artifacts. Use the suite to resume.")
    if args.model == MODELS[1]:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for the neural experiment")
    index = load_study(args.release_dir)[args.nfold, args.repeat]
    config = build_config(index, dest, args.seed, args.model, args.smoke)
    identity = _identity(args.repeat, args.model, args.smoke)
    run_cross_validation(index, config)
    config_path = dest / "run_config.json"
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    saved.update(identity)
    config_path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _verify(index, dest, args.repeat, args.seed, args.model, args.smoke, require_marker=False)
    if not args.smoke:
        temp = dest / ".complete.tmp"
        temp.write_text(_hash_files(dest / n for n in OUTPUTS) + "\n", encoding="ascii")
        temp.replace(dest / ".complete")


if __name__ == "__main__":
    main()
