"""Summarize completed image-group-disjoint robustness runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Sequence

import numpy as np

from validate_tracked_outputs import validate_run


TARGET_CODES = ("flash", "blur", "tunnel")
RELEASE_NAME = "weld-independent-v0-2-1-r2"
IMAGE_GROUP_COUNT = 24
MODEL_NAMES = (
    "extra_trees_stats18",
    "raw_dwt_convnext2d_lite_mean",
)
METRIC_NAMES = ("pooled_macro_ap", "fold_mean_macro_ap")


def model_name_from_config(config: dict[str, Any]) -> str:
    """Return the planned model arm or reject an unexpected run."""

    if config.get("mode") == "random_forest":
        tree = config.get("tree", {})
        if (
            tree.get("learner") == "extra_trees"
            and tree.get("feature_set") == "stats18"
            and not tree.get("process_features", False)
            and not tree.get("interval_features", False)
            and not tree.get("duration_feature", False)
        ):
            return "extra_trees_stats18"
    if config.get("mode") == "window_mil":
        representation = config.get("representation", {})
        if (
            config.get("aggregator") == "mean"
            and representation.get("name") == "dwt_swt_db4"
            and representation.get("encoder") == "convnext2d_lite"
            and representation.get("fusion") == "raw_plus_dwt"
        ):
            return "raw_dwt_convnext2d_lite_mean"
    raise ValueError("run_config.json does not match either planned model arm")


def _ap(truth: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(truth.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    sorted_truth = truth[order]
    sorted_scores = scores[order]
    cumulative_true_positives = np.cumsum(sorted_truth)
    threshold_ends = np.r_[
        np.flatnonzero(np.diff(sorted_scores)),
        len(sorted_scores) - 1,
    ]
    true_positives_at_threshold = cumulative_true_positives[threshold_ends]
    precision_at_threshold = true_positives_at_threshold / (threshold_ends + 1)
    recall_increment = np.diff(
        np.r_[0, true_positives_at_threshold]
    ) / positives
    return float(np.sum(recall_increment * precision_at_threshold))


def calculate_run_metrics(
    rows: Sequence[dict[str, str]],
    target_codes: Sequence[str] = TARGET_CODES,
) -> dict[str, Any]:
    """Calculate pooled and fold metrics; undefined class-fold AP stays null."""

    if not rows:
        raise ValueError("OOF file contains no rows")
    required = {
        "sample_id",
        "weld_id",
        "image_group",
        "fold",
        "target_codes_json",
        *(f"prob_{code}" for code in target_codes),
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"OOF is missing columns: {', '.join(sorted(missing))}")
    sample_ids = [row["sample_id"] for row in rows]
    if any(not value for value in sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("OOF sample_id values must be non-empty and unique")

    truth_rows: list[list[int]] = []
    probabilities: list[list[float]] = []
    folds: list[int] = []
    image_groups: list[str] = []
    for row in rows:
        try:
            defects = json.loads(row["target_codes_json"])
            fold = int(row["fold"])
            scores = [float(row[f"prob_{code}"]) for code in target_codes]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid OOF row for sample {row.get('sample_id')!r}") from error
        if not isinstance(defects, list) or any(not isinstance(code, str) for code in defects):
            raise ValueError(f"invalid target_codes_json for sample {row['sample_id']!r}")
        if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
            raise ValueError(f"invalid probability for sample {row['sample_id']!r}")
        if not row["image_group"] or not row["weld_id"]:
            raise ValueError("OOF rows must have non-empty weld_id and image_group")
        truth_rows.append([int(code in defects) for code in target_codes])
        probabilities.append(scores)
        folds.append(fold)
        image_groups.append(row["image_group"])

    truth = np.asarray(truth_rows, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    fold_values = sorted(set(folds))
    if fold_values != list(range(5)):
        raise ValueError(f"expected image-group folds 0..4, found {fold_values}")
    group_folds: dict[str, set[int]] = {}
    for image_group, fold in zip(image_groups, folds):
        group_folds.setdefault(image_group, set()).add(fold)
    split_groups = sorted(group for group, assigned in group_folds.items() if len(assigned) != 1)
    if split_groups:
        raise ValueError(f"image groups cross folds: {split_groups}")

    pooled_per_code = {
        code: _ap(truth[:, index], scores[:, index])
        for index, code in enumerate(target_codes)
    }
    fold_reports: list[dict[str, Any]] = []
    fold_per_code: dict[str, list[float]] = {code: [] for code in target_codes}
    for fold in fold_values:
        selected = np.asarray(folds) == fold
        fold_truth = truth[selected]
        fold_scores = scores[selected]
        positive_counts = {
            code: int(fold_truth[:, index].sum())
            for index, code in enumerate(target_codes)
        }
        negative_counts = {
            code: int(fold_truth.shape[0] - positive_counts[code])
            for code in target_codes
        }
        per_code = {}
        defined = []
        for index, code in enumerate(target_codes):
            value = _ap(fold_truth[:, index], fold_scores[:, index])
            per_code[code] = value
            if value is not None:
                fold_per_code[code].append(value)
                defined.append(value)
        fold_reports.append(
            {
                "fold": fold,
                "sample_count": int(selected.sum()),
                "image_group_count": len(
                    {image_groups[position] for position, is_selected in enumerate(selected) if is_selected}
                ),
                "positive_counts": positive_counts,
                "negative_counts": negative_counts,
                "per_code_ap": per_code,
                "macro_ap": float(np.mean(defined)) if defined else None,
                "defined_code_count": len(defined),
            }
        )

    fold_macro_values = [
        report["macro_ap"] for report in fold_reports if report["macro_ap"] is not None
    ]
    defined_pooled = [value for value in pooled_per_code.values() if value is not None]
    fold_mean_per_code = {
        code: (float(np.mean(values)) if values else None)
        for code, values in fold_per_code.items()
    }
    return {
        "sample_count": len(rows),
        "image_group_count": len(set(image_groups)),
        "fold_count": len(fold_values),
        "positive_counts": {
            code: int(truth[:, index].sum())
            for index, code in enumerate(target_codes)
        },
        "negative_counts": {
            code: int(truth.shape[0] - truth[:, index].sum())
            for index, code in enumerate(target_codes)
        },
        "pooled_per_code_ap": pooled_per_code,
        "pooled_macro_ap": (
            float(np.mean(defined_pooled)) if defined_pooled else None
        ),
        "fold_mean_per_code_ap": fold_mean_per_code,
        "defined_fold_count_per_code": {
            code: len(values) for code, values in fold_per_code.items()
        },
        "fold_mean_macro_ap": (
            float(np.mean(fold_macro_values)) if fold_macro_values else None
        ),
        "folds": fold_reports,
    }


def _read_run(
    run_directory: Path, root: Path
) -> tuple[dict[str, Any], dict[str, Any], tuple[tuple[Any, ...], ...]]:
    validation = validate_run(
        run_directory,
        expected_weld_count=101,
        expected_fold_count=5,
        expected_fold_scheme="image_group",
    )
    if not validation["complete"]:
        raise ValueError(
            f"invalid run {run_directory}: {'; '.join(validation['errors'])}"
        )
    config = json.loads(
        (run_directory / "run_config.json").read_text(encoding="utf-8")
    )
    if config.get("target_codes") != list(TARGET_CODES):
        raise ValueError(f"{run_directory} has unexpected target_codes")
    if Path(str(config.get("release_directory", ""))).name != RELEASE_NAME:
        raise ValueError(
            f"{run_directory} does not use the required {RELEASE_NAME} release"
        )
    model = model_name_from_config(config)
    if config.get("fold_scheme") != "image_group":
        raise ValueError(f"{run_directory} is not image-group-disjoint")
    with (run_directory / "oof_predictions.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    metrics = calculate_run_metrics(rows)
    if metrics["image_group_count"] != IMAGE_GROUP_COUNT:
        raise ValueError(
            f"{run_directory} contains {metrics['image_group_count']} image groups; "
            f"expected {IMAGE_GROUP_COUNT}"
        )
    alignment = tuple(
        sorted(
            (
                row["sample_id"],
                row["weld_id"],
                row["image_group"],
                int(row["fold"]),
                tuple(sorted(json.loads(row["target_codes_json"]))),
            )
            for row in rows
        )
    )
    metrics.update(
        {
            "run": str(run_directory.relative_to(root)),
            "model": model,
            "seed": int(config["seed"]),
        }
    )
    return config, metrics, alignment


def _mean_sd(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    defined = [float(value) for value in values if value is not None]
    if not defined:
        return None, None
    return mean(defined), stdev(defined) if len(defined) > 1 else 0.0


def _seed_summary(
    runs: Sequence[dict[str, Any]], expected_seeds: Sequence[int]
) -> list[dict[str, Any]]:
    summary = []
    for model in MODEL_NAMES:
        selected = sorted(
            (run for run in runs if run["model"] == model),
            key=lambda run: run["seed"],
        )
        observed = [run["seed"] for run in selected]
        if observed != sorted(expected_seeds):
            raise ValueError(
                f"{model}: expected seeds {sorted(expected_seeds)}, found {observed}"
            )
        row: dict[str, Any] = {
            "model": model,
            "seed_count": len(selected),
            "seeds": ",".join(map(str, observed)),
        }
        for metric in METRIC_NAMES:
            metric_mean, metric_sd = _mean_sd([run[metric] for run in selected])
            row[f"{metric}_mean"] = metric_mean
            row[f"{metric}_sd"] = metric_sd
        summary.append(row)
    return summary


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            for column, value in tuple(flat.items()):
                if isinstance(value, (dict, list)):
                    flat[column] = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
            writer.writerow(flat)


def summarize(
    root: Path,
    *,
    expected_seeds: Sequence[int] = (7, 17, 27),
) -> dict[str, Any]:
    root = root.resolve()
    run_directories = sorted(
        path.parent for path in root.rglob("training_summary.json")
    )
    expected_run_count = len(expected_seeds) * len(MODEL_NAMES)
    if len(run_directories) != expected_run_count:
        raise ValueError(
            f"expected {expected_run_count} run directories, found {len(run_directories)}"
        )

    runs = []
    seen: set[tuple[str, int]] = set()
    releases: set[str] = set()
    reference_alignment = None
    for directory in run_directories:
        config, metrics, alignment = _read_run(directory, root)
        if reference_alignment is None:
            reference_alignment = alignment
        elif alignment != reference_alignment:
            raise ValueError(
                "runs do not share identical sample, label, image-group, and fold assignments"
            )
        key = (metrics["model"], metrics["seed"])
        if key in seen:
            raise ValueError(f"duplicate model/seed run: {key}")
        seen.add(key)
        releases.add(str(config.get("release_directory")))
        runs.append(metrics)
    expected_keys = {
        (model, seed) for model in MODEL_NAMES for seed in expected_seeds
    }
    if seen != expected_keys:
        raise ValueError(f"expected model/seed matrix {sorted(expected_keys)}, found {sorted(seen)}")
    if len(releases) != 1:
        raise ValueError(f"runs do not use one shared release: {sorted(releases)}")

    seed_summary = _seed_summary(runs, expected_seeds)
    payload = {
        "study": "internal image-group-held-out robustness comparison",
        "release_directory": next(iter(releases)),
        "fold_scheme": "image_group",
        "target_codes": list(TARGET_CODES),
        "models": list(MODEL_NAMES),
        "seeds": list(expected_seeds),
        "run_count": len(runs),
        "interpretation_limits": [
            "This is internal group-disjoint validation, not external validation on a new acquisition batch.",
            "Three seeds share the same image-group folds and are model-randomness repeats, not independent datasets.",
            "Pooled OOF AP combines scores from fold-specific models; read it alongside fold-mean AP.",
            "A class-fold with zero positives has undefined AP and is excluded from that class-fold mean, never filled with zero.",
            "This comparison uses force-signal inputs and does not establish causal effects of process settings.",
        ],
        "runs": sorted(runs, key=lambda row: (row["model"], row["seed"])),
        "seed_summary": seed_summary,
    }
    run_columns = (
        "model",
        "seed",
        "run",
        "sample_count",
        "image_group_count",
        "fold_count",
        "pooled_macro_ap",
        "fold_mean_macro_ap",
        "positive_counts",
        "negative_counts",
        "pooled_per_code_ap",
        "fold_mean_per_code_ap",
        "defined_fold_count_per_code",
        "folds",
    )
    _write_csv(root / "run_metrics.csv", payload["runs"], run_columns)
    _write_csv(
        root / "seed_summary.csv",
        seed_summary,
        (
            "model",
            "seed_count",
            "seeds",
            "pooled_macro_ap_mean",
            "pooled_macro_ap_sd",
            "fold_mean_macro_ap_mean",
            "fold_mean_macro_ap_sd",
        ),
    )
    (root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[7, 17, 27])
    args = parser.parse_args(argv)
    payload = summarize(args.root, expected_seeds=args.expected_seeds)
    print(
        f"runs={payload['run_count']} models={len(payload['models'])} "
        f"seeds={','.join(map(str, payload['seeds']))}"
    )
    for row in payload["seed_summary"]:
        print(
            f"{row['model']}: pooled_macro_ap="
            f"{row['pooled_macro_ap_mean']:.4f} +/- {row['pooled_macro_ap_sd']:.4f}; "
            f"fold_mean_macro_ap={row['fold_mean_macro_ap_mean']:.4f} +/- "
            f"{row['fold_mean_macro_ap_sd']:.4f}"
        )
    print(f"wrote {args.root / 'run_metrics.csv'}, seed_summary.csv, summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
