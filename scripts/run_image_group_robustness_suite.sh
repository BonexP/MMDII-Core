#!/usr/bin/env bash
set -Eeuo pipefail

# Compare two force-signal models with image-group-disjoint outer folds.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
SEEDS="${SEEDS:-7 17 27}"
FOLD_SCHEME="image_group"
TREE_CONFIG="$ROOT/configs/tree_interval_v0_3_3.toml"
DEEP_CONFIG="$ROOT/configs/time_frequency_v0_3_1_pure_deep.toml"

usage() {
  echo "Usage: bash scripts/run_image_group_robustness_suite.sh RELEASE_DIR [OUTPUT_DIR]"
}

check_dependencies() {
  "$PYTHON" -c 'import pywt, scipy, sklearn, torch' >/dev/null 2>&1 || {
    echo "Missing training dependencies in $PYTHON." >&2
    echo "Install them with: uv sync --extra train" >&2
    return 1
  }
}

validate_run() {
  local destination="$1" seed="$2" model="$3" allow_unmarked="${4:-false}"
  local validator_args=(
    --root "$destination"
    --expected-weld-count 101
    --expected-fold-count 5
    --expected-fold-scheme "$FOLD_SCHEME"
  )
  [[ "$allow_unmarked" == "true" ]] && validator_args+=(--allow-unmarked)
  "$PYTHON" scripts/validate_tracked_outputs.py "${validator_args[@]}"
  "$PYTHON" - "$destination/run_config.json" "$RELEASE_DIR" "$seed" "$model" \
  "$destination/oof_predictions.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

path, release, seed, model, oof_path = sys.argv[1:]
config = json.loads(Path(path).read_text(encoding="utf-8"))
expected_common = {
    "seed": int(seed),
    "fold_scheme": "image_group",
    "fold_count": 5,
    "release_directory": str(Path(release).resolve()),
    "target_codes": ["flash", "blur", "tunnel"],
}
for key, value in expected_common.items():
    if config.get(key) != value:
        raise SystemExit(
            f"run config mismatch for {key}: expected {value!r}, found {config.get(key)!r}"
        )

if model == "extra_trees_stats18":
    expected = {"mode": "random_forest", "aggregator": "mean"}
    for key, value in expected.items():
        if config.get(key) != value:
            raise SystemExit(
                f"run config mismatch for {key}: expected {value!r}, found {config.get(key)!r}"
            )
    tree = config.get("tree", {})
    expected_tree = {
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
    }
    for key, value in expected_tree.items():
        if tree.get(key) != value:
            raise SystemExit(
                f"run config mismatch for tree.{key}: "
                f"expected {value!r}, found {tree.get(key)!r}"
            )
    if tree.get("statistical_features", {}).get("feature_count") != 18:
        raise SystemExit("ExtraTrees stats18 arm must have exactly 18 features")
elif model == "raw_dwt_convnext2d_lite_mean":
    expected = {
        "mode": "window_mil",
        "aggregator": "mean",
        "epochs": 20,
        "batch_size": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "optimizer": "adamw",
        "early_stopping_patience": 0,
        "device": "auto",
        "pipeline_backend": "cuda",
        "target_fs": 5400.0,
        "window_seconds": 2.0,
        "stride_seconds": 1.0,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise SystemExit(
                f"run config mismatch for {key}: expected {value!r}, found {config.get(key)!r}"
            )
    representation = config.get("representation", {})
    expected_representation = {
        "name": "dwt_swt_db4",
        "encoder": "convnext2d_lite",
        "fusion": "raw_plus_dwt",
        "normalization": "per_channel_zscore",
        "dwt_wavelet": "db4",
        "dwt_level": 5,
    }
    for key, value in expected_representation.items():
        if representation.get(key) != value:
            raise SystemExit(
                f"run config mismatch for representation.{key}: "
                f"expected {value!r}, found {representation.get(key)!r}"
            )
    expected_model = {
        "hidden_channels": 32,
        "embedding_dim": 64,
        "kernel_size": 31,
        "block_count": 2,
        "dropout": 0.1,
    }
    for key, value in expected_model.items():
        if config.get("model", {}).get(key) != value:
            raise SystemExit(
                f"run config mismatch for model.{key}: "
                f"expected {value!r}, found {config.get('model', {}).get(key)!r}"
            )
    if config.get("augmentation", {}).get("enabled") is not False:
        raise SystemExit("unexpected augmentation setting")
else:
    raise SystemExit(f"unknown model arm: {model}")

with Path(oof_path).open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
if len(rows) != 101:
    raise SystemExit(f"expected 101 OOF rows, found {len(rows)}")
image_groups = {row.get("image_group", "") for row in rows}
if "" in image_groups or len(image_groups) != 24:
    raise SystemExit(f"expected 24 image groups in OOF, found {len(image_groups)}")
PY
}

run_one() {
  local seed="$1" model="$2"
  local name="seed-${seed}-${model}"
  local destination="$OUTPUT_ROOT/$name"
  printf '%s\n' "$name" >> "$CONFIG_MANIFEST"
  PLANNED=$((PLANNED + 1))

  if [[ -f "$destination/.complete" ]]; then
    if validate_run "$destination" "$seed" "$model" >/dev/null 2>&1; then
      echo "[$(date --iso-8601=seconds)] skip validated run: $name"
      return 0
    fi
    echo "[$(date --iso-8601=seconds)] remove stale completion marker: $name"
    rm -f "$destination/.complete"
  fi

  mkdir -p "$destination"
  echo "[$(date --iso-8601=seconds)] start experiment: $name"
  echo "  live: tail -f '$destination/train.log'"
  local args=()
  if [[ "$model" == "extra_trees_stats18" ]]; then
    args=(
      --config "$TREE_CONFIG"
      --mode random_forest
      --aggregator mean
      --tree-learner extra_trees
      --tree-bootstrap false
      --tree-feature-set stats18
    )
  else
    args=(
      --config "$DEEP_CONFIG"
      --mode window_mil
      --representation dwt_swt_db4
      --encoder convnext2d_lite
      --fusion raw_plus_dwt
      --aggregator mean
      --epochs 20
      --batch-size 4
      --learning-rate 0.001
      --weight-decay 0.0001
      --optimizer adamw
      --early-stopping-patience 0
      --device auto
      --pipeline-backend cuda
    )
  fi
  args+=(
    --release-dir "$RELEASE_DIR"
    --output-dir "$destination"
    --seed "$seed"
    --fold-scheme "$FOLD_SCHEME"
  )
  "$PYTHON" scripts/train_baseline.py "${args[@]}" 2>&1 | tee "$destination/train.log"
  validate_run "$destination" "$seed" "$model" true
  touch "$destination/.complete"
  echo "[$(date --iso-8601=seconds)] complete experiment: $name"
}

worker() {
  cd "$ROOT"
  check_dependencies
  mkdir -p "$OUTPUT_ROOT"
  CONFIG_MANIFEST="$OUTPUT_ROOT/configuration-manifest.txt"
  : > "$CONFIG_MANIFEST"
  PLANNED=0
  trap 'code=$?; printf "status=failed\nfinished_at=%s\nexit_code=%s\n" "$(date --iso-8601=seconds)" "$code" > "$OUTPUT_ROOT/status.txt"; exit "$code"' ERR

  cp "$TREE_CONFIG" "$OUTPUT_ROOT/tree-base-config.toml"
  cp "$DEEP_CONFIG" "$OUTPUT_ROOT/deep-base-config.toml"
  printf 'started_at=%s\ncommit=%s\nrelease=%s\nseeds=%s\nfold_scheme=%s\nmodels=extra_trees_stats18 raw_dwt_convnext2d_lite_mean\nruns_per_seed=2\nplanned_runs=6\n' \
    "$(date --iso-8601=seconds)" "$(git rev-parse HEAD)" "$RELEASE_DIR" "$SEEDS" "$FOLD_SCHEME" \
    > "$OUTPUT_ROOT/run-metadata.txt"

  read -r -a seed_array <<< "$SEEDS"
  [[ "${#seed_array[@]}" -gt 0 ]] || { echo "SEEDS must not be empty." >&2; return 2; }
  if [[ "$(printf '%s\n' "${seed_array[@]}" | sort -u | wc -l)" -ne "${#seed_array[@]}" ]]; then
    echo "SEEDS must not contain duplicates." >&2
    return 2
  fi
  for seed in "${seed_array[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; return 2; }
    run_one "$seed" extra_trees_stats18
    run_one "$seed" raw_dwt_convnext2d_lite_mean
  done

  "$PYTHON" scripts/validate_tracked_outputs.py \
    --root "$OUTPUT_ROOT" \
    --expected-run-count "$PLANNED" \
    --expected-configurations-per-seed 2 \
    --expected-weld-count 101 \
    --expected-fold-count 5 \
    --expected-fold-scheme "$FOLD_SCHEME" \
    --expected-seeds "${seed_array[@]}"
  "$PYTHON" scripts/summarize_image_group_robustness.py \
    --root "$OUTPUT_ROOT" \
    --expected-seeds "${seed_array[@]}"
  trap - ERR
  printf 'status=complete\nfinished_at=%s\nrun_count=%s\n' \
    "$(date --iso-8601=seconds)" "$PLANNED" > "$OUTPUT_ROOT/status.txt"
  echo "Completed image-group robustness suite: $PLANNED runs"
}

if [[ "${1:-}" == "--worker" ]]; then
  shift
  [[ $# -eq 2 ]] || { usage >&2; exit 2; }
  RELEASE_DIR="$1"
  OUTPUT_ROOT="$2"
  worker
  exit
fi

[[ $# -ge 1 && $# -le 2 ]] || { usage >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
[[ -d "$1" ]] || { echo "Release directory not found: $1" >&2; exit 2; }
[[ -f "$TREE_CONFIG" && -f "$DEEP_CONFIG" ]] || {
  echo "Required model config not found under $ROOT/configs." >&2
  exit 2
}
RELEASE_DIR="$(cd "$1" && pwd)"
[[ "$(basename "$RELEASE_DIR")" == "weld-independent-v0-2-1-r2" ]] || {
  echo "This study requires the weld-independent-v0-2-1-r2 release." >&2
  exit 2
}
OUTPUT_ROOT="${2:-$ROOT/outputs/image-group-robustness-v0-3-4-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nohup bash "$ROOT/scripts/run_image_group_robustness_suite.sh" --worker \
  "$RELEASE_DIR" "$OUTPUT_ROOT" \
  > "$OUTPUT_ROOT/suite.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$OUTPUT_ROOT/suite.pid"
echo "Started image-group robustness suite: $OUTPUT_ROOT"
