#!/usr/bin/env bash
# Launch the paired study on Linux. Read-only checks run in the foreground.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
usage() {
  echo "Usage: bash scripts/run_repeated_image_group_suite.sh RELEASE_DIR [OUTPUT_DIR] [--dry-run|--validate-only]"
}

mode=""
paths=()
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --dry-run|--validate-only)
      [[ -z "$mode" ]] || { usage >&2; exit 2; }
      mode="$arg" ;;
    -*) usage >&2; exit 2 ;;
    *) paths+=("$arg") ;;
  esac
done
[[ ${#paths[@]} -ge 1 && ${#paths[@]} -le 2 ]] || { usage >&2; exit 2; }
[[ -d "${paths[0]}" ]] || { echo "Release directory not found: ${paths[0]}" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Python executable not found: $PYTHON" >&2; exit 2; }
release="$(cd -- "${paths[0]}" && pwd -P)"
output="${paths[1]:-$ROOT/outputs/repeated-image-group-v0-3-5}"
runner=("$PYTHON" -u "$ROOT/scripts/repeated_image_group_suite.py" --release-dir "$release" --output-dir "$output")
if [[ -n "$mode" ]]; then
  exec "${runner[@]}" "$mode"
fi

# Lock before starting nohup. The worker and its active child inherit the lock,
# so a killed supervisor cannot leave a second trainer writing the same run.
command -v flock >/dev/null || { echo "Linux flock is required." >&2; exit 2; }
output="$(realpath -m -- "$output")"
[[ "$output/" != "$release/"* ]] || { echo "Keep outputs outside the release." >&2; exit 2; }
mkdir -p -- "$output"
exec 9>>"$output/.suite.lock"
flock -n 9 || { echo "Suite already running in $output" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nohup "${runner[@]}" --lock-fd 9 >>"$output/suite.log" 2>&1 </dev/null &
printf 'Started repeated image-group suite (PID %s) in %s\n' "$!" "$output"
printf 'Monitor: tail -f %q\n' "$output/suite.log"
