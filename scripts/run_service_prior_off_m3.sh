#!/usr/bin/env bash
set -Eeuo pipefail

EXPECTED_PREPARED_MANIFEST_SHA256="cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74"
EXPECTED_HEAD="bb810a53a2ed8fae482109939ebc5c5df24344a4"
PRIMARY_SEED=7
ALL_SEEDS=(7 13 23 37 73)
TRAINING_ARMS=(A0 A-split)

usage() {
    cat <<'EOF'
Usage:
  run_service_prior_off_m3.sh \
    --code CODE \
    --assets ASSETS \
    --run-id RUN_ID \
    --seed 7 \
    --conda-exe CONDA_EXE \
    [--expected-head GIT_HEAD] \
    [--output-root OUTPUT_ROOT]

CODE must contain scripts/service_prior_off.py and the prior_off configs.
ASSETS must contain the frozen prepared, evaluation, and resource-grid assets.
RUN_ID is created as a new sibling of CODE unless --output-root is supplied.
SEED is intentionally restricted to 7: M3 starts with the seed-7 pair.
EOF
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

require_file() {
    [[ -f "$1" ]] || die "missing file: $1"
}

require_dir() {
    [[ -d "$1" ]] || die "missing directory: $1"
}

sha256() {
    sha256sum "$1" | awk '{print $1}'
}

run_logged() {
    local stage="$1"
    shift
    local log="$STAGES_DIR/$stage.log"
    local exit_file="$STAGES_DIR/$stage.exit"
    local command_file="$STAGES_DIR/$stage.command"
    local rc=0

    printf '%q ' "$@" >"$command_file"
    printf '\n' >>"$command_file"
    {
        printf 'stage=%s\n' "$stage"
        printf 'started_utc=%s\n' "$(date -u +%FT%TZ)"
        printf 'code=%s\n' "$CODE"
        printf 'assets=%s\n' "$ASSETS"
        printf 'batch=%s\n' "$BATCH_DIR"
        printf 'command='; printf '%q ' "$@"; printf '\n\n'
    } >"$log"

    if "$@" >>"$log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    {
        printf '\nfinished_utc=%s\n' "$(date -u +%FT%TZ)"
        printf 'exit_code=%s\n' "$rc"
    } >>"$log"
    printf '%s\n' "$rc" >"$exit_file"
    return "$rc"
}

run_or_stop() {
    local stage="$1"
    shift
    if run_logged "$stage" "$@"; then
        return 0
    fi
    printf 'ERROR: stage failed: %s; see %s\n' "$stage" "$STAGES_DIR/$stage.log" >&2
    exit 1
}

write_matrix_plan() {
    {
        printf 'arm\tseed\tstatus\toutput\tmanifest_sha256\tcheckpoint_sha256\n'
        for seed in "${ALL_SEEDS[@]}"; do
            for arm in "${TRAINING_ARMS[@]}"; do
                printf '%s\t%s\tplanned\t%s\t\t\n' "$arm" "$seed" "$BATCH_DIR/train/${arm}-s${seed}"
            done
        done
    } >"$BATCH_DIR/matrix-plan.tsv"
}

lock_training_artifacts() {
    local artifact_file="$BATCH_DIR/artifact-sha256.txt"
    local files_file="$BATCH_DIR/artifact-files.txt"
    local checkpoint_file="$BATCH_DIR/checkpoint-sha256.tsv"
    local matrix_file="$BATCH_DIR/matrix.tsv"
    local arm seed output manifest checkpoint

    : >"$artifact_file"
    : >"$files_file"
    printf 'arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput\n' >"$checkpoint_file"
    printf 'arm\tseed\tstatus\toutput\tmanifest_sha256\tcheckpoint_sha256\n' >"$matrix_file"

    for seed in "${ALL_SEEDS[@]}"; do
        for arm in "${TRAINING_ARMS[@]}"; do
            output="$BATCH_DIR/train/${arm}-s${seed}"
            manifest="$output/manifest.json"
            checkpoint="$output/run/checkpoint.pt"
            require_dir "$output"
            require_file "$manifest"
            require_file "$checkpoint"
            require_file "$output/run/config.json"
            require_file "$output/run/provenance.json"

            manifest_sha=$(sha256 "$manifest")
            checkpoint_sha=$(sha256 "$checkpoint")
            printf '%s\t%s\t%s\t%s\t%s\n' \
                "$arm" "$seed" "$manifest_sha" "$checkpoint_sha" "$output" \
                >>"$checkpoint_file"
            printf '%s\t%s\tsuccess\t%s\t%s\t%s\n' \
                "$arm" "$seed" "$output" "$manifest_sha" "$checkpoint_sha" \
                >>"$matrix_file"

            while IFS= read -r -d '' file; do
                sha256sum "$file" >>"$artifact_file"
                printf '%s\n' "$file" >>"$files_file"
            done < <(find "$output" -type f -print0 | sort -z)
        done
    done

    sort -o "$files_file" "$files_file"
    sha256 "$artifact_file" >"$BATCH_DIR/artifact-sha256.sha256"
    sha256 "$checkpoint_file" >"$BATCH_DIR/checkpoint-sha256.sha256"
}

verify_locked_training_artifacts() {
    local current_files="$BATCH_DIR/artifact-files.current"
    : >"$current_files"
    find "$BATCH_DIR/train" -type f -print | sort >"$current_files"
    cmp -s "$BATCH_DIR/artifact-files.txt" "$current_files" \
        || die "training artifact inventory changed after lock"
    sha256sum -c "$BATCH_DIR/artifact-sha256.txt" >/dev/null \
        || die "training artifact hash changed after lock"
}

while (($# > 0)); do
    case "$1" in
        --code)
            [[ $# -ge 2 ]] || die "--code requires a value"
            CODE_INPUT="$2"
            shift 2
            ;;
        --assets)
            [[ $# -ge 2 ]] || die "--assets requires a value"
            ASSETS_INPUT="$2"
            shift 2
            ;;
        --run-id)
            [[ $# -ge 2 ]] || die "--run-id requires a value"
            RUN_ID="$2"
            shift 2
            ;;
        --seed)
            [[ $# -ge 2 ]] || die "--seed requires a value"
            SEED="$2"
            shift 2
            ;;
        --conda-exe)
            [[ $# -ge 2 ]] || die "--conda-exe requires a value"
            CONDA_INPUT="$2"
            shift 2
            ;;
        --expected-head)
            [[ $# -ge 2 ]] || die "--expected-head requires a value"
            EXPECTED_HEAD="$2"
            shift 2
            ;;
        --output-root)
            [[ $# -ge 2 ]] || die "--output-root requires a value"
            OUTPUT_ROOT_INPUT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

: "${CODE_INPUT:?missing --code}"
: "${ASSETS_INPUT:?missing --assets}"
: "${RUN_ID:?missing --run-id}"
: "${SEED:?missing --seed}"
: "${CONDA_INPUT:?missing --conda-exe}"

[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
    || die "RUN_ID must be a single safe path component"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "SEED must be an integer"
[[ "$SEED" -eq "$PRIMARY_SEED" ]] \
    || die "M3 requires --seed 7 for the first technical-acceptance pair"

CODE=$(realpath -e "$CODE_INPUT") || die "cannot resolve CODE: $CODE_INPUT"
ASSETS=$(realpath -e "$ASSETS_INPUT") || die "cannot resolve ASSETS: $ASSETS_INPUT"
CONDA_EXE=$(realpath -e "$CONDA_INPUT") || die "cannot resolve conda executable: $CONDA_INPUT"
[[ -x "$CONDA_EXE" ]] || die "conda executable is not executable: $CONDA_EXE"
require_dir "$CODE"
require_dir "$ASSETS"

if [[ -n "${OUTPUT_ROOT_INPUT:-}" ]]; then
    OUTPUT_ROOT=$(realpath -m "$OUTPUT_ROOT_INPUT")
else
    OUTPUT_ROOT=$(dirname "$CODE")
fi
[[ "$OUTPUT_ROOT" != "$ASSETS" && "$OUTPUT_ROOT" != "$ASSETS/"* \
    && "$OUTPUT_ROOT" != "$CODE" && "$OUTPUT_ROOT" != "$CODE/"* ]] \
    || die "output root must be outside the checkout and asset tree"
mkdir -p "$OUTPUT_ROOT"
BATCH_DIR="$OUTPUT_ROOT/$RUN_ID"
[[ ! -e "$BATCH_DIR" ]] || die "refusing to overwrite existing output: $BATCH_DIR"
[[ "$BATCH_DIR" != "$CODE" && "$BATCH_DIR" != "$ASSETS" ]] \
    || die "output directory must differ from CODE and ASSETS"
mkdir "$BATCH_DIR"
STAGES_DIR="$BATCH_DIR/stages"
mkdir "$STAGES_DIR" "$BATCH_DIR/train"

SCRIPT="$CODE/scripts/service_prior_off.py"
PREPARED="$ASSETS/outputs/service/model-task9-prepared-20261208-v3-refilter"
PREPARED_MANIFEST="$PREPARED/manifest.json"
BUNDLE="$ASSETS/outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-reviewed"
ACCEPTANCE="$ASSETS/outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-reviewed-acceptance.json"
PREPARED_LABEL_BUNDLE="$ASSETS/outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-worktree"
RESOURCE_GRID="$ASSETS/outputs/service/preparation-exploratory-20261020-task4/tt/resource_windows.parquet"
LOCAL_BUNDLE="$ASSETS/outputs/service/tt-labels-a-v5-per-case-expanded-normal-20261028-c"
LOCAL_ACCEPTANCE="$LOCAL_BUNDLE/tt-labels-a-v5-per-case-expanded-normal-20261028-c-acceptance.json"

require_file "$SCRIPT"
require_file "$CODE/configs/service/prior_off/matrix.json"
require_file "$CODE/configs/service/prior_off/A0.json"
require_file "$CODE/configs/service/prior_off/A-split.json"
require_file "$PREPARED_MANIFEST"
require_dir "$PREPARED"
require_dir "$BUNDLE"
require_file "$ACCEPTANCE"
require_dir "$PREPARED_LABEL_BUNDLE"
require_file "$RESOURCE_GRID"
require_dir "$LOCAL_BUNDLE"
require_file "$LOCAL_ACCEPTANCE"

PREPARED_MANIFEST_SHA256=$(sha256 "$PREPARED_MANIFEST")
[[ "$PREPARED_MANIFEST_SHA256" == "$EXPECTED_PREPARED_MANIFEST_SHA256" ]] \
    || die "prepared manifest SHA mismatch: got $PREPARED_MANIFEST_SHA256"

CODE_HEAD=$(git -C "$CODE" rev-parse HEAD 2>/dev/null) \
    || die "CODE is not a Git worktree: $CODE"
[[ -n "$EXPECTED_HEAD" && "$CODE_HEAD" == "$EXPECTED_HEAD" ]] \
    || die "CODE HEAD mismatch: got $CODE_HEAD, expected $EXPECTED_HEAD"

git -C "$CODE" status --porcelain >"$BATCH_DIR/code-dirty.txt"
printf '%s\n' "$CODE_HEAD" >"$BATCH_DIR/code-head.txt"
printf '%s\n' "$PREPARED_MANIFEST_SHA256" >"$BATCH_DIR/prepared-manifest.sha256"
printf '%s\n' "$CONDA_EXE" >"$BATCH_DIR/conda-exe.txt"
printf '%s\n' "$SEED" >"$BATCH_DIR/primary-seed.txt"
printf '%s\n' "$CODE" >"$BATCH_DIR/code-path.txt"
printf '%s\n' "$ASSETS" >"$BATCH_DIR/assets-path.txt"
printf '%s\n' "$RUN_ID" >"$BATCH_DIR/run-id.txt"
write_matrix_plan
cd "$CODE"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
sha256sum scripts/service_prior_off.py scripts/run_service_prior_off_m3.sh \
    src/service/modeling/temporal.py configs/service/prior_off/*.json > "$BATCH_DIR/code.sha256"

CLI=("$CONDA_EXE" run --no-capture-output -n interface python -u "$SCRIPT")
COMMON=(
    --prepared "$PREPARED"
    --bundle "$BUNDLE"
    --acceptance "$ACCEPTANCE"
    --local-bundle "$LOCAL_BUNDLE"
    --local-acceptance "$LOCAL_ACCEPTANCE"
    --prepared-label-bundle "$PREPARED_LABEL_BUNDLE"
    --resource-grid "$RESOURCE_GRID"
)

run_or_stop preflight \
    "${CLI[@]}" preflight "${COMMON[@]}" --output "$BATCH_DIR/preflight.json"

run_or_stop train-A0-s7 \
    "${CLI[@]}" train --prepared "$PREPARED" \
    --output "$BATCH_DIR/train/A0-s7" --arm A0 --seed 7 --device cuda
run_or_stop train-A-split-s7 \
    "${CLI[@]}" train --prepared "$PREPARED" \
    --output "$BATCH_DIR/train/A-split-s7" --arm A-split --seed 7 --device cuda

run_or_stop verify-pair-s7 \
    "${CLI[@]}" verify-pair --prepared "$PREPARED" \
    --a0 "$BATCH_DIR/train/A0-s7" \
    --split "$BATCH_DIR/train/A-split-s7" \
    --seed 7 --device cuda --output "$BATCH_DIR/verify-pair-s7.json"

for seed in 13 23 37 73; do
    for arm in "${TRAINING_ARMS[@]}"; do
        run_or_stop "train-${arm}-s${seed}" \
            "${CLI[@]}" train --prepared "$PREPARED" \
            --output "$BATCH_DIR/train/${arm}-s${seed}" \
            --arm "$arm" --seed "$seed" --device cuda
    done
done

lock_training_artifacts
run_or_stop lock-verification verify_locked_training_artifacts
"$CONDA_EXE" run --no-capture-output -n interface python - "$BATCH_DIR/runs.json" "${TRAINING_ARMS[@]}" <<'PYTHON'
import json
import sys
from pathlib import Path

with Path(sys.argv[1]).open("x", encoding="utf-8") as output:
    json.dump({arm: {str(seed): f"train/{arm}-s{seed}" for seed in (7, 13, 23, 37, 73)}
               for arm in sys.argv[2:]}, output, indent=2)
PYTHON
sha256sum "$BATCH_DIR/runs.json" > "$BATCH_DIR/runs.sha256"


sha256sum -c "$BATCH_DIR/code.sha256"
run_or_stop evaluate \
    "${CLI[@]}" evaluate "${COMMON[@]}" \
    --device cuda --runs "$BATCH_DIR/runs.json" --output "$BATCH_DIR/evaluation"

printf 'M3 orchestration completed: %s\n' "$BATCH_DIR"
