#!/usr/bin/env bash
set -euo pipefail

code=$(realpath "${1:?expected isolated evaluation code directory}")
base=$(realpath "${2:?expected frozen assets directory}")
batch=$(realpath "${3:?expected original batch directory}")
run_id=${4:?expected a new evaluation ID}
[[ "$run_id" =~ ^evaluated-v[0-9]+$ ]]
cd "$code"
export CUDA_VISIBLE_DEVICES=0

test ! -e "$batch/$run_id"
test "$(find "$batch" -maxdepth 1 -name '*-s*.exit' | wc -l)" -eq 27
for status in "$batch"/*-s*.exit; do
    test "$(cat "$status")" = 0
done
sha256sum -c "$batch/$run_id.code.sha256"

reviewed=tt-labels-a-v3-pool-dns-excluded-20261027-reviewed
local_profile=tt-labels-a-v5-per-case-expanded-normal-20261028-c
conda run --no-capture-output -n interface python -u scripts/service_prior_four.py evaluate \
    --prepared "$base/model-task9-prepared-20261208-v3-refilter" \
    --prepared-label-bundle "$base/tt-labels-a-v3-pool-dns-excluded-20261027-worktree" \
    --resource-grid "$base/preparation-exploratory-20261020-task4/tt/resource_windows.parquet" \
    --bundle "$base/$reviewed" --acceptance "$base/$reviewed-acceptance.json" \
    --local-bundle "$base/$local_profile" \
    --local-acceptance "$base/$local_profile/$local_profile-acceptance.json" \
    --runs "$batch/runs.json" --output "$batch/$run_id" --device cuda
