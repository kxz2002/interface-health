#!/usr/bin/env bash
set -euo pipefail

code=$(realpath "${1:?expected isolated code directory}")
base=$(realpath "${2:?expected frozen assets directory}")
batch=$(realpath "${3:?expected preflight and A0 directory}")
cd "$code"
export CUDA_VISIBLE_DEVICES=0
python_cmd=(conda run --no-capture-output -n interface python -u)

prepared="$base/model-task9-prepared-20261208-v3-refilter"
reviewed=tt-labels-a-v3-pool-dns-excluded-20261027-reviewed
local_profile=tt-labels-a-v5-per-case-expanded-normal-20261028-c
inputs=(
    --prepared "$prepared"
    --prepared-label-bundle "$base/tt-labels-a-v3-pool-dns-excluded-20261027-worktree"
    --resource-grid "$base/preparation-exploratory-20261020-task4/tt/resource_windows.parquet"
    --bundle "$base/$reviewed"
    --acceptance "$base/$reviewed-acceptance.json"
    --local-bundle "$base/$local_profile"
    --local-acceptance "$base/$local_profile/$local_profile-acceptance.json"
)
arms=(A0 A-CS A-split B-RKF B-KF C-CA C-all D-DLN D-free)
seeds=(1 2 42)
test "$(cat "$batch/A0-s1.exit")" = 0
sha256sum -c "$batch/code.sha256"
python - "$batch" "${arms[@]}" <<'PY'
import json
import sys
from pathlib import Path

batch = Path(sys.argv[1])
preflight = json.loads((batch / "preflight-v1.json").read_text())
assert preflight["protocol"]["main"]["observed_counts"] == dict(scored=3141, positive=289, negative=2852)
assert preflight["protocol"]["local"]["status"] == "ready"
with (batch / "runs.json").open("x") as output:
    json.dump({arm: {str(seed): f"{arm}-s{seed}" for seed in (1, 2, 42)}
               for arm in sys.argv[2:]}, output, indent=2)
PY

for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        run="$batch/$arm-s$seed"
        if [[ "$arm/$seed" == A0/1 ]]; then
            continue
        fi
        test ! -e "$run" && test ! -e "$run.log" || exit 1
        printf '%s starting %s/%s\n' "$(date -u +%FT%TZ)" "$arm" "$seed"
        result=0
        "${python_cmd[@]}" scripts/service_temporal_model.py \
            --config "configs/service/prior_four/$arm.json" --method gru --seed "$seed" \
            --prepared "$prepared" --output "$run" \
            --tracking-uri "sqlite:///$batch/mlflow.db" > "$run.log" 2>&1 || result=$?
        printf '%s\n' "$result" > "$run.exit"
        if [[ "$result" != 0 ]]; then
            printf '%s failed %s/%s (exit %s)\n' "$(date -u +%FT%TZ)" "$arm" "$seed" "$result" >&2
            exit "$result"
        fi
        printf '%s completed %s/%s\n' "$(date -u +%FT%TZ)" "$arm" "$seed"
    done
done

"${python_cmd[@]}" scripts/service_prior_four.py evaluate "${inputs[@]}" \
    --runs "$batch/runs.json" --output "$batch/evaluated-v1" --device cuda
