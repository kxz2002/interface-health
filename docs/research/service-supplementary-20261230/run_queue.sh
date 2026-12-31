#!/usr/bin/env bash
set -u -o pipefail

queue=${1:?Pass the pre-registered queue directory}
outputs=outputs/service
scripts=docs/research/service-supplementary-20261230
original=../../interface-health
trio=../prior-trio-20261215.8IkFfd/evaluation
tt_smoke=$outputs/ch03-tt-smoke-r02
sn_smoke=$outputs/ch03-sn-smoke-r01
tt=$outputs/ch03-tt-formal-r01
sn=$outputs/ch03-sn-formal-r01
cases=$outputs/ch03-tt-case-replay-r01
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1

run_stage() {
    local directory=$1 code
    shift
    mkdir "$directory" || return 73
    printf '%s\n' "$*" > "$directory/command.txt"
    date -u +%FT%TZ > "$directory/start-utc"
    conda run --no-capture-output -n interface python -B "$@" > "$directory/batch.log" 2>&1
    code=$?
    printf '%s\n' "$code" > "$directory/exit-code"
    date -u +%FT%TZ > "$directory/end-utc"
    printf '%s %s exit=%s\n' "$(date -u +%FT%TZ)" "$directory" "$code"
    return "$code"
}

wait_for_exit() {
    local directory=$1 deadline=$((SECONDS + 1800))
    while [[ ! -s "$directory/exit-code" ]]; do
        if (( SECONDS >= deadline )); then
            printf '%s no exit receipt at %s\n' "$(date -u +%FT%TZ)" "$directory" >&2
            return 124
        fi
        sleep 5
    done
}

main() {
    wait_for_exit "$tt_smoke" && wait_for_exit "$sn_smoke" || return 124
    if [[ $(<"$tt_smoke/exit-code") != 0 || ! -s "$tt_smoke/receipt.json" ]]; then
        printf '%s\n' 'TT smoke gate failed; no formal batch started.'
        return 65
    fi
    run_stage "$cases" "$scripts/score_cases.py" \
        "$original/outputs/service/model-task9-prepared-20261208-v3-refilter" \
        "$trio" "$original/data/tt_service_20261017_004546" "$cases/result.json"
    local case_code=$?
    run_stage "$tt" "$scripts/run_tt.py" "$original/outputs/service" "$trio" \
        "$outputs/ch03-tt-audit-r01/result.json" "$tt" --smoke-receipt "$tt_smoke/receipt.json" || return 66
    if [[ $(<"$sn_smoke/exit-code") != 0 || ! -s "$sn_smoke/receipt.json" ]]; then
        printf '%s\n' 'SN smoke gate failed; no SN formal batch started.'
        return 67
    fi
    run_stage "$sn" "$scripts/run_sn.py" "$outputs/ch03-sn-input-r02" "$sn" \
        --smoke-receipt "$sn_smoke/receipt.json" || return 68
    if (( case_code != 0 )); then
        return 69
    fi
}

main
code=$?
printf '%s\n' "$code" > "$queue/exit-code"
exit "$code"
