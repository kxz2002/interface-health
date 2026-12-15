"""Compare exploratory paths against the immutable five-seed M3 evaluation."""

import statistics
from pathlib import Path

from scripts.service_prior_off import (
    METRICS,
    PROTECTED_CASES,
    SEEDS,
    _compare,
    _direction_votes,
    _json,
    _metric_values,
    _normal_alarm_ids,
    _verify_evaluation_output,
    replacement_protection,
)


def score_record(main, local, main_scored, **metadata):
    alarms, count = _normal_alarm_ids(main_scored)
    return {
        **metadata,
        "main": main,
        "local": local,
        "normal_alarm_ids": sorted(alarms),
        "normal_population_count": count,
        "missed_positive_ids": sorted(
            main_scored.loc[
                main_scored.scored & main_scored.label.eq(1) & main_scored.prediction.eq(0),
                "sample_id",
            ]
        ),
    }


def summarize_against_locked(records, frozen_evaluation_dir: Path, contrasts=()):
    frozen = Path(frozen_evaluation_dir)
    _verify_evaluation_output(frozen, include_stop=False)
    baselines = ("A0", "A-Off")
    if not records or set(records) & set(baselines):
        raise ValueError("Expected non-baseline exploratory records")
    all_records = {**records, **{path: _json(frozen / f"{path}.json") for path in baselines}}
    seeds = list(map(str, SEEDS))
    if any(set(runs) != set(seeds) for runs in all_records.values()):
        raise ValueError("Expected all five paired seeds for each path")
    pairs = [(arm, baseline) for arm in records for baseline in baselines]
    pairs.extend(contrasts)
    comparisons = {
        f"{candidate}_vs_{reference}": _compare(all_records, candidate, reference)
        for candidate, reference in pairs
    }
    protection = {}
    for path in records:
        paired = [(all_records["A0"][seed], records[path][seed]) for seed in seeds]
        denominators = {item["normal_population_count"] for pair in paired for item in pair}
        if len(denominators) != 1:
            raise ValueError("Normal evaluation denominator differs from frozen A0")
        alarms = [tuple(set(item["normal_alarm_ids"]) for item in pair) for pair in paired]
        recalls = {}
        for case in PROTECTED_CASES:
            candidate, reference = (
                _metric_values(all_records, arm, "main", "q99_recall", case) for arm in (path, "A0")
            )
            recalls[case] = [
                None if left is None or right is None else left - right
                for left, right in zip(candidate, reference)
            ]
        votes = _direction_votes(comparisons[f"{path}_vs_A0"])
        gate = replacement_protection(
            alarms, denominators.pop(), recalls, max(votes.values(), key=sum, default=[False] * 5)
        )
        gate["same_direction_by_path"] = {
            name: dict(zip(seeds, flags)) for name, flags in votes.items()
        }
        for seed, (baseline, candidate) in zip(seeds, paired):
            old_misses = set(baseline["missed_positive_ids"])
            new_misses = set(candidate["missed_positive_ids"])
            gate["transitions"][seed].update(
                recovered=sorted(old_misses - new_misses),
                newly_missed=sorted(new_misses - old_misses),
            )
        protection[path] = gate

    pooled = {}
    for path in all_records:
        pooled[path] = {}
        for metric in METRICS:
            values = _metric_values(all_records, path, "main", metric)
            pooled[path][metric] = {
                "mean": None if None in values else statistics.mean(values),
                "std": None if None in values else statistics.stdev(values),
                "by_seed": dict(zip(seeds, values)),
            }
    return {
        "status": "exploratory_only_m1_not_passed",
        "seeds": list(SEEDS),
        "pooled": pooled,
        "comparisons": comparisons,
        "replacement_protection_diagnostic_only": protection,
    }
