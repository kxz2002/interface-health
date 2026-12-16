import json
import sys
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def weighted(groups, value, weight):
    return sum(value(group) * weight(group) for group in groups) / sum(map(weight, groups))


def fit_numbers(root, arm, seed):
    path = root / "run" / f"{arm}-s{seed}" / "run"
    groups = load(path / "fit_diagnostics.json")["groups"]
    history = load(path / "training_history.json")
    rows = sum(group["rows"] for group in groups)
    assert rows == 10148 and len(history) == 50
    result = dict(
        final_loss=history[-1]["mean_loss"],
        mean_clip=mean(row["clip_rate"] for row in history),
        mean_head_norm=weighted(groups, lambda group: group["mean_base_head_norm"], lambda group: group["rows"]),
        mean_delta_norm=weighted(groups, lambda group: group["mean_correction_norm"], lambda group: group["rows"]),
    )
    valid = [group["family"] for group in groups if group["family"].get("history_rows")]
    if arm.startswith("L3") or arm == "L1":
        for level in range(len(valid[0]["nonzero_rate"])):
            for metric in ("nonzero_rate", "all_zero_rate"):
                result[f"{metric}_step_{level + 1}"] = weighted(
                    valid, lambda group: group[metric][level], lambda group: group["history_rows"]
                )
        for metric in ("dictionary_mean_abs_similarity", "dictionary_max_abs_similarity"):
            result[metric] = valid[0][metric]
    if arm.startswith("LBP"):
        families = [group["family"] for group in groups]
        result["coverage"] = sum(group["covered_rows"] for group in families) / rows
        for index, label in enumerate(("M-T", "M-L", "T-L")):
            for bin_index, size in enumerate(("0", "1", "2plus")):
                result[f"{label}_n_{size}"] = sum(
                    group["counts_0_1_2plus"][index][bin_index] for group in families
                )
            if arm.endswith("Shift"):
                result[f"{label}_shift_changed_fraction"] = sum(
                    group["shift_changed_rows"][index] for group in families
                ) / rows
    if arm.startswith("NODE"):
        for metric in ("effective_leaf_count", "leaf_output_dispersion"):
            result[metric + "_group_mean"] = weighted(
                valid, lambda group: mean(group[metric]), lambda group: group["history_rows"]
            )
        for metric in ("saturated_fraction", "right_probability_std"):
            result[metric] = weighted(
                valid,
                lambda group: mean(value for row in group[metric] for value in row),
                lambda group: group["history_rows"],
            )
    return result


def main():
    root = Path(sys.argv[1])
    matrix = load(root / "locked" / "matrix.json")
    results = {}
    for arm in matrix["arm_order"]:
        if arm in matrix["anchors"]:
            continue
        by_seed = [fit_numbers(root, arm, seed) for seed in matrix["seeds"]]
        results[arm] = {}
        for key in by_seed[0]:
            values = [record[key] for record in by_seed]
            results[arm][key] = dict(mean=mean(values), min=min(values), max=max(values))
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
