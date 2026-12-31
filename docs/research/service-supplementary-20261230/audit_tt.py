"""Recompute TT run metrics and compare sample memberships to the A0 archive."""

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.service_model import read_prepared
from scripts.service_revaluate_temporal import accepted_bundle, evaluate_source, rebind
from src.service.modeling.config import content_hash
from src.service.preparation import file_digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_ids(left, right):
    left, right = set(left), set(right)
    return {
        "run_rows": len(left),
        "reference_rows": len(right),
        "shared_rows": len(left & right),
        "run_only": sorted(left - right),
        "reference_only": sorted(right - left),
    }


def metrics(report):
    main = report["main"]
    return {"auroc": main["auroc"], "ap": main["ap"], **main["classification"]["0.99"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Original outputs/service directory")
    parser.add_argument("trio", type=Path, help="Original trio evaluation directory")
    parser.add_argument("--run", type=Path, action="append", help="Audit explicit runs instead")
    args = parser.parse_args()
    assets, trio = args.assets.resolve(), args.trio.resolve()
    prepared_path = assets / "model-task9-prepared-20261022-a"
    v3 = assets / "tt-labels-a-v3-pool-dns-excluded-20261027-reviewed"
    acceptance = v3.with_name(v3.name + "-acceptance.json")
    selected = assets.parents[1] / (
        "data/tt_service_20261017_004546/batch_control/final_acceptance/selected_cases.json"
    )
    cases = read(selected)["cases"]
    require(len(cases) == 17 and sum(not row["is_anomaly_case"] for row in cases) == 6,
            "Invalid selected17")
    tables, prepared, _ = read_prepared(prepared_path)
    bundle, bundle_manifest = accepted_bundle(v3, acceptance)
    tables, lists = rebind(tables, prepared, bundle)
    require(set(tables.labels.case_id) == {row["case_id"] for row in cases}, "Case set drift")
    a0_protocol = read(trio / "protocol.json")
    reference = pd.read_parquet(trio / "7/A0/main.parquet")
    keys = ["case_id", "canonical_service_id", "window_start_ms", "label", "label_source"]
    identity = tables.labels.set_index("sample_id")[keys]
    ref = reference.loc[reference.scored].set_index("sample_id")[keys]
    require(not identity.index.has_duplicates and not ref.index.has_duplicates, "Duplicate IDs")
    require(not identity.duplicated(keys[:3]).any(), "Duplicate service/window keys")
    pd.testing.assert_frame_equal(identity.loc[ref.index], ref, check_dtype=False)
    require(len(ref) == 3141 and ref.label.eq(1).sum() == 289, "A0 evaluation drift")
    baseline_dir = assets / "v3-revaluation-baselines-8413b1a"
    baseline_manifest = read(baseline_dir / "manifest.json")
    baseline_sources = {} if args.run else baseline_manifest["sources"]
    sources = args.run or [
        assets / f"neural-{mode}{model}-v3-seed{seed}-20261027-a"
        for mode in ("", "short-")
        for model in ("patchad", "kanad", "timesnet")
        for seed in (1, 2, 42)
    ]
    require(set(lists.main_test) == set(ref.index), "Candidate main membership differs from A0")
    records = []
    for path in sources:
        source = path.resolve()
        report, binding = evaluate_source(source, tables, prepared, lists, prepared_path)
        stored = read(source / "evaluation/report.json")
        require(metrics(report) == metrics(stored), f"Recomputed metrics differ: {source.name}")
        require(report["thresholds"] == stored["thresholds"], f"Threshold drift: {source.name}")
        config = read(source / "run/config.json")
        fit_ids = read(source / "run/fit_ids.json")
        excluded = read(source / "run/excluded_incomplete_fit_ids.json")
        require(len(fit_ids) == len(set(fit_ids)) and not set(fit_ids) & set(excluded)
                and set(fit_ids) | set(excluded) == set(lists.fit),
                f"Fit history gate mismatch: {source.name}")
        records.append({
            **binding,
            "run_id": source.name,
            "config": config,
            "checkpoint_sha256": file_digest(source / "run/model.pt"),
            "main": metrics(report),
            "q99": report["thresholds"]["thresholds"]["0.99"],
            "evaluation_alignment": compare_ids(report["main"]["sample_ids"], ref.index),
            "calibration_alignment": compare_ids(report["thresholds"]["sample_ids"],
                                                 a0_protocol["calibration_ids"]),
            "fit_vs_candidate_pool": compare_ids(fit_ids, lists.fit),
            "fit_ids_sha256": content_hash({"ids": sorted(fit_ids)}),
        })
    baselines = {}
    for name, binding in baseline_sources.items():
        source = Path(binding["source"])
        report_file = baseline_dir / f"{name}.json"
        require(file_digest(report_file) == binding["report_sha256"], f"Report drift: {name}")
        stored = read(report_file)
        report, computed = evaluate_source(source, tables, prepared, lists, prepared_path)
        require(computed["manifest_sha256"] == binding["manifest_sha256"],
                f"Source manifest drift: {name}")
        require(metrics(report) == metrics(stored), f"Recomputed baseline metrics differ: {name}")
        baselines[name] = {
            **binding,
            "main": metrics(report),
            "q99": report["thresholds"]["thresholds"]["0.99"],
            "evaluation_alignment": compare_ids(report["main"]["sample_ids"], ref.index),
            "calibration_alignment": compare_ids(report["thresholds"]["sample_ids"],
                                                 a0_protocol["calibration_ids"]),
        }
    print(json.dumps({
        "status": "passed",
        "selected_cases_sha256": file_digest(selected),
        "prepared_sha256": file_digest(prepared_path / "manifest.json"),
        "bundle_sha256": file_digest(bundle_manifest),
        "acceptance_sha256": file_digest(acceptance),
        "a0_protocol_sha256": file_digest(trio / "protocol.json"),
        "runs": records,
        "baselines": baselines,
    }, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
