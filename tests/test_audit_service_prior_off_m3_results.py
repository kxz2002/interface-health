import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_service_prior_off_m3_results import AuditError, audit_batch, render_markdown
from scripts.service_prior_off_eval_audit import (
    _rank_metrics,
    audit_auc_ap,
    write_evaluation_manifest,
)

SEEDS = (7, 13, 23, 37, 73)

PATHS = ("A0", "A-Full", "A-Off")
LOCAL_CASES = (
    "Lv_P_CPU_preserve_20261017T154808Z_021eaa51bbcb4b60_em",
    "Lv_P_DISKIO_preserve_20261018T013644Z_707c577ddacf4703_em",
)
PROTECTED = (
    "Lv_D_TRANSACTION_timeout_20261017T042021Z_3fe5039544954db2_em",
    "Lv_S_HTTPABORT_preserve_20261017T072058Z_daa34643ee434ee4_em",
)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metric_report(frame):
    def metrics(part, scope):
        cell = _rank_metrics(part, scope)
        positives = part.loc[part.label.eq(1), "prediction"]
        negatives = part.loc[part.label.eq(0), "prediction"]
        normal = part.loc[part.label_source.eq("normal_run_reference"), "prediction"]
        return dict(
            cell,
            reason=None,
            eligible=cell["scored"],
            coverage=1.0,
            q99_recall=float(positives.mean()) if len(positives) else None,
            q99_fpr=float(negatives.mean()) if len(negatives) else None,
            q99_normal_fpr=float(normal.mean()) if len(normal) else None,
        )

    return {
        "pooled": metrics(frame, "pooled"),
        "per_case": {
            case: metrics(part, case) for case, part in frame.groupby("case_id", observed=True)
        },
    }


def _table(path, seed, scope, off):
    if scope == "local":
        cases = LOCAL_CASES
        rows = []
        for index, case in enumerate(cases):
            rows.extend(
                [
                    (f"l{index}n", case, 0, "proxy", 0.10),
                    (f"l{index}p", case, 1, "injection_association", 0.85 + off),
                ]
            )
    else:
        rows = [
            ("n0", "normal", 0, "normal_run_reference", 0.10),
            ("n1", "normal", 0, "normal_run_reference", 0.20),
        ]
        for index, case in enumerate((*PROTECTED, *LOCAL_CASES)):
            positive_score = 0.05 if off == 0.0 and index == 0 else 0.60 + off
            rows.extend(
                [
                    (f"m{index}n", case, 0, "proxy", 0.12),
                    (f"m{index}p", case, 1, "injection_association", positive_score),
                ]
            )
    frame = pd.DataFrame(rows, columns=["sample_id", "case_id", "label", "label_source", "score"])
    frame["score"] += seed / 10000
    frame["scored"] = True
    frame["value_loss"] = frame["score"] / 2
    frame["availability_loss"] = frame["score"] / 2
    return frame


def _write_batch(tmp_path):
    batch = tmp_path / "m3-batch"
    evaluation = batch / "evaluation"
    evaluation.mkdir(parents=True)
    code = tmp_path / "locked-code"
    code.mkdir()
    locked_source = code / "source.py"
    locked_source.write_text("synthetic lock\n", encoding="utf-8")
    (batch / "code-path.txt").write_text(str(code) + "\n", encoding="utf-8")
    (batch / "code-head.txt").write_text("synthetic-head\n", encoding="utf-8")
    (batch / "code.sha256").write_text(f"{_digest(locked_source)}  source.py\n", encoding="utf-8")

    records = {path: {} for path in PATHS}
    for path in PATHS:
        off = 0.0 if path != "A-Off" else 0.20
        for seed in SEEDS:
            calibration = pd.DataFrame(
                {
                    "sample_id": [f"cal-{i}" for i in range(5)],
                    "score": [0.30, 0.35, 0.40, 0.45, 0.50 + seed / 100000],
                }
            )
            calibration_path = evaluation / f"{path}-{seed}-calibration.parquet"
            calibration.to_parquet(calibration_path, index=False)
            q99 = float(np.quantile(calibration.score, 0.99, method="linear"))
            reports = {}
            for scope in ("main", "local"):
                frame = _table(path, seed, scope, off)
                frame["prediction"] = frame.score.gt(q99).astype("int8")
                frame_path = evaluation / f"{path}-{seed}-{scope}.parquet"
                frame.to_parquet(frame_path, index=False)
                reports[scope] = _metric_report(frame)
            checkpoint = "a0" if path == "A0" else "split"
            main_frame = pd.read_parquet(evaluation / f"{path}-{seed}-main.parquet")
            records[path][str(seed)] = {
                "q99": q99,
                "main": reports["main"],
                "local": reports["local"],
                "calibration_ids": calibration.sample_id.tolist(),
                "checkpoint_sha256": checkpoint,
                "training_run": {"path": f"train/{checkpoint}-{seed}"},
                "correction_mode": (
                    None if path == "A0" else ("full" if path == "A-Full" else "off")
                ),
                "missed_positive_ids": sorted(
                    main_frame.loc[
                        main_frame.label.eq(1) & main_frame.prediction.eq(0), "sample_id"
                    ].tolist()
                ),
                "pairing": {"device": "cpu", "dtype": "torch.float32"},
                "normal_alarm_ids": [],
                "normal_population_count": 2,
                "score_device": "cpu",
                "score_dtype": "torch.float32",
                "score_artifacts": {"calibration": {"path": f"{path}-{seed}-calibration.parquet"}},
            }
        (evaluation / f"{path}.json").write_text(
            json.dumps(records[path], allow_nan=False), encoding="utf-8"
        )

    (evaluation / "comparisons.json").write_text("{}", encoding="utf-8")
    (evaluation / "protocol.json").write_text(
        json.dumps({"main": "main", "local": "local"}), encoding="utf-8"
    )
    (evaluation / "provenance.json").write_text("{}", encoding="utf-8")
    (evaluation / "summary.json").write_text(json.dumps({"status": "success"}), encoding="utf-8")

    train_files = []
    checkpoint_rows = []
    matrix_rows = []
    for arm, marker in (("A0", "a0"), ("A-split", "split")):
        for seed in SEEDS:
            run = batch / "train" / f"{arm}-{seed}"
            (run / "run").mkdir(parents=True)
            manifest = run / "manifest.json"
            checkpoint = run / "run" / "checkpoint.pt"
            manifest.write_text("{}", encoding="utf-8")
            checkpoint.write_bytes(marker.encode())
            train_files.extend([manifest, checkpoint])
            checkpoint_rows.append(
                f"{arm}\t{seed}\t{_digest(manifest)}\t{_digest(checkpoint)}\t{run}"
            )
            matrix_rows.append(
                f"{arm}\t{seed}\tsuccess\t{run}\t{_digest(manifest)}\t{_digest(checkpoint)}"
            )
            path_name = "A0" if arm == "A0" else "A-Full"
            for inference_path in ("A0",) if arm == "A0" else ("A-Full", "A-Off"):
                report_path = evaluation / f"{inference_path}.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report[str(seed)]["checkpoint_sha256"] = _digest(checkpoint)
                report_path.write_text(json.dumps(report), encoding="utf-8")
    artifact_lines = [f"{_digest(path)}  {path}" for path in train_files]
    (batch / "artifact-files.txt").write_text(
        "\n".join(str(path) for path in train_files) + "\n", encoding="utf-8"
    )
    (batch / "artifact-sha256.txt").write_text("\n".join(artifact_lines) + "\n", encoding="utf-8")
    (batch / "artifact-sha256.sha256").write_text(
        f"{_digest(batch / 'artifact-sha256.txt')}  {batch / 'artifact-sha256.txt'}\n",
        encoding="utf-8",
    )
    (batch / "checkpoint-sha256.tsv").write_text(
        "arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput\n"
        + "\n".join(checkpoint_rows)
        + "\n",
        encoding="utf-8",
    )
    (batch / "checkpoint-sha256.sha256").write_text(
        f"{_digest(batch / 'checkpoint-sha256.tsv')}  {batch / 'checkpoint-sha256.tsv'}\n",
        encoding="utf-8",
    )
    (batch / "matrix.tsv").write_text(
        "arm\tseed\tstatus\toutput\tmanifest_sha256\tcheckpoint_sha256\n"
        + "\n".join(matrix_rows)
        + "\n",
        encoding="utf-8",
    )
    write_evaluation_manifest(
        evaluation, "evaluation", True, ("cpu", "torch.float32"), seeds=SEEDS, inference_paths=PATHS
    )
    return batch


@pytest.fixture
def batch(tmp_path):
    return _write_batch(tmp_path)


def test_audits_five_seed_parquet_reports_and_renders(batch):
    result = audit_batch(batch)
    assert result["manifest"]["seeds"] == SEEDS
    assert result["comparisons"]["A-Off_vs_A0"]["main"]["auroc"]["mean"] > 0
    assert result["protection"]["A-Off"]["all_protection_passed"]
    assert result["necessity"]["supported"] is True
    assert "M4 A-Stop" in render_markdown(result)


@pytest.mark.parametrize(
    "relative", ["evaluation/status.json", "evaluation/A-Off-73-main.parquet", "matrix.tsv"]
)
def test_refuses_incomplete_or_tampered_frozen_batch(batch, relative):
    target = batch / relative
    if target.name == "status.json":
        target.write_text(json.dumps({"status": "running"}), encoding="utf-8")
    else:
        target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises(
        (AuditError, ValueError),
        match="|".join(["success", "mismatch", "changed", "hash", "report", "invalid"]),
    ):
        audit_batch(batch)


def test_refuses_full_off_checkpoint_mismatch(batch):
    report = json.loads((batch / "evaluation" / "A-Off.json").read_text(encoding="utf-8"))
    report["7"]["checkpoint_sha256"] = "different"
    (batch / "evaluation" / "A-Off.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises((AuditError, ValueError), match="mismatch|hash"):
        audit_batch(batch)
