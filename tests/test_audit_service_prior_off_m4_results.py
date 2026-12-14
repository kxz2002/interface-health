import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_service_prior_off_m4_results import (
    LOCAL_CASES,
    PROTECTED_CASES,
    REQUIRED_PATHS,
    REQUIRED_SEEDS,
    AuditError,
    _audit_path_seed,
    _compare,
    _protection,
    audit_batch,
    render_markdown,
)
from scripts.service_prior_off_eval_audit import _rank_metrics


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _write_lock(path: Path, rows: list[tuple[str, Path]]) -> None:
    path.write_text("".join(f"{digest}  {target}\n" for digest, target in rows), encoding="utf-8")


def _threshold(frame: pd.DataFrame) -> dict:
    scored = frame.loc[frame.scored]

    def one(part: pd.DataFrame) -> dict:
        positive = part.label.eq(1)
        negative = part.label.eq(0)
        normal = part.label_source.eq("normal_run_reference")
        return {
            "q99_recall": (
                float(part.loc[positive, "prediction"].mean()) if positive.any() else None
            ),
            "q99_fpr": float(part.loc[negative, "prediction"].mean()) if negative.any() else None,
            "q99_normal_fpr": (
                float(part.loc[normal, "prediction"].mean()) if normal.any() else None
            ),
        }

    return {
        "pooled": one(scored),
        "per_case": {case: one(part) for case, part in scored.groupby("case_id", observed=True)},
    }


def _frames(candidate: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = [
        ("normal-0", "Normal", 0, "normal_run_reference"),
        ("normal-1", "Normal", 0, "normal_run_reference"),
        ("tx-pos", PROTECTED_CASES[0], 1, "controlled_positive"),
        ("tx-neg", PROTECTED_CASES[0], 0, "controlled_negative"),
        ("http-pos", PROTECTED_CASES[1], 1, "controlled_positive"),
        ("http-neg", PROTECTED_CASES[1], 0, "controlled_negative"),
        ("cpu-pos", LOCAL_CASES[0], 1, "controlled_positive"),
        ("cpu-neg", LOCAL_CASES[0], 0, "controlled_negative"),
        ("disk-pos", LOCAL_CASES[1], 1, "controlled_positive"),
        ("disk-neg", LOCAL_CASES[1], 0, "controlled_negative"),
    ]
    rows = []
    for sample_id, case_id, label, label_source in cases:
        score = (
            0.0
            if label_source == "normal_run_reference"
            else (0.9 if candidate and label else 0.4 if label else 0.8)
        )
        rows.append(
            {
                "sample_id": sample_id,
                "case_id": case_id,
                "label": label,
                "label_source": label_source,
                "scored": True,
                "score": score,
            }
        )
    main = pd.DataFrame(rows)
    local = main[main.case_id.isin(LOCAL_CASES)].reset_index(drop=True)
    return main, local


def _make_batch(tmp_path: Path) -> Path:
    batch = tmp_path / "m4-batch"
    evaluation = batch / "evaluation-r2"
    evaluation.mkdir(parents=True)

    m3 = batch / "m3-lock"
    m3_code = m3 / "code"
    m3_code.mkdir(parents=True)
    (m3_code / "source.py").write_text("m3", encoding="utf-8")
    (m3 / "code-path.txt").write_text(str(m3_code) + "\n", encoding="utf-8")
    _write_lock(m3 / "code.sha256", [(_digest(m3_code / "source.py"), m3_code / "source.py")])
    checkpoint_rows = []
    m3_runs = {"A0": {}, "A-split": {}}
    for arm in ("A0", "A-split"):
        for seed in REQUIRED_SEEDS:
            run = m3 / "train" / f"{arm}-s{seed}"
            (run / "run").mkdir(parents=True)
            manifest = run / "manifest.json"
            checkpoint = run / "run" / "checkpoint.pt"
            _write_json(manifest, {"status": "success", "run_id": run.name})
            checkpoint.write_bytes(f"{arm}-{seed}".encode())
            checkpoint_rows.append((arm, str(seed), _digest(manifest), _digest(checkpoint), run))
            m3_runs[arm][str(seed)] = str(run)
    checkpoint_tsv = m3 / "checkpoint-sha256.tsv"
    checkpoint_tsv.write_text(
        "arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput\n"
        + "\n".join("\t".join(map(str, row)) for row in checkpoint_rows)
        + "\n",
        encoding="utf-8",
    )
    checkpoint_sidecar = m3 / "checkpoint-sha256.sha256"
    checkpoint_sidecar.write_text(
        f"{_digest(checkpoint_tsv)}  {checkpoint_tsv}\n", encoding="utf-8"
    )
    m3_lock_hashes = {
        "checkpoint-sha256.sha256": _digest(checkpoint_sidecar),
        "checkpoint-sha256.tsv": _digest(checkpoint_tsv),
        "code-path.txt": _digest(m3 / "code-path.txt"),
        "code.sha256": _digest(m3 / "code.sha256"),
    }

    m4_code = batch / "code-m4"
    (m4_code / "scripts").mkdir(parents=True)
    (m4_code / "src/service/modeling").mkdir(parents=True)
    (m4_code / "configs/service/prior_off").mkdir(parents=True)
    code_files = {
        m4_code / "scripts/service_prior_off.py": "m4-script",
        m4_code / "src/service/modeling/temporal.py": "m4-temporal",
        m4_code / "configs/service/prior_off/A-Stop.json": "m4-stop-config",
    }
    for path, value in code_files.items():
        path.write_text(value, encoding="utf-8")
    (batch / "code-path.txt").write_text(str(m4_code) + "\n", encoding="utf-8")
    code_lock = batch / "code.sha256"
    _write_lock(code_lock, [(_digest(path), path) for path in code_files])
    stop_train = {}
    stop_hashes = {}
    for seed in REQUIRED_SEEDS:
        run = batch / "train" / f"A-Stop-s{seed}"
        (run / "run").mkdir(parents=True)
        manifest = run / "manifest.json"
        checkpoint = run / "run" / "checkpoint.pt"
        _write_json(manifest, {"status": "success", "run_id": run.name})
        _write_json(run / "status.json", {"status": "success"})
        checkpoint.write_bytes(f"A-Stop-{seed}".encode())
        stop_train[str(seed)] = str(Path("train") / f"A-Stop-s{seed}")
        stop_hashes[str(seed)] = hashlib.sha256(f"stop-config-{seed}".encode()).hexdigest()
    runs = {**m3_runs, "A-Stop": stop_train}
    (batch / "runs.json").write_text(json.dumps(runs, sort_keys=True), encoding="utf-8")
    (batch / "runs.sha256").write_text(
        f"{_digest(batch / 'runs.json')}  {batch / 'runs.json'}\n", encoding="utf-8"
    )
    (batch / "m3-lock-dir.txt").write_text(str(m3) + "\n", encoding="utf-8")

    reports = {path_name: {} for path_name in REQUIRED_PATHS}
    correction = {"A0": None, "A-Full": "full", "A-Off": "off", "A-Stop": "off"}
    checkpoint_by_arm_seed = {
        (arm, seed): checkpoint_hash
        for arm, seed, _manifest_hash, checkpoint_hash, _run in checkpoint_rows
    }
    for path_name in REQUIRED_PATHS:
        for seed in REQUIRED_SEEDS:
            cal = pd.DataFrame(
                {
                    "sample_id": ["cal-0", "cal-1", "cal-2"],
                    "score": [0.1, 0.2, 0.3 + 0.01 * REQUIRED_PATHS.index(path_name)],
                }
            )
            cal_path = evaluation / f"{path_name}-{seed}-calibration.parquet"
            cal.to_parquet(cal_path, index=False)
            main, local = _frames(path_name in {"A-Off", "A-Stop"})
            q99 = float(np.quantile(cal.score.to_numpy(float), 0.99, method="linear"))
            for frame, scope in ((main, "main"), (local, "local")):
                frame = frame.copy()
                frame["prediction"] = frame.loc[frame.scored, "score"].gt(q99).astype("int8")
                frame.to_parquet(evaluation / f"{path_name}-{seed}-{scope}.parquet", index=False)
            main = pd.read_parquet(evaluation / f"{path_name}-{seed}-main.parquet")
            local = pd.read_parquet(evaluation / f"{path_name}-{seed}-local.parquet")
            report = {}
            for frame, scope in ((main, "main"), (local, "local")):
                threshold = _threshold(frame)

                def metrics(part: pd.DataFrame, metric_scope: str) -> dict:
                    values = _rank_metrics(part.loc[part.scored], metric_scope)
                    values.update(
                        threshold["per_case"].get(metric_scope, {})
                        if metric_scope in threshold["per_case"]
                        else threshold["pooled"]
                    )
                    return values

                report[scope] = {
                    "pooled": metrics(frame, "pooled"),
                    "per_case": {
                        case: metrics(part, case)
                        for case, part in frame.loc[frame.scored].groupby("case_id", observed=True)
                    },
                }
            record = {
                "checkpoint_sha256": (
                    checkpoint_by_arm_seed[("A0", str(seed))]
                    if path_name == "A0"
                    else (
                        checkpoint_by_arm_seed[("A-split", str(seed))]
                        if path_name != "A-Stop"
                        else _digest(batch / "train" / f"A-Stop-s{seed}" / "run/checkpoint.pt")
                    )
                ),
                "correction_mode": correction[path_name],
                "q99": q99,
                "calibration_ids": cal.sample_id.tolist(),
                "normal_alarm_ids": [],
                "normal_population_count": 2,
                "missed_positive_ids": [],
                "pairing": {"device": "cpu", "dtype": "torch.float32"},
                "score_device": "cpu",
                "score_dtype": "torch.float32",
                **report,
                "score_artifacts": {},
            }
            for scope in ("calibration", "main", "local"):
                path = evaluation / f"{path_name}-{seed}-{scope}.parquet"
                record["score_artifacts"][scope] = {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "rows": len(pd.read_parquet(path)),
                    "sha256": _digest(path),
                }
            if path_name == "A0":
                run = Path(m3_runs["A0"][str(seed)])
                record["training_run"] = {
                    "path": str(run),
                    "manifest_sha256": _digest(run / "manifest.json"),
                }
            elif path_name in {"A-Full", "A-Off"}:
                run = Path(m3_runs["A-split"][str(seed)])
                record["training_run"] = {
                    "path": str(run),
                    "manifest_sha256": _digest(run / "manifest.json"),
                }
            else:
                run = batch / "train" / f"A-Stop-s{seed}"
                record["training_run"] = {
                    "path": str(run),
                    "manifest_sha256": _digest(run / "manifest.json"),
                }
            reports[path_name][str(seed)] = record
        _write_json(evaluation / f"{path_name}.json", reports[path_name])

    audited = {
        path_name: {seed: _audit_path_seed(evaluation, path_name, seed) for seed in REQUIRED_SEEDS}
        for path_name in REQUIRED_PATHS
    }
    comparisons = {
        "A-Full_vs_A0": _compare(audited, "A-Full", "A0"),
        "A-Off_vs_A0": _compare(audited, "A-Off", "A0"),
        "A-Off_vs_A-Full": _compare(audited, "A-Off", "A-Full"),
        "A-Stop_vs_A0": _compare(audited, "A-Stop", "A0"),
        "A-Stop_vs_A-Off": _compare(audited, "A-Stop", "A-Off"),
    }
    protection = {
        candidate: _protection(audited, candidate, comparisons[f"{candidate}_vs_A0"])
        for candidate in ("A-Off", "A-Stop")
    }
    _write_json(evaluation / "comparisons.json", comparisons)
    _write_json(evaluation / "protocol.json", {"main": "main", "local": "local"})
    _write_json(
        evaluation / "provenance.json",
        {
            "code_sha256": _digest(m4_code / "scripts/service_prior_off.py"),
            "m3_lock": {"path": str(m3), "lock_sha256": m3_lock_hashes},
            "m4": {
                "temporal_sha256": _digest(m4_code / "src/service/modeling/temporal.py"),
                "stop_config_hashes": stop_hashes,
            },
        },
    )
    _write_json(
        evaluation / "summary.json",
        {
            "status": "success",
            "replacement_protection": {
                candidate: {
                    "all_protection_passed": gate["all_protection_passed"],
                    "normal_alarm_delta_mean": gate["normal_alarm_delta_mean"],
                }
                for candidate, gate in protection.items()
            },
        },
    )
    expected_files = {path.name for path in evaluation.iterdir()}
    manifest = {
        "stage": "service_prior_off_evaluation",
        "run_id": evaluation.name,
        "status": "success",
        "schema": "service-prior-off-evaluation-v1",
        "seeds": list(REQUIRED_SEEDS),
        "inference_paths": list(REQUIRED_PATHS),
        "include_stop": True,
        "has_local": True,
        "audit": {
            "score_device": "cpu",
            "score_dtype": "torch.float32",
            "inference_passes_per_scope": 2,
            "score_comparison": "exact_by_sample_id",
            "metric_recomputation": "parquet_roc_curve_auc_pr_step_integral_pooled_and_per_case",
            "metric_absolute_tolerance": 1e-12,
        },
        "artifacts": {
            name: {
                "path": name,
                "bytes": (evaluation / name).stat().st_size,
                "sha256": _digest(evaluation / name),
            }
            for name in expected_files
        },
    }
    (evaluation / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_json(
        evaluation / "status.json",
        {
            "stage": "service_prior_off_evaluation",
            "run_id": evaluation.name,
            "status": "success",
            "manifest": {
                "path": "manifest.json",
                "bytes": (evaluation / "manifest.json").stat().st_size,
                "sha256": _digest(evaluation / "manifest.json"),
            },
        },
    )
    return batch


@pytest.fixture
def batch(tmp_path: Path) -> Path:
    return _make_batch(tmp_path)


def test_audits_m4_four_paths_and_five_seeds(batch: Path) -> None:
    result = audit_batch(batch)
    assert result["manifest"]["paths"] == REQUIRED_PATHS
    assert result["manifest"]["seeds"] == REQUIRED_SEEDS
    assert result["protection"]["A-Off"]["all_protection_passed"]
    assert result["protection"]["A-Stop"]["all_protection_passed"]
    assert "Four-path deltas" in render_markdown(result)


@pytest.mark.parametrize(
    "relative", ["evaluation-r2/A-Stop-73-main.parquet", "evaluation-r2/manifest.json", "runs.json"]
)
def test_refuses_tampered_m4_lock_or_artifact(batch: Path, relative: str) -> None:
    target = batch / relative
    target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises(
        (AuditError, ValueError), match="mismatch|changed|digest|inventory|invalid|artifact"
    ):
        audit_batch(batch)


def test_refuses_shared_calibration_artifact(batch: Path) -> None:
    report_path = batch / "evaluation-r2" / "A-Stop.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["7"]["score_artifacts"]["calibration"]["path"] = "A-Off-7-calibration.parquet"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises((AuditError, ValueError)):
        audit_batch(batch)


def test_refuses_status_manifest_path_mismatch(batch: Path) -> None:
    evaluation = batch / "evaluation-r2"
    status_path = evaluation / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["manifest"]["path"] = "wrong-manifest.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")

    with pytest.raises(AuditError, match="status manifest digest mismatch"):
        audit_batch(batch)


def test_refuses_manifest_artifact_path_mismatch(batch: Path) -> None:
    evaluation = batch / "evaluation-r2"
    manifest_path = evaluation / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["A-Stop-73-main.parquet"]["path"] = "wrong.parquet"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    status_path = evaluation / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["manifest"] = {
        "path": manifest_path.name,
        "bytes": manifest_path.stat().st_size,
        "sha256": _digest(manifest_path),
    }
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(AuditError, match="evaluation artifact hash mismatch"):
        audit_batch(batch)
