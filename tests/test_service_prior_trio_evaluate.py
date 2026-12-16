from copy import deepcopy
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scripts import service_prior_trio_evaluate as trio


def test_primary_success_requires_five_pairs_and_two_strictly_positive_means():
    base = {seed: (0.5, 0.5) for seed in trio.SEEDS}
    candidate = {seed: (np.nextafter(0.5, 1), 0.51) for seed in trio.SEEDS}
    result = trio.direction(candidate, base)
    assert result == {"dual_gain": True, "dual_votes": 5, "stable": True}
    assert trio.direction({**candidate, trio.SEEDS[0]: (0.5, 0.49)}, base)["dual_votes"] == 4
    assert trio.direction({seed: (0.51, 0.49) for seed in trio.SEEDS}, base)["dual_gain"] is False
    del candidate[trio.SEEDS[-1]]
    assert trio.direction(candidate, base)["dual_gain"] is None


def test_protection_inclusive_bounds_and_no_cross_path_vote_pooling():
    boundary = [Fraction(1, 500), Fraction(-1, 100), Fraction(-1, 100)]
    assert trio.protection_passes(boundary, 4) is True
    assert trio.protection_passes([Fraction(3, 1000), *boundary[1:]], 5) is False
    assert trio.protection_passes([boundary[0], Fraction(-11, 1000), boundary[2]], 5) is False
    assert trio.protection_passes(boundary, 3) is False
    assert trio.protection_passes([boundary[0], None, boundary[2]], 5) is None

    base = {seed: (0.5, 0.5) for seed in trio.SEEDS}
    for winning_seeds in (trio.SEEDS[:3], trio.SEEDS[2:]):
        trial = {seed: (0.6, 0.6) if seed in winning_seeds else (0.5, 0.5) for seed in base}
        assert not trio.protection_passes(boundary, trio.direction(trial, base)["dual_votes"])


def test_scopes_keep_unscored_and_single_class_rows_and_audit_ties():
    rows = pd.DataFrame(
        {
            "sample_id": list("abcde"),
            "case_id": ["normal", "normal", "fault", "fault", "fault"],
            "label": [0, 0, 1, 1, 1],
            "label_source": [trio.NORMAL_SOURCE] * 2 + ["controlled"] * 3,
            "scored": [True] * 4 + [False],
        }
    ).set_index("sample_id")
    scores = pd.DataFrame(
        {
            "sample_id": list("abcd"),
            "score": [1.0, 2.0, 2.0, 3.0],
            "value_loss": [0.0, 0.0, 0.0, 0.0],
            "availability_loss": [1.0, 2.0, 2.0, 3.0],
        }
    )
    report, scored = trio.score_scope(rows, scores, 2.0)
    assert report["pooled"]["auroc"] == 0.875
    assert report["pooled"]["ap"] == pytest.approx(5 / 6)
    assert report["pooled"]["tp"] == 1 and report["pooled"]["fp"] == 0
    assert report["per_case"]["fault"]["auroc"] is None
    assert scored.prediction.iloc[2] == 0 and pd.isna(scored.prediction.iloc[-1])
    trio.audit_scope(scored, report, 2.0)
    wrong = deepcopy(report)
    wrong["pooled"]["fp"] = 1
    with pytest.raises(ValueError, match="fp"):
        trio.audit_scope(scored, wrong, 2.0)
    with pytest.raises(ValueError, match="IDs"):
        trio.score_scope(rows, scores.iloc[[0, 1, 1, 3]], 2.0)


class SyntheticModel(nn.Module):
    def __init__(self, correction=False):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(()))
        self.correction = correction

    def forward(self, context, prior, *, correction_mode="full"):
        predicted = context[:, -1, :12] + self.offset
        if self.correction and correction_mode == "full":
            predicted = predicted + 1
        return predicted, prior

    def export_backbone(self):
        model = SyntheticModel()
        model.load_state_dict(self.state_dict())
        return model


def make_protocol():
    protect_a, protect_b = trio.PROTECTED_CASES
    entries = [
        ("fit", "Normal_fit"),
        ("calA", "Normal_cal"),
        ("calB", "Normal_cal"),
        ("normal", "Normal_test"),
        ("faultA", protect_a),
        ("faultB", protect_b),
        ("proxy", protect_a),
        ("missing", protect_a),
    ]
    identity = pd.DataFrame(entries, columns=["sample_id", "case_id"])
    identity["canonical_service_id"] = "test-service"
    identity["window_start_ms"] = np.arange(len(entries)) * 15_000
    ids = identity.sample_id.tolist()
    n = len(ids)
    prior = dict(
        schema_version="service-availability-v1",
        alpha=1.0,
        fit_ids=["fit"],
        counts={"test-service": [1, 0, 0, 0, 0, 0, 0, 0]},
    )
    inputs = dict(
        ids=ids,
        identity=identity,
        context=np.zeros((n, 4, 28), dtype=np.float32),
        values=np.tile(np.arange(n, dtype=np.float32)[:, None], (1, 12)),
        observed=np.ones((n, 12), dtype=bool),
        availability=np.zeros((n, 3), dtype=np.float32),
        prior_logits=np.full((n, 3), np.log(0.5), dtype=np.float32),
        history_ids={sid: [] for sid in ids},
        availability_prior=prior,
        feature_order=[f"f{idx}" for idx in range(12)],
    )

    def scope_rows(population):
        rows = identity.set_index("sample_id").loc[population, ["case_id"]].copy()
        rows["label"] = rows.index.isin(["faultA", "faultB", "missing"]).astype(int)
        rows["label_source"] = [
            trio.NORMAL_SOURCE if sid == "normal" else "controlled" for sid in population
        ]
        rows["scored"] = rows.index != "missing"
        return rows

    main = scope_rows(["faultA", "faultB", "missing", "normal"])
    local = scope_rows(["faultA", "missing", "proxy"])
    proto = dict(
        fit_ids_sha256=trio.content_hash({"ids": ["fit"]}),
        calibration_ids_sha256=trio.content_hash({"ids": ["calA", "calB"]}),
        feature_order=inputs["feature_order"],
        context_sha256=trio.content_hash(inputs["history_ids"]),
        case_splits={
            "Normal_fit": ["fit"],
            "Normal_cal": ["calibration"],
            "Normal_test": ["test"],
            protect_a: ["test"],
            protect_b: ["test"],
        },
    )
    for scope, rows in {"main": main, "local": local}.items():
        selected = sorted(rows.index[rows.scored])
        proto[scope] = dict(
            evaluation_version=trio.SCOPES[scope],
            eligible=len(rows),
            scored=len(selected),
            ids=selected,
            ids_sha256=trio.content_hash({"ids": selected}),
            unscored={"missing": ["unavailable"]},
        )
    proto = trio.bind_evaluation_protocol(proto, inputs, main, local, ["calA", "calB"])
    return inputs, proto


def test_temporal_scoring_passes_only_history_and_prior_and_sorts_ids():
    inputs, _ = make_protocol()
    model = SyntheticModel(correction=True)
    scores = trio.score_trio(model, inputs, ["calB", "calA"], correction_mode="full", batch_size=1)
    assert scores.sample_id.tolist() == ["calA", "calB"]
    assert scores.value_loss.tolist() == [0.0, 1.0]
    assert scores.availability_loss.tolist() == pytest.approx([np.log(1.5)] * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        trio.score_trio(model, inputs, ["calA", "calA"])


def test_protocol_rejects_version_case_and_prior_drift():
    inputs, protocol = make_protocol()
    trio._validate_inputs(inputs, protocol)
    swapped = {**protocol, "main": protocol["local"], "main_rows": protocol["local_rows"]}
    with pytest.raises(ValueError, match="Frozen main"):
        trio._validate_inputs(inputs, swapped)
    wrong_identity = {**inputs, "identity": inputs["identity"].iloc[::-1]}
    with pytest.raises(ValueError, match="Misaligned"):
        trio._validate_inputs(wrong_identity, protocol)
    wrong_prior = {**inputs, "prior_logits": np.zeros_like(inputs["prior_logits"])}
    with pytest.raises(ValueError, match="prior"):
        trio._validate_inputs(wrong_prior, protocol)


def test_replay_and_backbone_export_score_each_scope_separately(monkeypatch):
    inputs, protocol = make_protocol()
    identity, scopes = trio._validate_inputs(inputs, protocol)
    grouped = {
        "calibration": protocol["calibration_ids"],
        **{scope: sorted(rows.index[rows.scored]) for scope, rows in scopes.items()},
    }
    calls = []
    original = trio.score_trio

    def spy(model, inputs, ids, **kwargs):
        calls.append(
            (list(ids), kwargs["correction_mode"] if "correction_mode" in kwargs else None)
        )
        return original(model, inputs, ids, **kwargs)

    monkeypatch.setattr(trio, "score_trio", spy)
    model = SyntheticModel(correction=True)
    trio._score_path(
        model, inputs, grouped, identity, "off", trio.scoring_runtime(model), "L3-Off/7"
    )
    assert calls == [(ids, mode) for ids in grouped.values() for mode in ("off", "off", None)]

    wrong = SyntheticModel()
    wrong.offset.data.fill_(9)
    monkeypatch.setattr(model, "export_backbone", lambda: wrong)
    masked = {**inputs, "observed": np.zeros_like(inputs["observed"])}
    with pytest.raises(ValueError, match="Exported backbone mismatch"):
        trio._score_path(
            model, masked, grouped, identity, "off", trio.scoring_runtime(model), "L3-Off/7"
        )


def checkpoint(root, arm, seed, model, prior):
    root.mkdir(parents=True)
    # Match historical nested config and the new arms' explicit top-level arm.
    config = {"training": {"seed": seed}}
    if arm == "A-split":
        config["training"]["correction"] = {"arm": arm}
    elif arm != "A0":
        config["arm"] = arm
    path = root / "checkpoint.pt"
    torch.save(dict(config=config, model_state=model.state_dict(), availability_prior=prior), path)
    manifest = root / "manifest.json"
    trio._write_json(manifest, {"artifacts": {path.name: {"path": path.name, **trio._stamp(path)}}})
    return {
        "manifest": manifest,
        "manifest_sha256": trio.file_digest(manifest),
        "checkpoint_sha256": trio.file_digest(path),
    }


def test_checkpoint_manifest_rejects_swapped_weights_and_artifacts(tmp_path):
    inputs, _ = make_protocol()
    model = SyntheticModel()
    lock = checkpoint(tmp_path / "run", "A0", trio.SEEDS[0], model, inputs["availability_prior"])
    with pytest.raises(ValueError, match="arm/seed"):
        trio._read_checkpoint("L3", trio.SEEDS[0], lock, model, inputs["availability_prior"])
    with pytest.raises(ValueError, match="checkpoint prior"):
        trio._read_checkpoint("A0", trio.SEEDS[0], lock, model, {})
    model.offset.data.fill_(9)
    with pytest.raises(ValueError, match="weights differ"):
        trio._read_checkpoint("A0", trio.SEEDS[0], lock, model, inputs["availability_prior"])
    with (lock["manifest"].parent / "checkpoint.pt").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="Training artifact mismatch"):
        trio._read_checkpoint("A0", trio.SEEDS[0], lock, model, inputs["availability_prior"])


def test_full_synthetic_matrix_atomic_publish_and_independent_tamper_audit(tmp_path, monkeypatch):
    inputs, protocol = make_protocol()
    models, locks = {}, {}
    for arm in trio.ARMS:
        for seed in trio.SEEDS:
            key = (arm, seed)
            models[key] = SyntheticModel(correction=arm != "A0")
            locks[key] = checkpoint(
                tmp_path / "train" / arm / str(seed),
                arm,
                seed,
                models[key],
                inputs["availability_prior"],
            )

    def fast_scores(model, inputs, ids, *, correction_mode=None, _capture_predictions=False):
        frame = inputs["identity"].set_index("sample_id").loc[sorted(ids)].reset_index()
        value_loss = np.square(
            frame.window_start_ms.to_numpy() / 15_000 - (correction_mode == "full")
        )
        frame["value_loss"] = value_loss
        frame["availability_loss"] = 0.0
        frame["score"] = value_loss
        return frame

    monkeypatch.setattr(trio, "score_trio", fast_scores)
    output = tmp_path / "evaluation"
    missing = dict(models)
    missing.pop(next(iter(missing)))
    with pytest.raises(ValueError, match="70 locked"):
        trio.evaluate(missing, inputs, protocol, output, {"checkpoints": locks})
    assert not output.exists()
    audit = trio.evaluate(models, inputs, protocol, output, {"checkpoints": locks})
    assert (audit["calibrations"], audit["score_tables"]) == (135, 270)
    assert trio.audit_evaluation(output, expected_manifest_sha256=audit["manifest_sha256"]) == audit
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "Trainable params | Deployed params | Median (ms)" in report
    assert "L3-Full - LBP-Full" in report
    comparisons = trio._json(output / "comparisons.json")
    assert (
        sum("same_checkpoint_off_minus_full" in row["tags"] for row in comparisons.values()) == 13
    )
    assert sum("candidate_full_pair" in row["tags"] for row in comparisons.values()) == 3
    assert comparisons["L3-Full - L1-Full"]["main"]["pooled"]["dual_gain"] is False
    with pytest.raises(FileExistsError):
        trio.evaluate(models, inputs, protocol, output, {"checkpoints": locks})

    seed = str(trio.SEEDS[0])
    manifest_path = output / "manifest.json"
    output_manifest = trio._json(manifest_path)
    off_path = output / seed / "L3-Off" / "main.parquet"
    off = pd.read_parquet(off_path)
    full = pd.read_parquet(output / seed / "L3-Full" / "main.parquet")
    assert full.q99.iloc[0] != off.q99.iloc[0]
    off["q99"] = full.q99
    off.to_parquet(off_path, index=False)
    with pytest.raises(ValueError, match="checksum mismatch"):
        trio.audit_evaluation(output)
    output_manifest["artifacts"][f"{seed}/L3-Off/main.parquet"] = trio._stamp(off_path)
    trio._write_json(manifest_path, output_manifest)
    with pytest.raises(ValueError, match="path-specific q99"):
        trio.audit_evaluation(output)


def test_historical_anchor_requires_exact_q99_and_scope_scores(tmp_path):
    inputs, protocol = make_protocol()
    model = SyntheticModel()
    seed = trio.SEEDS[0]
    cal = trio.score_trio(model, inputs, protocol["calibration_ids"])
    q99 = trio.calibrate_q99(cal, set(protocol["calibration_ids"]))
    cal["q99"], cal["prediction"] = q99, cal.score.gt(q99).astype("int8")
    artifacts = {}
    for scope in ("calibration", "main", "local"):
        frame = (
            cal
            if scope == "calibration"
            else trio.score_scope(
                protocol[f"{scope}_rows"],
                trio.score_trio(model, inputs, protocol[scope]["ids"]),
                q99,
            )[1]
        )
        name = f"A0-{seed}-{scope}.parquet"
        path = tmp_path / name
        frame.to_parquet(path, index=False)
        artifacts[name] = {"path": name, **trio._stamp(path)}
        assert trio._check_historical((tmp_path, artifacts, None), "A0", seed, scope, frame)
        bad = frame.copy()
        bad.loc[bad.score.notna(), "q99" if scope == "calibration" else "score"] += 1.0
        with pytest.raises(ValueError, match="Historical anchor replay mismatch"):
            trio._check_historical((tmp_path, artifacts, None), "A0", seed, scope, bad)

    runtime = trio.scoring_runtime(model)
    manifest = tmp_path / "manifest.json"
    trio._write_json(
        manifest,
        dict(
            schema="service-prior-off-evaluation-v1",
            has_local=True,
            audit=dict(score_device=runtime["device"], score_dtype=runtime["dtype"]),
            artifacts=artifacts,
        ),
    )
    digest = trio.file_digest(manifest)
    metadata = {
        "historical_evaluation": str(tmp_path),
        "source": {"data": {"historical_evaluation_sha256": digest}},
    }
    assert trio._historical_binding(metadata, runtime)[2] == digest
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from the #53 lock"):
        trio._historical_binding(metadata, runtime)
