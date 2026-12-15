"""Run the frozen A-Temporal downstream matrix as an M1-failed exploration."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import service_prior_off as prior_off
from scripts.service_a_temporal import CONFIG_DIR
from scripts.service_model import check_run, read_prepared
from src.service.modeling.a_temporal import ATemporalPredictor
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.temporal import (
    TemporalPredictor,
    _fit_indices,
    paired_order_generator,
    prior_four_initial_sha256,
    temporal_inputs,
    temporal_loss,
)
from src.service.preparation import file_digest
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
ARMS = {
    "A-Temporal": "temporal",
    "A-Temporal-Unordered": "unordered",
    "A-Temporal-NoDelta": "no_delta",
}
SEEDS = prior_off.SEEDS
EXPLORATION = {
    "protocol": "service-a-temporal-downstream-exploratory-v1",
    "m1": "failed_short_term_signal_gate",
    "confirmatory": False,
    "can_replace_a0": False,
}
TRAIN_STAGE = "service_a_temporal_exploratory_train"


def frozen_config(arm: str, seed: int, device: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"Unknown A-Temporal training arm: {arm}")
    branch = prior_off._json(CONFIG_DIR / f"{arm}.json")
    expected_training = {
        "loss": "masked_value_mse_plus_modality_bce",
        "inference_paths": ["full", "off"],
        "normal_only_fit": True,
        "independent_normal_calibration": True,
    }
    expected = {
        "schema_version": "service-a-temporal-v1",
        "name": arm,
        "summary_mode": ARMS[arm],
        "context_windows": 4,
        "context_width": 28,
        "hidden_dim": 32,
        "branch_dim": 16,
        "value_head_dim": 12,
        "availability_head_dim": 3,
        "training": expected_training,
    }
    if {key: value for key, value in branch.items() if key != "gate"} != expected:
        raise ValueError(f"Configuration differs from the frozen A-Temporal arm: {arm}")
    config = prior_off._run_config("A0", seed, device)
    config.update(a_temporal=branch, exploration=EXPLORATION.copy())
    return config


def _initialize(config: dict) -> ATemporalPredictor:
    settings = config["training"]
    seed = settings["seed"]
    set_seed(seed)
    backbone = TemporalPredictor(hidden_dim=settings["hidden_dim"])
    # Auxiliary initialization must not consume the backbone's RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 1000)
        model = ATemporalPredictor(config["a_temporal"]["summary_mode"])
    model.recurrent.load_state_dict(backbone.recurrent.state_dict())
    model.output.load_state_dict(backbone.output.state_dict())
    return model.to(device=settings["device"])


def _fit(prepared, inputs, config: dict):
    settings = config["training"]
    indices = _fit_indices(prepared, inputs)
    if inputs["context"].shape[1:] != (4, 28) or inputs.get("text_context") is not None:
        raise ValueError("A-Temporal requires the frozen four-window numeric A0 context")
    model = _initialize(config)
    initial_sha256 = prior_four_initial_sha256(model)
    device = torch.device(settings["device"])
    generator = paired_order_generator(settings["seed"], device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    fit_ids = [inputs["ids"][index] for index in indices]
    tensors = {
        name: torch.as_tensor(inputs[name][indices], device=device)
        for name in ("context", "prior_logits", "values", "observed", "availability")
    }
    history = []
    started = time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        order = torch.randperm(len(indices), device=device, generator=generator)
        total = clipped = batches = 0
        for selected in order.split(settings["batch_size"]):
            batch = {name: tensor[selected] for name, tensor in tensors.items()}
            prediction, logits = model(batch["context"], batch["prior_logits"], "full")
            loss, _, _ = temporal_loss(
                prediction, logits, batch["values"], batch["observed"], batch["availability"]
            )
            loss = loss.mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite A-Temporal training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
            )
            clipped += int(norm > settings["gradient_clip"])
            batches += 1
            optimizer.step()
            total += float(loss.detach()) * len(selected)
        history.append(
            {
                "epoch": epoch,
                "mean_loss": total / len(indices),
                "clip_rate": clipped / batches,
                "elapsed_seconds": time.perf_counter() - started,
                "initial_backbone_sha256": initial_sha256,
                "ordered_fit_ids_sha256": content_hash(
                    {"ids": [fit_ids[index] for index in order.cpu().tolist()]}
                ),
            }
        )
        LOGGER.info(
            "A-Temporal epoch %s/%s loss=%.6f", epoch, settings["epochs"], total / len(indices)
        )
    return model, history


def _code_hashes() -> dict:
    paths = [
        Path(__file__).resolve(),
        prior_off.ROOT / "src/service/modeling/a_temporal.py",
        *(prior_off.ROOT / value for value in prior_off.CODE_PATHS.values()),
        *(CONFIG_DIR / f"{arm}.json" for arm in ARMS),
    ]
    return {path.relative_to(prior_off.ROOT).as_posix(): file_digest(path) for path in paths}


def _provenance(config, prepared, prepared_path, inputs, prior):
    return dict(
        prior_off._run_provenance(config, prepared, prepared_path, inputs, prior),
        stage=TRAIN_STAGE,
        method="a_temporal_v1",
        arm=config["a_temporal"]["name"],
        exploration=EXPLORATION,
        code_sha256=_code_hashes(),
    )


def _run_inputs(config, prepared, inputs, prior):
    return {
        "config.json": config,
        "fit_ids.json": sorted(prepared.lists.fit),
        "calibration_ids.json": sorted(prepared.lists.calibration),
        "context_sample_ids.json": prior_off._fit_context(prepared, inputs),
        "feature_order.json": inputs["feature_order"],
        "availability_prior.json": prior,
    }


def train_one(prepared_path: Path, output: Path, arm: str, seed: int, *, device: str) -> Path:
    output = prior_off._protect_output(output, [prepared_path])
    config = frozen_config(arm, seed, device)
    _, prepared, _ = read_prepared(prepared_path)
    if prepared.versions.get("evaluation_version") != prior_off.validate_matrix()["main"]:
        raise ValueError("Expected the frozen v3 prepared data")
    prior_off._validate_normal_scopes(prepared)
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, sample_ids=prepared.lists.fit, availability_prior=prior)
    provenance = _provenance(config, prepared, prepared_path, inputs, prior)
    output.mkdir(parents=True, exist_ok=False)
    try:
        model, history = _fit(prepared, inputs, config)
        files = _run_inputs(config, prepared, inputs, prior)
        files.update({"provenance.json": provenance, "training_history.json": history})
        for name, value in files.items():
            prior_off._write_json(output / "run" / name, value)
        torch.save(
            {"model_state": model.state_dict(), "architecture_metadata": model.metadata()},
            output / "run/checkpoint.pt",
        )
        artifacts = {
            name: prior_off._artifact_record(output, f"run/{name}")
            for name in (*files, "checkpoint.pt")
        }
        identity = {"status": "success", "stage": TRAIN_STAGE, "run_id": output.name}
        prior_off._write_json(
            output / "manifest.json",
            dict(
                identity,
                mlflow_run_id=None,
                config_sha256=artifacts["config.json"]["sha256"],
                provenance=provenance,
                artifacts=artifacts,
            ),
        )
        prior_off._write_json(output / "status.json", identity)
    except Exception as exc:
        LOGGER.exception("A-Temporal training failed: %s/%s", arm, seed)
        prior_off._write_json(output / "status.json", {"status": "failed", "reason": str(exc)})
        raise
    return output


def _restore(root, arm, seed, prepared, prepared_path, inputs, prior, pairing, device):
    if check_run(root)["stage"] != TRAIN_STAGE:
        raise ValueError(f"Not an A-Temporal exploratory training run: {root}")
    manifest = prior_off._json(root / "manifest.json")
    config = frozen_config(arm, seed, pairing["device"])
    expected = _run_inputs(config, prepared, inputs, prior)
    names = set(expected) | {"provenance.json", "training_history.json", "checkpoint.pt"}
    if set(manifest["artifacts"]) != names or any(
        manifest["artifacts"][name]["path"] != f"run/{name}" for name in names
    ):
        raise ValueError(f"Unexpected A-Temporal artifact inventory: {root}")
    for name, value in expected.items():
        if prior_off._json(root / "run" / name) != value:
            raise ValueError(f"A-Temporal artifact differs from the frozen protocol: {root}/{name}")
    provenance = manifest["provenance"]
    expected_provenance = _provenance(config, prepared, prepared_path, inputs, prior)
    if (
        any(
            provenance.get(key) != value
            for key, value in expected_provenance.items()
            if key not in {"git_revision", "git_dirty", "runtime"}
        )
        or provenance["runtime"]["default_dtype"] != pairing["dtype"]
    ):
        raise ValueError(f"A-Temporal provenance differs from the frozen protocol: {root}")
    history = prior_off._json(root / "run/training_history.json")
    if (
        [row["epoch"] for row in history] != list(range(1, config["training"]["epochs"] + 1))
        or [row["ordered_fit_ids_sha256"] for row in history] != pairing["ordered_fit_ids_sha256"]
        or any(
            row["initial_backbone_sha256"] != pairing["initial_backbone_sha256"]
            or not np.isfinite(row["mean_loss"])
            or not 0 <= row["clip_rate"] <= 1
            for row in history
        )
    ):
        raise ValueError(f"A-Temporal training is not paired with the frozen A0: {root}")
    checkpoint = root / "run/checkpoint.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ATemporalPredictor(ARMS[arm])
    if model.metadata() != payload["architecture_metadata"] or any(
        tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
        for tensor in payload["model_state"].values()
    ):
        raise ValueError(f"Unexpected A-Temporal architecture or checkpoint dtype: {root}")
    model.load_state_dict(payload["model_state"], strict=True)
    return (
        model.to(device=device, dtype=torch.float32),
        manifest["artifacts"]["checkpoint.pt"]["sha256"],
    )


class _ScoringPath(nn.Module):
    """Bind a mode to the shared checkpoint, adapting the existing scorer's signature."""

    def __init__(self, model, mode: str):
        super().__init__()
        self.model = model
        self.mode = mode

    def forward(self, context, prior_logits, text_context):
        if text_context is not None:
            raise ValueError("A-Temporal inference accepts numeric context only")
        return self.model(context, prior_logits, self.mode)


def _score_path(model, mode, inputs, calibration_ids, main_rows, local_rows, staging, prefix):
    from scripts.service_exploration_results import score_record

    adapter = _ScoringPath(model, mode)
    calibration = prior_off._repeat_score_frame(adapter, inputs, calibration_ids, None, prefix)
    q99 = prior_off.calibrate_q99(calibration, set(calibration_ids))
    artifacts = {
        "calibration": prior_off._write_calibration(
            staging / f"{prefix}-calibration.parquet", calibration, q99
        ),
    }
    reports = {}
    for scope, rows in (("main", main_rows), ("local", local_rows)):
        scores = prior_off._repeat_score_frame(
            adapter, inputs, rows.index[rows.scored], None, f"{prefix}/{scope}"
        )
        report, scored = prior_off._score_scope(rows, scores, q99)
        scored["score_source"] = np.where(scored.scored, "checkpoint", "unscored")
        artifacts[scope] = prior_off._write_evaluation(
            staging / f"{prefix}-{scope}.parquet", scored, report
        )
        reports[scope] = report
        if scope == "main":
            main_scored = scored
    return score_record(
        reports["main"],
        reports["local"],
        main_scored,
        q99=q99,
        score_artifacts=artifacts,
    )


def _load_runs(runs_path: Path) -> dict:
    runs = prior_off._json(runs_path)
    if (
        not isinstance(runs, dict)
        or set(runs) != set(ARMS)
        or any(
            not isinstance(by_seed, dict) or set(by_seed) != set(map(str, SEEDS))
            for by_seed in runs.values()
        )
    ):
        raise ValueError("Run map must contain exactly the three A-Temporal arms and five seeds")
    resolved = {
        (arm, seed): prior_off._resolve_run_path(runs[arm][str(seed)], runs_path).resolve()
        for arm in ARMS
        for seed in SEEDS
    }
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("A-Temporal training directory reused across arms or seeds")
    return resolved


def evaluate(args: argparse.Namespace) -> Path:
    from scripts.service_exploration_results import summarize_against_locked

    runs = _load_runs(args.runs.resolve())
    frozen = args.frozen_evaluation_dir.resolve()
    inputs_to_protect = [
        args.prepared,
        args.bundle,
        args.acceptance,
        args.local_bundle,
        args.local_acceptance,
        args.prepared_label_bundle,
        args.resource_grid,
        args.runs,
        frozen,
        *runs.values(),
    ]
    output = prior_off._protect_output(args.output, [path for path in inputs_to_protect if path])
    prior_off._verify_evaluation_output(frozen, include_stop=False)
    protocol, prepared, inputs, prior, main_rows, local_rows = prior_off.load_protocol(
        args.prepared,
        args.bundle,
        args.acceptance,
        args.local_bundle,
        args.local_acceptance,
        args.prepared_label_bundle,
        args.resource_grid,
    )
    if local_rows is None or protocol != prior_off._json(frozen / "protocol.json"):
        raise ValueError("Evaluation must reproduce the locked main and local scoring scopes")
    anchor = prior_off._json(frozen / "A0.json")
    paths = [f"{arm}-{mode}" for arm in ARMS for mode in ("Full", "Off")]
    records = {path: {} for path in paths}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".a-temporal-", dir=output.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        for (arm, seed), root in runs.items():
            pairing = anchor[str(seed)]["pairing"]
            model, checkpoint_hash = _restore(
                root, arm, seed, prepared, args.prepared, inputs, prior, pairing, args.device
            )
            for mode in ("full", "off"):
                path = f"{arm}-{mode.title()}"
                records[path][str(seed)] = dict(
                    _score_path(
                        model,
                        mode,
                        inputs,
                        prepared.lists.calibration,
                        main_rows,
                        local_rows,
                        staging,
                        f"{path}-{seed}",
                    ),
                    checkpoint_sha256=checkpoint_hash,
                    training_run=prior_off._reference(root),
                    correction_mode=mode,
                    pairing=pairing,
                    score_device=str(next(model.parameters()).device),
                    score_dtype=str(next(model.parameters()).dtype),
                )
        contrasts = tuple(
            ("A-Temporal-Off", reference)
            for reference in (
                "A-Temporal-Full",
                "A-Temporal-Unordered-Off",
                "A-Temporal-NoDelta-Off",
            )
        )
        summary = summarize_against_locked(records, frozen, contrasts=contrasts)
        prior_off._write_json(staging / "summary.json", dict(summary, exploration=EXPLORATION))
        for path, by_seed in records.items():
            prior_off._write_json(staging / f"{path}.json", by_seed)
        prior_off._write_json(staging / "protocol.json", protocol)
        prior_off._write_json(
            staging / "manifest.json",
            {
                "status": "success",
                "run_id": output.name,
                "exploration": EXPLORATION,
                "seeds": list(SEEDS),
                "inference_paths": paths,
                "frozen_evaluation": prior_off._reference(frozen),
                "runs": prior_off._path_reference(args.runs),
                "runtime": prior_off._runtime_identity(),
                "git_revision": prior_off._git_revision(),
                "code_sha256": {
                    **_code_hashes(),
                    "scripts/service_exploration_results.py": file_digest(
                        prior_off.ROOT / "scripts/service_exploration_results.py"
                    ),
                },
                "artifacts": {
                    item.name: prior_off._artifact_record(staging, item.name)
                    for item in sorted(staging.iterdir())
                },
            },
        )
        output.mkdir(exist_ok=False)
        try:
            manifest = staging / "manifest.json"
            for item in sorted(staging.iterdir()):
                if item != manifest:
                    item.replace(output / item.name)
            manifest.replace(output / manifest.name)
            prior_off._write_json(
                output / "status.json",
                {
                    "status": "success",
                    "manifest": prior_off._artifact_record(output, manifest.name),
                },
            )
        except OSError as exc:
            LOGGER.exception("Failed to publish A-Temporal evaluation: %s", output)
            prior_off._write_json(output / "status.json", {"status": "failed", "reason": str(exc)})
            raise
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--arm", choices=ARMS, required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    score = commands.add_parser("evaluate")
    for name in (
        "bundle",
        "acceptance",
        "local-bundle",
        "local-acceptance",
        "runs",
        "frozen-evaluation-dir",
    ):
        score.add_argument(f"--{name}", type=Path, required=True)
    for name in ("prepared-label-bundle", "resource-grid"):
        score.add_argument(f"--{name}", type=Path)
    for command in (train, score):
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "train":
        train_one(args.prepared, args.output, args.arm, args.seed, device=args.device)
    else:
        evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
