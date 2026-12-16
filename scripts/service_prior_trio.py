"""Run the preregistered Service prior-GRU trio matrix on an isolated gpu-b checkout."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_prior_off import _json, _protect_output
from scripts.service_prior_trio_protocol import (
    BASE_COMMIT,
    MATRIX_SHA256,
    ROOT,
    SCORE_DEVICE,
    bind_protocol,
    validate_preflight,
    write_preflight,
)
from src.service.modeling.prior_trio import ANCHORS, ARMS, NEW_ARMS, SEEDS, TrioPredictor
from src.service.modeling.temporal import restore_temporal_model
from src.service.preparation import file_digest

LOGGER = logging.getLogger(__name__)


def _source_lock(code_lock: Path) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if (
        commit != BASE_COMMIT
        or subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--"], cwd=ROOT, check=False
        ).returncode
    ):
        raise ValueError("Trio deployment must preserve the tracked preregistration base")
    expected = {
        "configs/service/prior_trio/matrix.json",
        "scripts/service_prior_trio.py",
        "scripts/service_prior_trio_evaluate.py",
        "scripts/service_prior_trio_protocol.py",
        "scripts/service_prior_trio_train.py",
        "src/service/modeling/prior_lbp.py",
        "src/service/modeling/prior_lista.py",
        "src/service/modeling/prior_node.py",
        "src/service/modeling/prior_trio.py",
    }
    observed = {}
    for line in code_lock.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        relative = Path(name)
        path = ROOT / relative
        if (
            relative.is_absolute()
            or relative.as_posix() != name
            or ".." in relative.parts
            or path.resolve() != path
            or name in observed
            or file_digest(path) != digest
        ):
            raise ValueError(f"Deployed source lock mismatch: {name}")
        observed[name] = digest
    if not expected <= set(observed):
        raise ValueError("Incomplete trio source lock")
    return {"commit": commit, "matrix_sha256": MATRIX_SHA256, "files": observed}


def _protected(binding) -> list[Path]:
    return [ROOT, *map(Path, binding.identity["protected_inputs"])]


def _exclusive_json(output: Path, value: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def _bind_execution(args):
    code = _source_lock(args.code_lock)
    binding = bind_protocol(args.m3)
    validate_preflight(binding, _json(args.preflight), code)
    source = {
        **code,
        "preflight_sha256": file_digest(args.preflight),
        "data": binding.identity,
    }
    return binding, source


def _read_new(root, binding, source, arm, seed):
    from scripts.service_prior_trio_train import read_train_run

    payload, digest, pairing = read_train_run(
        root,
        arm,
        seed,
        binding.prepared,
        binding.inputs,
        binding.prior,
        expected_pairing=binding.pairing[seed],
        source_binding=source,
    )
    if pairing != binding.pairing[seed]:
        raise ValueError(f"New checkpoint is unpaired: {arm}/{seed}")
    return payload, digest, root


def _train(output, binding, source, arm, seed):
    from scripts.service_prior_trio_train import train_one

    # Bind and fit only the Normal-fit slice. The evaluator receives the full protocol separately.
    output = _protect_output(output, _protected(binding))
    LOGGER.info("Training %s seed %s", arm, seed)
    path = train_one(
        binding.prepared,
        binding.inputs,
        binding.prior,
        output,
        arm,
        seed,
        expected_pairing=binding.pairing[seed],
        source_binding=source,
    )
    LOGGER.info("Published verified %s seed %s at %s", arm, seed, path)
    return path


def _lock_matrix(run_dir, binding, source, lock_path):
    entries = {}
    for seed in SEEDS:
        for arm in ARMS:
            stem = f"{arm}-s{seed}"
            if arm in ANCHORS:
                _, digest, run = binding.anchors[arm, seed]
            else:
                run = (run_dir / stem).resolve()
                if run.parent != run_dir.resolve():
                    raise ValueError(f"Run escapes the batch directory: {stem}")
                _, digest, _ = _read_new(run, binding, source, arm, seed)
            manifest = run / "manifest.json"
            entries[stem] = {
                "manifest": str(manifest),
                "manifest_sha256": file_digest(manifest),
                "checkpoint_sha256": digest,
            }
    _exclusive_json(lock_path, {"source": source, "entries": entries})
    LOGGER.info("Locked %s checkpoints in %s", len(entries), lock_path)


def _evaluate(binding, source, lock_path, output):
    from scripts.service_prior_trio_evaluate import bind_evaluation_protocol, evaluate

    lock = _json(lock_path)
    expected = {f"{arm}-s{seed}" for seed in SEEDS for arm in ARMS}
    if lock["source"] != source or set(lock["entries"]) != expected:
        raise ValueError("Evaluation requires a complete matrix bound to the current source")
    models, checkpoints = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            entry = lock["entries"][f"{arm}-s{seed}"]
            run = Path(entry["manifest"]).parent
            if arm in ANCHORS:
                payload, digest, expected_run = binding.anchors[arm, seed]
                if run != expected_run:
                    raise ValueError(f"Incorrect historical run: {arm}/{seed}")
                model = restore_temporal_model(payload, binding.inputs, device=SCORE_DEVICE)
            else:
                payload, digest, _ = _read_new(run, binding, source, arm, seed)
                model = TrioPredictor(arm, seed).to(SCORE_DEVICE)
                model.load_state_dict(payload["model_state"], strict=True)
            if digest != entry["checkpoint_sha256"]:
                raise ValueError(f"Locked checkpoint has changed: {arm}/{seed}")
            checkpoints[arm, seed] = entry
            models[arm, seed] = model.eval()
    protocol = bind_evaluation_protocol(
        binding.protocol,
        binding.inputs,
        binding.main_rows,
        binding.local_rows,
        binding.prepared.lists.calibration,
    )
    metadata = {
        "checkpoints": checkpoints,
        "source": source,
        "checkpoint_lock_sha256": file_digest(lock_path),
        "historical_evaluation": str(Path(binding.identity["m3"]) / "evaluation"),
        "historical_evaluation_sha256": binding.identity["historical_evaluation_sha256"],
        "protected_inputs": [str(path) for path in _protected(binding)],
        "pairing": {str(seed): pair for seed, pair in binding.pairing.items()},
    }
    output = _protect_output(output, _protected(binding))
    LOGGER.info("Starting the unified 27-path × five-seed evaluation")
    audit = evaluate(models, binding.inputs, protocol, output, metadata)
    LOGGER.info("Evaluation published: %s", output)
    return audit


def _status(root, state, **details):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, prefix=".batch-status-", delete=False
    ) as handle:
        json.dump(dict(status=state, **details), handle, indent=2)
    Path(handle.name).replace(root / "batch-status.json")


def _batch_paths(root, binding):
    for name in ("run", "data", "report"):
        child = root / name
        if child.is_symlink() or not child.is_dir():
            raise ValueError(f"Batch requires a reserved directory: {child}")
    if any((root / "run").iterdir()):
        raise ValueError("Batch requires an empty run directory")
    for name in (
        "data/checkpoints.json",
        "report/audit.json",
        "evaluation",
        "batch-status.json",
        ".batch-reservation",
    ):
        output = root / name
        if os.path.lexists(output):
            raise FileExistsError(output)
        _protect_output(output, _protected(binding))


def _run_batch(args, binding, source):
    root = args.root.resolve()
    run_dir = root / "run"
    _batch_paths(root, binding)
    with (root / ".batch-reservation").open("x", encoding="utf-8"):
        completed = 0
        total = len(SEEDS) * len(NEW_ARMS)
        progress = {"completed": completed, "total": total, "stage": "training"}
        try:
            for seed in SEEDS:
                for arm in NEW_ARMS:
                    progress.update(completed=completed, arm=arm, seed=seed)
                    _status(root, "training", **progress)
                    _train(run_dir / f"{arm}-s{seed}", binding, source, arm, seed)
                    completed += 1
            lock = root / "data" / "checkpoints.json"
            progress = {"completed": completed, "total": total, "stage": "locking"}
            _status(root, "locking", **progress)
            _lock_matrix(run_dir, binding, source, lock)
            progress["stage"] = "evaluating"
            _status(root, "evaluating", **progress)
            audit = _evaluate(binding, source, lock, root / "evaluation")
            _exclusive_json(root / "report" / "audit.json", audit)
            _status(root, "complete", completed=completed, total=total)
        except Exception as exc:
            _status(root, "failed", **progress, reason=str(exc))
            raise


def _bound_args(command) -> None:
    command.add_argument("--m3", required=True, type=Path)
    command.add_argument("--preflight", required=True, type=Path)
    command.add_argument("--code-lock", required=True, type=Path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight", help="Revalidate and replay #53 anchors")
    preflight.add_argument("--m3", required=True, type=Path)
    preflight.add_argument("--code-lock", required=True, type=Path)
    preflight.add_argument("--output", required=True, type=Path)
    train = commands.add_parser("train-one", help="Train an isolated registered arm/seed")
    _bound_args(train)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--arm", choices=NEW_ARMS, required=True)
    train.add_argument("--seed", choices=SEEDS, required=True, type=int)
    verify = commands.add_parser("verify", help="Verify and lock the 70-run matrix")
    _bound_args(verify)
    verify.add_argument("--run-dir", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    evaluation = commands.add_parser("evaluate", help="Evaluate all locked checkpoints together")
    _bound_args(evaluation)
    evaluation.add_argument("--checkpoint-lock", required=True, type=Path)
    evaluation.add_argument("--output", required=True, type=Path)
    batch = commands.add_parser("run-batch", help="Train the 60 new arms and evaluate once")
    _bound_args(batch)
    batch.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "preflight":
        code = _source_lock(args.code_lock)
        report = write_preflight(bind_protocol(args.m3), args.output, code)
        LOGGER.info("Replayed %d exact historical paths", len(report["anchor_replay"]["paths"]))
        return 0
    binding, source = _bind_execution(args)
    if args.command == "train-one":
        _train(args.output, binding, source, args.arm, args.seed)
    elif args.command == "verify":
        output = _protect_output(args.output, _protected(binding))
        _lock_matrix(args.run_dir, binding, source, output)
    elif args.command == "evaluate":
        _evaluate(binding, source, args.checkpoint_lock, args.output)
    elif args.command == "run-batch":
        _run_batch(args, binding, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
