"""Run the frozen selected17 G/AR/RBF paired queue on one gpu-b GPU."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

import torch

from scripts.service_model import _environment, check_run, read_prepared, score_ids
from scripts.service_revaluate_temporal import accepted_bundle, rebind
from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.config import content_hash
from src.service.modeling.temporal import build_temporal_model
from src.service.preparation import checked_path, file_digest
from src.utils.seed import set_seed

FREEZE = ROOT / "configs/service/tt_prior_gru_paired_v3_freeze.json"
SPEC = ROOT / "docs/research/service-20261019/prior-gru-ar-spec.md"
PRIMARY_GROUPS = ("g", "ar", "rbf")
EVALUATOR = ROOT / "scripts/service_prior_gru_paired.py"
TRAINER = ROOT / "scripts/service_temporal_model.py"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def store_json(path: Path, value) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    staging.replace(path)


def verify_hash(path: Path, digest: str) -> None:
    if file_digest(path) != digest:
        raise ValueError(f"Frozen file hash mismatch: {path}")


def read_frozen_configs() -> tuple[dict, dict[str, Path]]:
    freeze = load_json(FREEZE)
    verify_hash(SPEC, freeze["spec_sha256"])
    paths = {}
    for group in (*PRIMARY_GROUPS, "unordered"):
        record = freeze["configs"][group]
        path = FREEZE.parent / record["filename"]
        verify_hash(path, record["sha256"])
        validate_temporal_config(load_json(path))
        paths[group] = path
    return freeze, paths


def preflight_data(prepared_path: Path, bundle_path: Path, acceptance: Path, freeze: dict) -> dict:
    verify_hash(acceptance, freeze["acceptance_sha256"])
    bundle, bundle_manifest = accepted_bundle(bundle_path, acceptance)
    verify_hash(bundle_manifest, freeze["bundle_manifest_sha256"])
    if bundle["manifest"]["evaluation_version"] != freeze["evaluation_version"]:
        raise ValueError("Unexpected v3 evaluation version")
    check_run(prepared_path)
    tables, prepared, _ = read_prepared(prepared_path)
    tables, lists = rebind(tables, prepared, bundle)
    labels = tables.labels.set_index("sample_id").loc[list(lists.main_test), "label"]
    counts = {
        "rows": len(labels),
        "positive": int(labels.eq(1).sum()),
        "negative": int(labels.eq(0).sum()),
    }
    if counts != freeze["primary_counts"]:
        raise ValueError(f"Unexpected v3 main evaluation counts: {counts}")
    return {
        "prepared": str(prepared_path),
        "prepared_manifest_sha256": file_digest(prepared_path / "manifest.json"),
        "bundle": str(bundle_path),
        "bundle_manifest_sha256": file_digest(bundle_manifest),
        "acceptance": str(acceptance),
        "acceptance_sha256": file_digest(acceptance),
        "semantic_hashes": bundle["manifest"]["semantic_hashes"],
        "source_lists_hash": prepared.lists.lists_hash,
        "evaluation_lists_hash": lists.lists_hash,
        "ids_hashes": {
            name: content_hash({"ids": sorted(ids)})
            for name, ids in (
                ("fit", lists.fit),
                ("calibration", lists.calibration),
                ("source_test", score_ids(prepared.lists, "test")),
                ("main_test", lists.main_test),
            )
        },
        "v3_counts": counts,
    }


def verify_source(source_manifest: Path) -> dict:
    source = load_json(source_manifest)
    if _environment()["git_commit"] != source["git_commit"]:
        raise ValueError("Deployment HEAD differs from the frozen source manifest")
    required = (FREEZE, SPEC, EVALUATOR, TRAINER, Path(__file__).resolve())
    if not all(path.relative_to(ROOT).as_posix() in source["files"] for path in required):
        raise ValueError("Incomplete source freeze")
    for relative, digest in source["files"].items():
        verify_hash(checked_path(ROOT, relative), digest)
    return source


def export_source(directory: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

    if git("branch", "--show-current").strip() != "exp/service-prior-gru-ar":
        raise ValueError("Freeze must originate from exp/service-prior-gru-ar")
    _, configs = read_frozen_configs()
    paths = set(git("ls-files", "-z", "--", "src", "scripts", "configs").split("\0")) - {""}
    paths.update(
        path.relative_to(ROOT).as_posix()
        for path in (
            *configs.values(),
            FREEZE,
            SPEC,
            EVALUATOR,
            Path(__file__).resolve(),
            ROOT / "tests/test_service_gru_architectures.py",
            ROOT / "tests/test_service_prior_gru_paired.py",
            ROOT / "tests/test_run_service_prior_gru_paired.py",
        )
    )
    files = {name: file_digest(checked_path(ROOT, name)) for name in sorted(paths)}
    directory.mkdir(parents=True, exist_ok=False)
    store_json(
        directory / "source.json", {"git_commit": git("rev-parse", "HEAD").strip(), "files": files}
    )
    (directory / "paths.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    (directory / "sha256sums").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in files.items()), encoding="utf-8"
    )


def gpu_smoke(configs: dict[str, Path], seeds: list[int]) -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one gpu-b GPU through CUDA_VISIBLE_DEVICES")
    context = torch.ones(3, 4, 28, device="cuda")
    prior = torch.zeros(3, 3, device="cuda")
    for seed in seeds:
        expected = None
        for group in (*PRIMARY_GROUPS, "unordered"):
            settings = load_json(configs[group])["training"]
            set_seed(seed)
            model = build_temporal_model({"context": context}, settings).to("cuda")
            prediction, logits = model(context, prior)
            if prediction.device.type != "cuda" or logits.device.type != "cuda":
                raise RuntimeError("CUDA smoke ran without CUDA")
            order = torch.randperm(12, device="cuda")
            actual = (prediction.detach(), logits.detach(), order)
            if expected is None:
                expected = actual
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
            (prediction.square().mean() + logits.square().mean()).backward()
            if not all(
                param.grad is not None and param.grad.isfinite().all()
                for param in model.parameters()
            ):
                raise RuntimeError(f"CUDA smoke gradient failure: {group} seed {seed}")
    return {
        "device": torch.cuda.get_device_name(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seeds": seeds,
    }


def fit_group(
    group: str, configs: dict[str, Path], seeds: list[int], root: Path, inputs: dict
) -> None:
    runs_path = root / "runs.json"
    tracking = f"sqlite:///{root / 'mlflow.db'}"
    for seed in seeds:
        runs = load_json(runs_path) if runs_path.exists() else {}
        seeded = runs.setdefault(group, {})
        if str(seed) in seeded:
            check_run(seeded[str(seed)])
            continue
        prefix = f"{root.name}-{group}-s{seed}"
        attempt = 1
        while (root / f"{prefix}-a{attempt}").exists() or (
            root / f"{prefix}-a{attempt}.log"
        ).exists():
            attempt += 1
        output = root / f"{prefix}-a{attempt}"
        print(f"Starting {output.name}", flush=True)
        with (root / f"{output.name}.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(TRAINER),
                    "--config",
                    str(configs[group]),
                    "--prepared",
                    inputs["prepared"],
                    "--output",
                    str(output),
                    "--tracking-uri",
                    tracking,
                    "--method",
                    "gru",
                    "--seed",
                    str(seed),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        check_run(output)
        seeded[str(seed)] = str(output)
        store_json(runs_path, runs)


def evaluate(root: Path, inputs: dict, groups: tuple[str, ...], phase: str) -> dict:
    output = root / f"{phase}.json"
    attempt = 1
    while (root / f"{phase}-a{attempt}.log").exists():
        attempt += 1
    current_runs = load_json(root / "runs.json")
    runs_path = root / f"{phase}-runs.json"
    phase_runs = {group: current_runs[group] for group in groups}
    if runs_path.exists() and load_json(runs_path) != phase_runs:
        raise ValueError(f"Run mapping changed after evaluation started: {runs_path}")
    if not runs_path.exists():
        store_json(runs_path, phase_runs)
    if not output.exists():
        with (root / f"{phase}-a{attempt}.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(EVALUATOR),
                    "--prepared",
                    inputs["prepared"],
                    "--bundle",
                    inputs["bundle"],
                    "--acceptance",
                    inputs["acceptance"],
                    "--runs",
                    str(runs_path),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    report = load_json(output)
    bindings = (
        "prepared_manifest_sha256",
        "bundle_manifest_sha256",
        "acceptance_sha256",
        "semantic_hashes",
        "source_lists_hash",
        "evaluation_lists_hash",
        "ids_hashes",
    )
    if (
        report["status"] != "success"
        or report["runs_spec_sha256"] != file_digest(runs_path)
        or any(report["protocol"][field] != inputs[field] for field in bindings)
        or report["protocol"]["counts"] != inputs["v3_counts"]
        or set(report["runs"]) != set(groups)
        or any(set(report["runs"][group]) != set(phase_runs[group]) for group in groups)
    ):
        raise ValueError(f"Published evaluation does not match frozen inputs: {output}")
    for group, seeded in phase_runs.items():
        for seed, path in seeded.items():
            record = report["runs"][group][seed]
            run = Path(path).resolve()
            if Path(record["path"]).resolve() != run:
                raise ValueError(f"Published evaluation does not match frozen run: {group}/{seed}")
            verify_hash(run / "manifest.json", record["manifest_sha256"])
    return report


def run_matrix(
    configs: dict[str, Path], seeds: list[int], root: Path, inputs: dict, source: Path
) -> str:
    for group in PRIMARY_GROUPS:
        fit_group(group, configs, seeds, root, inputs)
    verify_source(source)
    primary = evaluate(root, inputs, PRIMARY_GROUPS, "primary")
    ar_pass = primary["decisions"]["ar_main_gate_pass"]
    if type(ar_pass) is not bool:
        raise ValueError("AR main gate must be boolean")
    if not ar_pass:
        return "primary.json"
    fit_group("unordered", configs, seeds, root, inputs)
    verify_source(source)
    evaluate(root, inputs, (*PRIMARY_GROUPS, "unordered"), "final")
    return "final.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "bundle", "acceptance", "source-manifest", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    parser.add_argument("--export-source", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.export_source:
        export_source(args.export_source)
        return
    if not all((args.prepared, args.bundle, args.acceptance, args.source_manifest, args.output)):
        parser.error(
            "--prepared, --bundle, --acceptance, --source-manifest and --output are required"
        )
    freeze, configs = read_frozen_configs()
    source = verify_source(args.source_manifest)
    inputs = preflight_data(args.prepared, args.bundle, args.acceptance, freeze)
    identity = {
        "freeze_sha256": file_digest(FREEZE),
        "source": source,
        "inputs": inputs,
        "environment": _environment(),
        "cuda_smoke": gpu_smoke(configs, freeze["seeds"]),
    }
    if args.preflight_only:
        print(json.dumps(identity, indent=2, sort_keys=True))
        return

    import fcntl

    root = args.output
    if not root.is_dir():
        root.mkdir(parents=True, exist_ok=False)
    with (root / "queue.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = root / "identity.json"
        if identity_path.exists():
            if load_json(identity_path) != identity:
                raise ValueError("Queue is frozen against a different execution identity")
        else:
            if any(path != root / "queue.lock" for path in root.iterdir()):
                raise ValueError(f"Queue directory is not empty: {root}")
            store_json(identity_path, identity)
        store_json(root / "queue-status.json", {"status": "running", "pid": os.getpid()})
        try:
            report = run_matrix(configs, freeze["seeds"], root, inputs, args.source_manifest)
            store_json(root / "queue-status.json", {"status": "success", "report": report})
        except Exception as exc:
            store_json(root / "queue-status.json", {"status": "failed", "error": repr(exc)})
            raise


if __name__ == "__main__":
    main()
