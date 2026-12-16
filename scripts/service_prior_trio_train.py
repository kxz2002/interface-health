"""Train and validate one isolated trio arm; protocol selection lives in the caller."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import inspect
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.service_prior_off import (
    _git_revision,
    _protect_output,
    _runtime_identity,
    _validate_normal_scopes,
    frozen_config,
)
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.prior_trio import MATRIX_PATH, NEW_ARMS, SEEDS, TrioPredictor, load_matrix
from src.service.modeling.temporal import (
    paired_order_generator,
    prior_four_initial_sha256,
    temporal_inputs,
    temporal_loss,
)
from src.service.preparation import file_digest
from src.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
STAGE = "service_prior_trio_train"
SCHEMA = "service-prior-trio-train-v1"
TENSOR_NAMES = ("context", "values", "observed", "availability", "prior_logits")
CHECKPOINT = "checkpoint.pt"
HISTORY = "training_history.json"
PROVENANCE = "provenance.json"
DIAGNOSTICS = "fit_diagnostics.json"
LBP_FIELDS = (slice(0, 3), slice(3, 8), slice(8, 12))
LBP_PAIRS = ((0, 1), (0, 2), (1, 2))


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, allow_nan=False), encoding="utf-8")


def _digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _config(arm: str, seed: int, expected_pairing: dict, device: str | None = None) -> dict:
    if arm not in NEW_ARMS or type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Unknown new trio arm or seed: {arm}/{seed}")
    config = frozen_config("A0", seed)
    config.pop("isolation_forest")
    config.pop("quantiles")
    config.update(schema_version=SCHEMA, arm=arm, architecture=TrioPredictor.architecture)
    if not isinstance(expected_pairing, dict):
        raise ValueError("Historical pairing must come from read_train_run")
    paired_device = expected_pairing.get("device")
    order = expected_pairing.get("ordered_fit_ids_sha256")
    if (
        paired_device not in ("cuda", "cpu")
        or (device is not None and device != paired_device)
        or expected_pairing.get("dtype") != "torch.float32"
        or not _digest(expected_pairing.get("initial_backbone_sha256"))
        or not isinstance(order, list)
        or len(order) != config["training"]["epochs"]
        or not all(map(_digest, order))
    ):
        raise ValueError("Invalid historical pairing device, dtype, initial hash or epoch hashes")
    config["training"].update(device=paired_device, correction_mode="full", optimizer="AdamW")
    return config


def _fit_inputs(prepared, supplied: dict, prior: dict) -> dict:
    if prepared.versions.get("evaluation_version") != load_matrix()["main"]:
        raise ValueError("Expected the frozen v3 prepared source")
    _validate_normal_scopes(prepared)
    fit_ids = sorted(prepared.lists.fit)
    if prior != fit_availability(prepared, fit_ids) or supplied.get("availability_prior") != prior:
        raise ValueError("Availability prior differs from the frozen Normal-fit prior")
    ids = list(supplied["ids"])
    lookup = {sample_id: index for index, sample_id in enumerate(ids)}
    if len(lookup) != len(ids) or not set(fit_ids) <= lookup.keys():
        raise ValueError("Missing or duplicate fit input IDs")
    if supplied.get("text_context") is not None or supplied.get("neighbor_features") is not None:
        raise ValueError("Trio training accepts only frozen numeric temporal inputs")

    # Rebuild only fit data to catch a correct-looking ID list attached to shifted tensors.
    canonical = temporal_inputs(prepared, 4, sample_ids=fit_ids, availability_prior=prior)
    indices = [lookup[sample_id] for sample_id in fit_ids]
    identity = canonical["identity"]
    if not supplied["identity"].iloc[indices].reset_index(drop=True).equals(identity):
        raise ValueError("Fit row identity differs from the frozen source")
    if supplied["feature_order"] != canonical["feature_order"] or any(
        supplied["history_ids"].get(sample_id) != canonical["history_ids"][sample_id]
        for sample_id in fit_ids
    ):
        raise ValueError("Fit feature order or history identities differ from the frozen source")
    for name in TENSOR_NAMES:
        actual = supplied[name]
        expected = canonical[name]
        if (
            not isinstance(actual, np.ndarray)
            or actual.shape != (len(ids), *expected.shape[1:])
            or actual.dtype != expected.dtype
            or not np.array_equal(actual[indices], expected)
        ):
            raise ValueError(f"Fit tensor {name} differs from the frozen source")
    return canonical


def _tensor_hash(array: np.ndarray) -> str:
    digest = hashlib.sha256(f"{array.dtype.str}:{array.shape}\0".encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _source(prepared, fit: dict, source_binding: dict) -> dict:
    if not isinstance(source_binding, dict) or not source_binding:
        raise ValueError("A nonempty external protocol/anchor source binding is required")
    return {
        "source_binding": json.loads(json.dumps(source_binding, sort_keys=True, allow_nan=False)),
        "versions": prepared.versions,
        "input_hashes": prepared.hashes,
        "lists_hash": prepared.lists.lists_hash,
        "fit_ids_sha256": content_hash({"ids": fit["ids"]}),
        "calibration_ids_sha256": content_hash({"ids": sorted(prepared.lists.calibration)}),
        "fit_context_sha256": content_hash(fit["history_ids"]),
        "feature_order": fit["feature_order"],
        "prior_sha256": content_hash(fit["availability_prior"]),
        "fit_tensors_sha256": {name: _tensor_hash(fit[name]) for name in TENSOR_NAMES},
    }


def _bound_identity(source_binding: dict) -> dict:
    identity = source_binding.get("data", source_binding)
    if not isinstance(identity, dict):
        raise ValueError("Protocol source identity must be a dictionary")
    return identity


def _code_hashes(model: TrioPredictor) -> dict[str, str]:
    sources = {
        Path(__file__).resolve(),
        MATRIX_PATH.resolve(),
        *(
            Path(inspect.getfile(obj)).resolve()
            for obj in (
                type(model),
                type(model.correction),
                temporal_inputs,
                fit_availability,
                set_seed,
            )
        ),
    }
    return {path.relative_to(ROOT).as_posix(): file_digest(path) for path in sorted(sources)}


def _runtime(device: torch.device) -> dict:
    result = _runtime_identity()
    result.update(
        device=str(device),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    )
    if device.type == "cuda":
        result.update(
            cuda_device=torch.cuda.get_device_name(device),
            cuda_capability=list(torch.cuda.get_device_capability(device)),
            cudnn=torch.backends.cudnn.version(),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        )
    return result


def _model_metadata(model: TrioPredictor) -> dict:
    return {
        "architecture": model.architecture,
        "arm": model.arm,
        "seed": model.seed,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "buffer_elements": sum(buffer.numel() for buffer in model.buffers()),
    }


def _activation_summary(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().norm(dim=-1).mean()


def _lbp_support(context):
    return [
        (context[..., -1] > 0)
        & (context[..., 24 + modality] > 0)
        & (context[..., 12 + fields.start : 12 + fields.stop] > 0).any(dim=-1)
        for modality, fields in enumerate(LBP_FIELDS)
    ]


def _lbp_joints(context):
    support = _lbp_support(context)
    return [support[left] & support[right] for left, right in LBP_PAIRS]


@torch.no_grad()
def _family_summary(module, arm, context, hidden) -> dict:
    exists = (context[..., -1] > 0).any(dim=1)
    if arm.startswith(("L1", "L3")):
        details = module.diagnostics(context, hidden)
        active = details.codes[details.has_history] != 0
        gram = details.gram
        off_diagonal = gram[~torch.eye(len(gram), dtype=torch.bool, device=gram.device)].abs()
        return dict(
            history_rows=len(active),
            nonzero_rate=active.float().mean((0, 2)).tolist() if len(active) else None,
            all_zero_rate=(~active.any(-1)).float().mean(0).tolist() if len(active) else None,
            atom_usage=active.float().mean(0).tolist() if len(active) else None,
            dictionary_mean_abs_similarity=float(off_diagonal.mean()),
            dictionary_max_abs_similarity=float(off_diagonal.max()),
            thresholds=details.thresholds.tolist() if details.thresholds is not None else None,
            step_size=float(details.step_size),
        )
    if arm.startswith("LBP"):
        from src.service.modeling.prior_lbp import _next_joint_projection

        joints = _lbp_joints(context)
        counts = torch.stack([joint.sum(1) for joint in joints], dim=1)
        projected = []
        for modality, fields in enumerate(LBP_FIELDS):
            mask = (context[..., -1:] > 0) & (context[..., 24 + modality : 25 + modality] > 0)
            mask = mask & (context[..., 12 + fields.start : 12 + fields.stop] > 0)
            values = (
                mask.to(context.dtype)
                if arm == "LBP-Mask"
                else context[..., fields].masked_fill(~mask, 0)
            )
            projected.append(module.projections[modality](values))
        norms, changed = [], []
        for joint, (left, right) in zip(joints, LBP_PAIRS):
            right_values = projected[right]
            shifted = _next_joint_projection(right_values, joint)
            different = (shifted != right_values).any(dim=-1) & joint
            changed.append(int(different.any(1).sum()) if arm == "LBP-Shift" else 0)
            if arm == "LBP-Shift":
                right_values = shifted
            terms = (
                (projected[left] + right_values) / 2
                if arm == "LBP-Add"
                else projected[left] * right_values
            )
            pooled = terms.masked_fill(~joint.unsqueeze(-1), 0).sum(1) / joint.sum(
                1, keepdim=True
            ).clamp_min(1)
            norms.append(float(_activation_summary(pooled)))
        return dict(
            pair_order=["M-T", "M-L", "T-L"],
            counts_0_1_2plus=torch.stack(
                [(counts == 0).sum(0), (counts == 1).sum(0), (counts >= 2).sum(0)], dim=1
            ).tolist(),
            covered_rows=int((counts > 0).any(1).sum()),
            all_pairs_missing_rate=float((counts == 0).all(1).float().mean()),
            shift_changed_rows=changed,
            shift_changed_rate=[count / len(context) for count in changed],
            mean_pair_norm=norms,
        )
    if arm.startswith("NODE"):
        from src.service.modeling.prior_node import _sparsemax

        support = (_sparsemax(module.selection_logits) > 0).sum(-1)
        if arm == "NODE-Stump":
            support = support.reshape(-1, 1)
        summary = dict(history_rows=int(exists.sum()), selector_support=support.tolist())
        probabilities = module._leaf_probabilities(hidden[exists])
        if not len(probabilities):
            return summary
        leaf_count = probabilities.shape[-1]
        depth = leaf_count.bit_length() - 1
        indices = torch.arange(leaf_count, device=hidden.device)
        bits = (indices[:, None] >> torch.arange(depth - 1, -1, -1, device=hidden.device)) & 1
        right = probabilities @ bits.to(probabilities.dtype)
        mean_prob = probabilities.mean(0)
        entropy = -torch.special.xlogy(mean_prob, mean_prob).sum(-1)
        hard = torch.nn.functional.one_hot(probabilities.argmax(-1), leaf_count).sum(0)
        return dict(
            **summary,
            mean_right_probability=right.mean(0).tolist(),
            right_probability_std=right.std(0, correction=0).tolist(),
            saturated_fraction=((right <= 0.01) | (right >= 0.99)).float().mean(0).tolist(),
            mean_leaf_probability=mean_prob.tolist(),
            argmax_leaf_counts=hard.tolist(),
            effective_leaf_count=entropy.exp().tolist(),
            leaf_output_dispersion=module.leaf_values.std(1, correction=0).norm(dim=-1).tolist(),
        )
    return {}


@torch.no_grad()
def _fit_diagnostics(model, fit, device) -> dict:
    model.eval()
    context = torch.as_tensor(fit["context"], device=device)
    identity = fit["identity"]
    groups = []
    if model.arm.startswith("NODE"):
        # A modality is present if any field was usable anywhere in the history.
        patterns = sum(
            mask.any(1).int() * bit for mask, bit in zip(_lbp_support(context), (4, 2, 1))
        )
        identity = identity.assign(history_availability=patterns.tolist())
        dimensions = ["case_id", "canonical_service_id", "history_availability"]
    else:
        dimensions = ["case_id", "canonical_service_id"]
    for key, positions in identity.groupby(dimensions, sort=True).indices.items():
        group = context[positions]
        _, hidden = model.recurrent(group)
        head = model.output(hidden[-1])
        delta = model.correction(group, hidden[-1])
        groups.append(
            dict(
                zip(dimensions, key),
                rows=len(group),
                mean_base_head_norm=float(_activation_summary(head)),
                mean_correction_norm=float(_activation_summary(delta)),
                family=_family_summary(model.correction, model.arm, group, hidden[-1]),
            )
        )
        if "history_availability" in groups[-1]:
            groups[-1]["history_availability"] = int(groups[-1]["history_availability"])
    return dict(scope="normal_fit_final_checkpoint", groups=groups)


def _fit(model, fit: dict, settings: dict, expected_pairing: dict) -> tuple[list[dict], dict]:
    device = torch.device(settings["device"])
    generator = paired_order_generator(settings["seed"], device)
    initial = prior_four_initial_sha256(model)
    if initial != expected_pairing["initial_backbone_sha256"]:
        raise ValueError("Initial backbone does not match the historical run")
    parameters = tuple(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    tensors = {name: torch.as_tensor(fit[name], device=device) for name in TENSOR_NAMES}
    ids = fit["ids"]
    activations = {}
    if model.arm.startswith("LBP") and not any(
        joint.any() for joint in _lbp_joints(tensors["context"])
    ):
        raise ValueError("LBP is not testable: no valid modality pair in any Normal fit history")

    def capture_correction(module, args, output):
        activations["mean_correction_norm"] = _activation_summary(output)
        activations["family"] = _family_summary(module, model.arm, *args)

    correction_hook = model.correction.register_forward_hook(capture_correction)
    head_hook = model.output.register_forward_hook(
        lambda _module, _args, output: activations.update(
            mean_base_head_norm=_activation_summary(output)
        )
    )
    history = []
    started = time.perf_counter()
    try:
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            order = torch.randperm(len(ids), device=device, generator=generator)
            ordered_ids = [ids[index] for index in order.tolist()]
            order_hash = content_hash({"ids": ordered_ids})
            if order_hash != expected_pairing["ordered_fit_ids_sha256"][epoch - 1]:
                raise ValueError(f"Fit shuffle differs from the historical run at epoch {epoch}")
            batches = []
            for start in range(0, len(ids), settings["batch_size"]):
                selected = order[start : start + settings["batch_size"]]
                batch = {name: value[selected] for name, value in tensors.items()}
                activations.clear()
                prediction, logits = model(
                    batch["context"], batch["prior_logits"], correction_mode="full"
                )
                score, value, availability = temporal_loss(
                    prediction, logits, batch["values"], batch["observed"], batch["availability"]
                )
                loss = score.mean()
                if not torch.isfinite(loss):
                    raise ValueError(
                        f"Nonfinite training loss at epoch {epoch}, batch {len(batches) + 1}"
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    parameters, settings["gradient_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                grad_norm = float(norm)
                mean_loss = float(loss.detach())
                record = dict(
                    rows=len(selected),
                    no_history_rows=int((batch["context"][..., -1] == 0).all(1).sum()),
                    mean_loss=mean_loss,
                    mean_value_loss=float(value.detach().mean()),
                    mean_availability_loss=float(availability.detach().mean()),
                    grad_norm=grad_norm,
                    clipped=grad_norm > settings["gradient_clip"],
                    mean_correction_norm=float(activations["mean_correction_norm"]),
                    mean_base_head_norm=float(activations["mean_base_head_norm"]),
                )
                record["family"] = activations["family"]
                batches.append(record)
            history.append(
                dict(
                    epoch=epoch,
                    initial_backbone_sha256=initial,
                    ordered_fit_ids_sha256=order_hash,
                    mean_loss=_mean_loss(batches, len(ids)),
                    clip_rate=sum(row["clipped"] for row in batches) / len(batches),
                    elapsed_seconds=time.perf_counter() - started,
                    batches=batches,
                )
            )
            LOGGER.info(
                "Trio %s/%s epoch %d loss=%.6f",
                model.arm,
                model.seed,
                epoch,
                history[-1]["mean_loss"],
            )
    finally:
        correction_hook.remove()
        head_hook.remove()
    return history, _pairing(history, str(device))


def _mean_loss(batches: list[dict], count: int) -> float:
    return math.fsum(batch["mean_loss"] * batch["rows"] for batch in batches) / count


def _pairing(history: list[dict], device: str) -> dict:
    return dict(
        initial_backbone_sha256=history[0]["initial_backbone_sha256"],
        ordered_fit_ids_sha256=[row["ordered_fit_ids_sha256"] for row in history],
        device=device,
        dtype="torch.float32",
    )


def _scope_artifacts(config: dict, fit: dict, prepared) -> dict:
    return {
        "config.json": config,
        "fit_ids.json": fit["ids"],
        "calibration_ids.json": sorted(prepared.lists.calibration),
        "context_sample_ids.json": fit["history_ids"],
        "feature_order.json": fit["feature_order"],
        "availability_prior.json": fit["availability_prior"],
    }


def _artifact(root: Path, name: str) -> dict:
    relative = f"run/{name}"
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked training artifact: {name}")
    return dict(path=relative, sha256=file_digest(path), bytes=path.stat().st_size)


def _rename_noreplace(staging: Path, output: Path) -> None:
    rename_noreplace = ctypes.CDLL(None, use_errno=True).renameat2
    rename_noreplace.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    rename_noreplace.restype = ctypes.c_int
    at_fdcwd, rename_noreplace_flag = -100, 1
    if (
        rename_noreplace(
            at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(output), rename_noreplace_flag
        )
        != 0
    ):
        error = ctypes.get_errno()
        if error == errno.ENOTEMPTY:
            error = errno.EEXIST
        raise OSError(error, os.strerror(error), str(output))


def _publish_directory(staging: Path, output: Path) -> None:
    if sys.platform == "win32":
        staging.rename(output)
        return
    if sys.platform != "linux":
        raise OSError("Atomic publication is only supported on Linux and Windows")
    try:
        _rename_noreplace(staging, output)
    except OSError as exc:
        if exc.errno not in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
            raise
        # NFS lacks RENAME_NOREPLACE. Only replace the empty reservation created by this writer.
        output.mkdir(mode=0o700)
        staging.rename(output)


def train_one(
    prepared,
    inputs: dict,
    prior: dict,
    output,
    arm: str,
    seed: int,
    *,
    expected_pairing: dict,
    source_binding: dict,
    device: str | None = None,
) -> Path:
    """Train one new arm and publish only after the same validation used by the reader."""
    if os.path.lexists(output):
        raise FileExistsError(output)
    config = _config(arm, seed, expected_pairing, device)
    fit = _fit_inputs(prepared, inputs, prior)
    source = _source(prepared, fit, source_binding)
    identity = _bound_identity(source["source_binding"])
    protected = [Path(path) for path in identity.get("protected_inputs", [])]
    output = _protect_output(Path(output), protected)
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("Trio training requires the historical default float32 dtype")
    device = torch.device(config["training"]["device"])
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.pending-", dir=output.parent))
    try:
        set_seed(seed)
        model = TrioPredictor(arm, seed).to(device)
        provenance = dict(
            source=source,
            runtime=_runtime(device),
            git_revision=_git_revision(),
            git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
            code_sha256=_code_hashes(model),
        )
        _verify_runtime(provenance["runtime"], source["source_binding"], expected_pairing)
        history, pairing = _fit(model, fit, config["training"], expected_pairing)
        run = staging / "run"
        run.mkdir()
        artifacts = _scope_artifacts(config, fit, prepared)
        artifacts.update(
            {
                PROVENANCE: provenance,
                HISTORY: history,
                DIAGNOSTICS: _fit_diagnostics(model, fit, device),
            }
        )
        for name, value in artifacts.items():
            _write_json(run / name, value)
        bindings = {name: _artifact(staging, name)["sha256"] for name in artifacts}
        torch.save(
            dict(
                model_state={
                    name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                },
                config=config,
                fit_ids=fit["ids"],
                availability_prior=prior,
                architecture_metadata=_model_metadata(model),
                artifact_sha256=bindings,
            ),
            run / CHECKPOINT,
        )
        status = dict(status="success", run_id=output.name)
        _write_json(staging / "status.json", status)
        _write_json(
            staging / "manifest.json",
            dict(
                **status,
                stage=STAGE,
                schema_version=SCHEMA,
                pairing=pairing,
                config_sha256=bindings["config.json"],
                provenance=provenance,
                artifacts={name: _artifact(staging, name) for name in (*artifacts, CHECKPOINT)},
            ),
        )
        _read_train_run(staging, output.name, config, prepared, fit, source, expected_pairing)
        _publish_directory(staging, output)
    except Exception as exc:
        LOGGER.exception("Trio %s/%s failed; staging retained at %s", arm, seed, staging)
        try:
            _write_json(
                staging / "status.json", dict(status="failed", run_id=output.name, reason=str(exc))
            )
        except OSError:
            LOGGER.exception("Could not record failed trio status at %s", staging)
        raise
    return output


def _validate_history(history: list[dict], config: dict, fit: dict, expected_pairing: dict) -> dict:
    settings = config["training"]
    if [row["epoch"] for row in history] != list(range(1, settings["epochs"] + 1)):
        raise ValueError("Training history does not contain the frozen epochs")
    pairing = _pairing(history, settings["device"])
    if any(pairing[key] != expected_pairing[key] for key in pairing) or any(
        row["initial_backbone_sha256"] != pairing["initial_backbone_sha256"] for row in history
    ):
        raise ValueError("Training history does not match historical pairing")
    count = len(fit["ids"])
    no_history = sum(not history_ids for history_ids in fit["history_ids"].values())
    sizes = [
        min(settings["batch_size"], count - start)
        for start in range(0, count, settings["batch_size"])
    ]
    batch_stats = (
        "mean_loss",
        "mean_value_loss",
        "mean_availability_loss",
        "grad_norm",
        "mean_correction_norm",
        "mean_base_head_norm",
    )
    for row in history:
        batches = row["batches"]
        if [batch["rows"] for batch in batches] != sizes or sum(
            batch["no_history_rows"] for batch in batches
        ) != no_history:
            raise ValueError(f"Invalid fit coverage at epoch {row['epoch']}")
        for batch in batches:
            if (
                not 0 <= batch["no_history_rows"] <= batch["rows"]
                or not all(math.isfinite(batch[key]) and batch[key] >= 0 for key in batch_stats)
                or batch["clipped"] is not (batch["grad_norm"] > settings["gradient_clip"])
            ):
                raise ValueError(f"Invalid batch statistics at epoch {row['epoch']}")
        if (
            row["mean_loss"] != _mean_loss(batches, count)
            or row["clip_rate"] != sum(batch["clipped"] for batch in batches) / len(batches)
            or not math.isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] < 0
        ):
            raise ValueError(f"Invalid epoch statistics at epoch {row['epoch']}")
    return pairing


def _verify_runtime(runtime, source_binding, expected_pairing):
    if (
        runtime.get("device") != expected_pairing["device"]
        or runtime.get("default_dtype") != "torch.float32"
    ):
        raise ValueError("Training device or dtype does not match historical pairing")
    for key, expected in _bound_identity(source_binding).get("runtime", {}).items():
        if runtime.get("cuda_device" if key == "gpu_name" else key) != expected:
            raise ValueError(f"Training runtime differs from the verified source: {key}")


def _read_train_run(root, run_id, config, prepared, fit, source, expected_pairing):
    manifest = _json(root / "manifest.json")
    status = dict(status="success", run_id=run_id)
    if (
        _json(root / "status.json") != status
        or any(manifest.get(key) != value for key, value in status.items())
        or manifest.get("stage") != STAGE
        or manifest.get("schema_version") != SCHEMA
        or (root / "run").is_symlink()
    ):
        raise ValueError(f"Not a successfully published trio training run: {root}")
    artifacts = _scope_artifacts(config, fit, prepared)
    names = {*artifacts, PROVENANCE, HISTORY, DIAGNOSTICS, CHECKPOINT}
    if set(manifest["artifacts"]) != names:
        raise ValueError("Unexpected or missing trio training artifacts")
    for name, record in manifest["artifacts"].items():
        if record != _artifact(root, name):
            raise ValueError(f"Training artifact integrity mismatch: {name}")
    for name, expected in artifacts.items():
        if _json(root / "run" / name) != expected:
            raise ValueError(f"Training artifact differs from the frozen protocol: {name}")
    provenance = _json(root / "run" / PROVENANCE)
    if provenance != manifest["provenance"] or provenance["source"] != source:
        raise ValueError("Training source provenance differs from the locked protocol")
    _verify_runtime(provenance["runtime"], source["source_binding"], expected_pairing)
    diagnostics = _json(root / "run" / DIAGNOSTICS)
    if diagnostics["scope"] != "normal_fit_final_checkpoint" or sum(
        group["rows"] for group in diagnostics["groups"]
    ) != len(fit["ids"]):
        raise ValueError("Fit diagnostics do not cover the exact Normal-fit scope")
    history = _json(root / "run" / HISTORY)
    pairing = _validate_history(history, config, fit, expected_pairing)
    if manifest.get("pairing") != pairing:
        raise ValueError("Manifest pairing differs from training history")
    checksums = {name: manifest["artifacts"][name]["sha256"] for name in names - {CHECKPOINT}}
    if manifest.get("config_sha256") != checksums["config.json"]:
        raise ValueError("Manifest config digest differs from the config artifact")
    payload = torch.load(root / "run" / CHECKPOINT, weights_only=True, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["training"]["seed"])
        model = TrioPredictor(config["arm"], config["training"]["seed"])
    if (
        payload["config"] != config
        or payload["fit_ids"] != fit["ids"]
        or payload["availability_prior"] != fit["availability_prior"]
        or payload["architecture_metadata"] != _model_metadata(model)
        or payload["artifact_sha256"] != checksums
        or provenance["code_sha256"] != _code_hashes(model)
        or prior_four_initial_sha256(model) != pairing["initial_backbone_sha256"]
    ):
        raise ValueError("Checkpoint, initialization or code differs from the bound training run")
    state = payload["model_state"]
    expected_state = model.state_dict()
    if set(state) != set(expected_state) or any(
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != expected_state[name].shape
        or tensor.dtype != expected_state[name].dtype
        or (
            tensor.is_floating_point()
            and (tensor.dtype != torch.float32 or not torch.isfinite(tensor).all())
        )
        for name, tensor in state.items()
    ):
        raise ValueError("Checkpoint state does not match finite float32 trio parameters")
    if any(
        not torch.equal(state[name], buffer)
        for name, buffer in model.named_buffers()
        if name in state
    ):
        raise ValueError("Checkpoint changed a fixed model buffer")
    return payload, manifest["artifacts"][CHECKPOINT]["sha256"], pairing


def read_train_run(
    root,
    arm: str,
    seed: int,
    prepared,
    inputs: dict,
    prior: dict,
    *,
    expected_pairing: dict,
    source_binding: dict,
) -> tuple[dict, str, dict]:
    """Return the validated checkpoint, its SHA-256 and actual historical pairing."""
    root = Path(root).resolve()
    config = _config(arm, seed, expected_pairing)
    fit = _fit_inputs(prepared, inputs, prior)
    return _read_train_run(
        root,
        root.name,
        config,
        prepared,
        fit,
        _source(prepared, fit, source_binding),
        expected_pairing,
    )
