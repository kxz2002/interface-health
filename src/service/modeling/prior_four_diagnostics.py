"""Read-only mechanism checks for the four independent GRU corrections."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .prior_four_ab import CrossStitchCorrection, KalmanCorrection
from .prior_four_cd import CrossModalCorrection, LatticeCorrection
from .temporal import _fit_indices, temporal_loss

MODALITIES = (slice(0, 3), slice(3, 8), slice(8, 12))
RESOURCE = ("cpu_cores", "memory_usage_ratio", "process_count")
TRAJECTORY_COLUMNS = (
    "sample_id",
    "field_index",
    "case_id",
    "canonical_service_id",
    "window_start_ms",
    "label",
    "previous_ids",
    "actual_history",
    "update_weights",
    "filtered_state",
    "filtered_variance",
    "predicted",
    "actual",
)


def _tensor(inputs, name, indices, device):
    return torch.as_tensor(inputs[name][indices], device=device)


@torch.inference_mode(False)
def cross_stitch(model, inputs, fit):
    selected = fit[:128]
    device = next(model.parameters()).device
    context, prior, values, observed, availability = (
        _tensor(inputs, name, selected, device)
        for name in ("context", "prior_logits", "values", "observed", "availability")
    )
    recurrent = model.recurrent
    previous_mode = recurrent.training
    # cuDNN saves GRU intermediates for backward only in training mode. This
    # single-layer GRU has no dropout, so the temporary mode preserves its output.
    recurrent.train()
    try:
        with torch.enable_grad():
            _, numeric, present = temporal_loss(
                *model(context, prior), values, observed, availability
            )
            params = tuple(recurrent.parameters())
            gradients = [
                torch.cat(
                    [
                        value.reshape(-1)
                        for value in torch.autograd.grad(loss.mean(), params, retain_graph=i == 0)
                    ]
                )
                for i, loss in enumerate((numeric, present))
            ]
    finally:
        recurrent.train(previous_mode)
    norms = [float(g.norm()) for g in gradients]
    cosine = float(torch.nn.functional.cosine_similarity(*gradients, dim=0)) if all(norms) else None
    result = dict(
        fit_ids=[inputs["ids"][i] for i in selected],
        value_loss=float(numeric.mean().detach()),
        availability_loss=float(present.mean().detach()),
        shared_gru_gradient_norms=norms,
        shared_gru_gradient_cosine=cosine,
    )
    if isinstance(getattr(model, "correction", None), CrossStitchCorrection):
        result["exchange_coefficients"] = (
            model.correction.exchange_coefficients().detach().cpu().tolist()
        )
    return result


@torch.no_grad()
def kalman(model, inputs, fit, selected, labels, score_rows, q99):
    device = next(model.parameters()).device
    module = model.correction
    fit_context = inputs["context"][fit]
    # Normal load steps use the observed execution-count change, never the anomaly score.
    # Its field is 3; the resource block occupies fields 0 through 2.
    observed = np.all(fit_context[:, -2:, 15] > 0, axis=1) & np.all(
        fit_context[:, -2:, -1] > 0, axis=1
    )
    fit_steps = np.abs(fit_context[observed, -1, 3] - fit_context[observed, -2, 3])
    bound = float(np.quantile(fit_steps, 0.9)) if len(fit_steps) else None
    ids = [inputs["ids"][i] for i in selected]
    targets = labels.loc[ids]
    traces = []
    for start in range(0, len(selected), 256):
        sl = slice(start, start + 256)
        batch = selected[sl]
        context = _tensor(inputs, "context", batch, device)
        state = module.filter_history(context)
        prediction, _ = model(context, _tensor(inputs, "prior_logits", batch, device))
        traces.extend(
            zip(
                state.state.cpu().numpy(),
                state.variance.cpu().numpy(),
                state.innovation_weight.cpu().numpy(),
                state.updated.cpu().numpy(),
                prediction.cpu().numpy(),
            )
        )
    rows = []
    normal_steps = []
    scope_updates = np.zeros(12, dtype=int)
    scope_clipped = np.zeros(12, dtype=int)
    for offset, (index, sid) in enumerate(zip(selected, ids)):
        state, variance, weight, updated, predicted = traces[offset]
        scope_updates += updated.sum(axis=0)
        scope_clipped += (updated & (weight < 1.0)).sum(axis=0)
        item = targets.iloc[offset]
        context = inputs["context"][index]
        if (
            bound is not None
            and item.label_source == "normal_run_reference"
            and sid in score_rows.index
            and np.all(context[-2:, 15] > 0)
            and np.all(context[-2:, -1] > 0)
            and abs(float(context[-1, 3] - context[-2, 3])) > bound
        ):
            normal_steps.append(sid)
        for field in range(12):
            seen = (context[:, -1] > 0) & (context[:, field + 12] > 0)
            if not seen.any() and not inputs["observed"][index, field]:
                continue
            rows.append(
                dict(
                    sample_id=sid,
                    field_index=field,
                    case_id=item.case_id,
                    canonical_service_id=item.canonical_service_id,
                    window_start_ms=int(item.window_start_ms),
                    label=int(item.label),
                    previous_ids=inputs["history_ids"][sid],
                    actual_history=[
                        float(value) if valid else None
                        for value, valid in zip(context[:, field], seen)
                    ],
                    update_weights=[
                        float(value) if valid else None
                        for value, valid in zip(weight[:, field], updated[:, field])
                    ],
                    filtered_state=float(state[field]) if seen.any() else None,
                    filtered_variance=float(variance[field]) if seen.any() else None,
                    predicted=float(predicted[field]),
                    actual=(
                        float(inputs["values"][index, field])
                        if inputs["observed"][index, field]
                        else None
                    ),
                )
            )
    return dict(
        updates=scope_updates.tolist(),
        clipped=scope_clipped.tolist(),
        clipped_fraction=(
            float(scope_clipped.sum() / scope_updates.sum()) if scope_updates.sum() else None
        ),
        normal_step_fit_q90=bound,
        normal_step_rows=len(normal_steps),
        normal_step_fpr=(
            float(score_rows.loc[normal_steps, "score"].gt(q99).mean()) if normal_steps else None
        ),
    ), pd.DataFrame.from_records(rows, columns=TRAJECTORY_COLUMNS)


def _matched_donors(inputs, selected, splits):
    groups = {}
    for index in selected:
        sid = inputs["ids"][index]
        row = inputs["identity"].iloc[index]
        pattern = (inputs["context"][index, :, 12:] > 0).tobytes()
        groups.setdefault((row.canonical_service_id, splits.at[sid], pattern), []).append(index)
    donors = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        history = {
            i: set(inputs["history_ids"][inputs["ids"][i]]) | {inputs["ids"][i]} for i in group
        }
        for pos, index in enumerate(group):
            # Prefer a distant row, but consider every other row in the group.
            midpoint = len(group) // 2
            for offset in range(len(group) - 1):
                shift = 1 + (midpoint - 1 + offset) % (len(group) - 1)
                donor = group[(pos + shift) % len(group)]
                if history[index].isdisjoint(history[donor]):
                    donors[index] = donor
                    break
    return donors


@torch.no_grad()
def cross_modal(model, inputs, selected, splits, labels):
    device = next(model.parameters()).device
    module = model.correction
    donors = _matched_donors(inputs, selected, splits)
    reports = []
    for target, fields in enumerate(MODALITIES):
        perturbation_max = dict(values=0.0, masks=0.0, availability=0.0)
        changes = {"all": [], "normal": []}
        source_rows = 0
        for start in range(0, len(selected), 256):
            batch = selected[start : start + 256]
            context = _tensor(inputs, "context", batch, device)
            hidden = context.new_empty(0)
            base = module(context, hidden)[0][:, fields]
            diagnostic = module.diagnostics(context)
            source_rows += int(diagnostic["has_source"][:, target].sum())
            target_mask = slice(fields.start + 12, fields.stop + 12)
            for key, columns in (
                ("values", fields),
                ("masks", target_mask),
                ("availability", 24 + target),
            ):
                perturbed = context.clone()
                original = context[..., columns]
                perturbed[..., columns] = original + 7 if key == "values" else 1 - original
                changed = module(perturbed, hidden)[0][:, fields]
                difference = float((base - changed).abs().max())
                if not np.isfinite(difference):
                    raise ValueError("Nonfinite cross-modal target perturbation")
                perturbation_max[key] = max(perturbation_max[key], difference)
            others = [source for source in range(len(MODALITIES)) if source != target]
            can_swap = diagnostic["source_mask"][:, target, :, others].any((1, 2)).tolist()
            positions = [
                pos for pos, index in enumerate(batch) if can_swap[pos] and index in donors
            ]
            if not positions:
                continue
            source = _tensor(inputs, "context", [donors[batch[pos]] for pos in positions], device)
            mixed = context[positions].clone()
            for other, other_fields in enumerate(MODALITIES):
                if other != target:
                    mixed[..., other_fields] = source[..., other_fields]
            mismatch = module(mixed, hidden)[0][:, fields]
            change = (mismatch - base[positions]).abs().mean(dim=-1).tolist()
            if not np.isfinite(change).all():
                raise ValueError("Nonfinite cross-modal donor perturbation")
            changes["all"].extend(change)
            changes["normal"].extend(
                value
                for value, pos in zip(change, positions)
                if labels.at[inputs["ids"][batch[pos]], "label_source"] == "normal_run_reference"
            )
        isolation_max = max(perturbation_max.values())
        if module.isolate_target and isolation_max > 1e-7:
            raise ValueError("Isolated cross-modal branch changed under target perturbation")
        reports.append(
            dict(
                target=target,
                source_rows=source_rows,
                rows=len(selected),
                perturbation_max_abs=isolation_max,
                perturbation_by_input=perturbation_max,
                matched=len(changes["all"]),
                matched_normal=len(changes["normal"]),
                mean_absolute_adjustment_change={
                    key: float(np.mean(values)) if values else None
                    for key, values in changes.items()
                },
            )
        )
    return reports


def _direction(frame):
    report = {}
    for service, service_frame in frame.groupby("service"):
        groups = service_frame.copy()
        groups["background"] = pd.cut(
            groups.prior_resource,
            [
                -np.inf,
                *sorted(set(groups.prior_resource.quantile([0.25, 0.5, 0.75]).tolist())),
                np.inf,
            ],
            labels=False,
        )
        result = {}
        for band, part in groups.groupby("background"):
            rho = None
            if (
                len(part) >= 3
                and part.prior_count.nunique() > 1
                and part.next_resource.nunique() > 1
            ):
                value = spearmanr(part.prior_count, part.next_resource).statistic
                rho = float(value) if np.isfinite(value) else None
            result[str(band)] = dict(rows=len(part), spearman=rho)
        report[str(service)] = result
    return report


@torch.no_grad()
def lattice(model, inputs, fit):
    device = next(model.parameters()).device
    module = model.correction
    source = module.diagnostics(_tensor(inputs, "context", fit, device))
    valid = source["pair_valid"].cpu().numpy()
    grid = source["grid_coordinates"].cpu().numpy()
    coordinates = source["asinh_coordinates"].cpu().numpy()
    fit_valid = valid & inputs["observed"][fit, : len(RESOURCE)]
    identity = inputs["identity"].iloc[fit].reset_index(drop=True)
    reports = {}
    for field, name in enumerate(RESOURCE):
        mask = fit_valid[:, field]
        data = pd.DataFrame(
            dict(
                service=identity.canonical_service_id,
                case=identity.case_id,
                prior_count=coordinates[:, field, 0],
                prior_resource=coordinates[:, field, 1],
                next_resource=inputs["values"][fit, field],
            )
        )[mask]
        coords = grid[valid[:, field], field]
        reports[name] = dict(
            pair_rows=int(valid[:, field].sum()),
            rows=len(fit),
            saturation_fraction=(
                (np.mean((coords <= 0.01) | (coords >= 0.99), axis=0).tolist())
                if len(coords)
                else None
            ),
            normal_fit=_direction(data),
            leave_one_fit_case={
                str(case): _direction(data[data.case.ne(case)])
                for case in identity.case_id.unique()
            },
        )
    report = dict(fields=reports, min_count_step=float(torch.diff(module.vertices, dim=1).min()))
    if not np.isfinite(report["min_count_step"]):
        raise ValueError("Nonfinite lattice count step")
    if module.monotone and report["min_count_step"] < -1e-7:
        raise ValueError("Constrained checkpoint violates lattice monotonicity")
    return report


def _score_union(main_scores, local_scores):
    scopes = [
        frame.set_index("sample_id", verify_integrity=True)[["score"]]
        for frame in (main_scores, local_scores)
        if frame is not None
    ]
    scores = pd.concat(scopes)
    if not np.isfinite(scores.score.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite diagnostic scores")
    conflicts = scores.loc[scores.index.duplicated(keep=False), "score"].groupby(level=0).nunique()
    if (conflicts > 1).any():
        raise ValueError(f"Conflicting diagnostic scores for {conflicts[conflicts > 1].index[0]}")
    return scores.loc[~scores.index.duplicated()]


def diagnose(model, arm, inputs, prepared, main_scores, local_scores, q99):
    fit = _fit_indices(prepared, inputs)
    score_rows = _score_union(main_scores, local_scores)
    lookup = {sid: idx for idx, sid in enumerate(inputs["ids"])}
    selected = np.asarray([lookup[sid] for sid in sorted(score_rows.index)], dtype=int)
    labels = prepared.labels.set_index("sample_id", verify_integrity=True)
    splits = prepared.splits.set_index("sample_id", verify_integrity=True).split
    if (
        not splits.reindex(score_rows.index).eq("test").all()
        or not labels.label.reindex(score_rows.index).isin([0, 1]).all()
    ):
        raise ValueError("Diagnostics require known-label test scores")
    correction = getattr(model, "correction", None)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        if (arm == "A0" and correction is None) or isinstance(correction, CrossStitchCorrection):
            return cross_stitch(model, inputs, fit), None
        if isinstance(correction, KalmanCorrection):
            return kalman(model, inputs, fit, selected, labels, score_rows, q99)
        if isinstance(correction, CrossModalCorrection):
            return cross_modal(model, inputs, selected, splits, labels), None
        if isinstance(correction, LatticeCorrection):
            return lattice(model, inputs, fit), None
        raise ValueError(f"No mechanism diagnostic for {arm}")
    finally:
        for module, was_training in modes:
            module.training = was_training
