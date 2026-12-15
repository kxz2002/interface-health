"""Isolated A-Temporal summaries and train/off inference model."""

from __future__ import annotations

from itertools import combinations

import torch
from torch import nn

CONTEXT_WINDOWS = 4
CONTEXT_WIDTH = 28
VALUE_WIDTH = 12
SUMMARY_WIDTH = 32
HIDDEN_WIDTH = 32
BRANCH_WIDTH = 16
SUMMARY_MODES = ("temporal", "unordered", "no_delta")


def _check_context(context: torch.Tensor) -> None:
    if context.ndim != 3 or context.shape[1:] != (CONTEXT_WINDOWS, CONTEXT_WIDTH):
        raise ValueError("A-Temporal expects a [batch, 4, 28] context")


def _last_values(values: torch.Tensor, valid: torch.Tensor, availability: torch.Tensor):
    latest = torch.zeros_like(values[:, 0])
    previous = torch.zeros_like(latest)
    latest_valid = torch.zeros_like(valid[:, 0])
    previous_valid = torch.zeros_like(latest_valid)
    latest_availability = torch.zeros_like(availability[:, 0])
    for position in range(CONTEXT_WINDOWS):
        current_valid = valid[:, position]
        previous = torch.where(current_valid, latest, previous)
        previous_valid = torch.where(current_valid, latest_valid, previous_valid)
        latest = torch.where(current_valid, values[:, position], latest)
        latest_valid = latest_valid | current_valid
        row_valid = current_valid.any(dim=1)
        latest_availability = torch.where(
            row_valid[:, None], availability[:, position], latest_availability
        )
    return latest, previous, latest_valid, previous_valid, latest_availability


def temporal_summary(context: torch.Tensor, mode: str = "temporal") -> torch.Tensor:
    """Build the frozen 32-dimensional causal or permutation-invariant summary."""
    _check_context(context)
    if mode not in SUMMARY_MODES:
        raise ValueError(f"Unsupported A-Temporal summary mode: {mode}")
    values = context[..., :VALUE_WIDTH]
    observed = context[..., 12:24].bool()
    exists = context[..., 27:28].bool()
    valid = observed & exists
    latest, previous, latest_valid, previous_valid, latest_availability = _last_values(
        values, valid, context[..., 24:27]
    )
    delta_valid = latest_valid & previous_valid
    delta = (latest - previous).masked_fill(~delta_valid, 0)
    history_exists = exists.any(dim=1).to(context.dtype).squeeze(-1)
    row_ratio = exists.to(context.dtype).mean(dim=1).squeeze(-1)
    adjacent_ratio = (exists[:, 1:] & exists[:, :-1]).to(context.dtype).mean(dim=1).squeeze(-1)
    recent_ratio = latest_valid.to(context.dtype).mean(dim=1)
    delta_ratio = delta_valid.to(context.dtype).mean(dim=1)
    ratios = torch.cat(
        [part[:, None] for part in (row_ratio, adjacent_ratio, recent_ratio, delta_ratio)], dim=1
    )
    if mode == "unordered":
        weights = valid.to(context.dtype)
        count = weights.sum(dim=1).clamp_min(1)
        mean = (values * weights).sum(dim=1) / count
        variance = (((values - mean[:, None]) * weights) ** 2).sum(dim=1) / count
        availability = (context[..., 24:27] * exists.to(context.dtype)).sum(dim=1)
        availability = availability / exists.to(context.dtype).sum(dim=1).clamp_min(1)
        unordered_ratios = torch.cat(
            [
                valid.any(dim=2).to(context.dtype).mean(dim=1)[:, None],
                exists.to(context.dtype).mean(dim=1),
                valid.any(dim=1).to(context.dtype).mean(dim=1)[:, None],
                valid.to(context.dtype).mean(dim=(1, 2))[:, None],
            ],
            dim=1,
        )
        return torch.cat(
            [mean, variance, availability, history_exists[:, None], unordered_ratios], dim=1
        )
    if mode == "no_delta":
        delta = torch.zeros_like(delta)
        delta_ratio = torch.zeros_like(delta_ratio)
        ratios = torch.cat(
            [part[:, None] for part in (row_ratio, adjacent_ratio, recent_ratio, delta_ratio)],
            dim=1,
        )
    return torch.cat([latest, delta, latest_availability, history_exists[:, None], ratios], dim=1)


def temporal_summary_numpy(context, mode: str = "temporal"):
    tensor = torch.as_tensor(context, dtype=torch.float32)
    return temporal_summary(tensor, mode).detach().cpu().numpy()


class _TemporalCorrection(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        if mode not in SUMMARY_MODES:
            raise ValueError(f"Unsupported A-Temporal correction mode: {mode}")
        self.mode = mode
        self.projection = nn.Sequential(nn.Linear(SUMMARY_WIDTH, BRANCH_WIDTH), nn.GELU())
        self.value_head = nn.Linear(BRANCH_WIDTH, VALUE_WIDTH)
        self.availability_head = nn.Linear(BRANCH_WIDTH, 3)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)
        nn.init.zeros_(self.availability_head.weight)
        nn.init.zeros_(self.availability_head.bias)

    def forward(self, context: torch.Tensor):
        summary = temporal_summary(context, self.mode)
        hidden = self.projection(summary)
        correction = torch.cat([self.value_head(hidden), self.availability_head(hidden)], dim=1)
        return correction * summary[:, 27:28]


class ATemporalPredictor(nn.Module):
    """Standalone T-branch model; shared prior-off factories remain untouched."""

    architecture = "a_temporal_v1"

    def __init__(self, mode: str = "temporal", hidden_dim: int = HIDDEN_WIDTH):
        super().__init__()
        if hidden_dim != HIDDEN_WIDTH:
            raise ValueError("A-Temporal fixes the backbone hidden width at 32")
        if mode not in SUMMARY_MODES:
            raise ValueError(f"Unsupported A-Temporal mode: {mode}")
        self.mode = mode
        self.recurrent = nn.GRU(CONTEXT_WIDTH, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 15)
        self.correction = _TemporalCorrection(mode)

    def backbone(self, context: torch.Tensor, prior_logits: torch.Tensor | None = None):
        _check_context(context)
        _, hidden = self.recurrent(context)
        result = self.output(hidden[-1])
        values, logits = result[:, :12], result[:, 12:]
        if prior_logits is not None:
            if prior_logits.shape != logits.shape:
                raise ValueError("A-Temporal prior logits must match [batch, 3]")
            logits = logits + prior_logits
        return values, logits

    def forward(
        self,
        context: torch.Tensor,
        prior_logits: torch.Tensor | None = None,
        inference: str = "full",
    ):
        if inference not in {"full", "off"}:
            raise ValueError("A-Temporal inference must be full or off")
        values, logits = self.backbone(context, prior_logits)
        if inference == "full":
            correction = self.correction(context)
            values = values + correction[:, :12]
            logits = logits + correction[:, 12:]
        return values, logits

    def metadata(self) -> dict:
        return {
            "architecture": self.architecture,
            "summary_mode": self.mode,
            "context_shape": [CONTEXT_WINDOWS, CONTEXT_WIDTH],
            "summary_width": SUMMARY_WIDTH,
            "branch_width": BRANCH_WIDTH,
            "hidden_dim": HIDDEN_WIDTH,
            "parameter_count": sum(parameter.numel() for parameter in self.parameters()),
            "correction_heads_zero_initialized": True,
        }


def permutation_indices():
    return tuple(tuple(index) for index in __import__("itertools").permutations(range(4)))
