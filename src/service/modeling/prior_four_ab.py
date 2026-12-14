import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

VALUE_DIM = 12
LOGIT_DIM = 3
CONTEXT_SHAPE = (4, 28)


def _history_presence(context: Tensor) -> Tensor:
    if context.ndim != 3 or context.shape[1:] != CONTEXT_SHAPE:
        raise ValueError("Prior four corrections require context shaped [batch, 4, 28]")
    return context[..., -1] > 0


def _zero_head(input_dim: int, output_dim: int) -> nn.Linear:
    head = nn.Linear(input_dim, output_dim)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


class CrossStitchCorrection(nn.Module):
    def __init__(self, hidden_dim: int, branch_dim: int, own_weight: float, exchange: bool):
        super().__init__()
        if not 0 < own_weight < 1:
            raise ValueError("Cross-stitch own_weight must be strictly between zero and one")
        self.value_branch = nn.Linear(hidden_dim, branch_dim)
        self.availability_branch = nn.Linear(hidden_dim, branch_dim)
        self.value_head = _zero_head(branch_dim, VALUE_DIM)
        self.availability_head = _zero_head(branch_dim, LOGIT_DIM)
        if exchange:
            own, other = math.log(own_weight), math.log1p(-own_weight)
            logits = self.value_head.weight.new_tensor([[own, other], [other, own]])
            self.exchange_logits = nn.Parameter(logits.expand(branch_dim, 2, 2).clone())
        else:
            identity = self.value_head.weight.new_ones(2).diag()
            self.register_buffer("fixed_exchange", identity.expand(branch_dim, 2, 2).clone())
            self.register_parameter("exchange_logits", None)

    def exchange_coefficients(self) -> Tensor:
        """Return [channel, destination task, source task] coefficients."""
        if self.exchange_logits is None:
            return self.fixed_exchange
        return self.exchange_logits.softmax(dim=-1)

    def forward(self, context: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        has_history = _history_presence(context).any(dim=1, keepdim=True)
        if hidden.shape != (len(context), self.value_branch.in_features):
            raise ValueError("Cross-stitch hidden must be the final GRU state [batch, hidden_dim]")
        branches = torch.stack(
            (F.gelu(self.value_branch(hidden)), F.gelu(self.availability_branch(hidden))),
            dim=-1,
        )
        mixed = torch.einsum("cij,bcj->bci", self.exchange_coefficients(), branches)
        value_delta = self.value_head(F.gelu(mixed[..., 0]))
        logit_delta = self.availability_head(F.gelu(mixed[..., 1]))
        return value_delta.masked_fill(~has_history, 0), logit_delta.masked_fill(~has_history, 0)


class KalmanHistory(NamedTuple):
    state: Tensor
    variance: Tensor
    last_observed: Tensor
    eligible: Tensor
    innovation_weight: Tensor
    updated: Tensor


class KalmanCorrection(nn.Module):
    def __init__(
        self,
        branch_dim: int,
        process_noise: float,
        observation_noise: float,
        initial_variance: float,
        clip_sigma: float,
        epsilon: float,
        robust: bool,
    ):
        super().__init__()
        if not math.isfinite(process_noise) or process_noise < 0:
            raise ValueError("Kalman process_noise must be finite and nonnegative")
        for name, value in (
            ("observation_noise", observation_noise),
            ("initial_variance", initial_variance),
            ("clip_sigma", clip_sigma),
            ("epsilon", epsilon),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Kalman {name} must be finite and positive")
        self.process_noise = process_noise
        self.observation_noise = observation_noise
        self.initial_variance = initial_variance
        self.clip_sigma = clip_sigma
        self.epsilon = epsilon
        self.robust = robust
        self.branch = nn.Linear(2 * VALUE_DIM, branch_dim)
        self.value_head = _zero_head(branch_dim, VALUE_DIM)

    def filter_history(self, context: Tensor) -> KalmanHistory:
        """Return final per-field states and per-step weights/masks for actual updates."""
        presence = _history_presence(context)
        observed = (context[..., VALUE_DIM : 2 * VALUE_DIM] > 0) & presence[..., None]
        values = context[..., :VALUE_DIM].masked_fill(~observed, 0)
        if values.dtype in (torch.float16, torch.bfloat16):
            values = values.float()
        state = values.new_zeros((len(context), VALUE_DIM))
        variance = torch.zeros_like(state)
        last_observed = torch.zeros_like(state)
        seen = torch.zeros_like(state, dtype=torch.bool)
        eligible = torch.zeros_like(seen)
        weights, updates = [], []
        for step in range(CONTEXT_SHAPE[0]):
            present = presence[:, step, None]
            valid = observed[:, step]
            first = valid & ~seen
            update = valid & seen
            measurement = values[:, step]
            # Only a real window advances an initialized field's uncertainty.
            predicted_variance = variance + (seen & present).to(values.dtype) * self.process_noise
            innovation_variance = predicted_variance + self.observation_noise
            innovation = (measurement - state).masked_fill(~update, 0)
            weight = torch.ones_like(state)
            if self.robust:
                bound = self.clip_sigma * innovation_variance.sqrt()
                weight = (bound / innovation.abs().clamp_min(self.epsilon)).clamp(max=1)
            weight = weight.masked_fill(~update, 1)
            gain = weight * (predicted_variance / innovation_variance)
            state = torch.where(first, measurement, state + gain * innovation)
            # Joseph update uses the effective gain after clipping the innovation.
            posterior = (1 - gain).square() * predicted_variance
            posterior = posterior + gain.square() * self.observation_noise
            variance = torch.where(update, posterior, predicted_variance)
            variance = variance.masked_fill(first, self.initial_variance)
            last_observed = torch.where(valid, measurement, last_observed)
            eligible = eligible | update
            seen = seen | valid
            weights.append(weight)
            updates.append(update)
        return KalmanHistory(
            state,
            variance,
            last_observed,
            eligible,
            torch.stack(weights, dim=1),
            torch.stack(updates, dim=1),
        )

    def forward(self, context: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        history = self.filter_history(context)
        if hidden.ndim != 2 or hidden.shape[0] != len(context):
            raise ValueError("Kalman hidden must have one row per context sample")
        features = torch.cat((history.state - history.last_observed, history.eligible), dim=-1)
        branch_dtype = self.branch.weight.dtype
        delta = self.value_head(F.gelu(self.branch(features.to(dtype=branch_dtype))))
        delta = delta.masked_fill(~history.eligible, 0)
        return delta, delta.new_zeros((len(context), LOGIT_DIM))
