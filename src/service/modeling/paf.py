"""PAF / PAF-G: prior-conditioned joint density over the current window (spec 5.4).

Both arms share ``PafDensityHead``; they differ only in how the condition vector
``c`` is built from the history H (4x28) and the availability prior logits pi.
"""

import logging
from typing import Dict

import torch
from torch import nn

from .density import N_AVAIL, N_VALUES, PafDensityHead

logger = logging.getLogger(__name__)

HISTORY_WINDOWS = 4
HISTORY_DIM = 28
GRU_HIDDEN = 32
FLOW_LAYERS = 4
FLOW_HIDDEN = 32
BINARY_HIDDEN = 32
LOG_SIGMA_CLAMP = 7.0
TARGET_ORDER = "a_then_m_then_x"


class _PafBase(nn.Module):
    architecture: str

    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.density = PafDensityHead(
            cond_dim,
            flow_layers=FLOW_LAYERS,
            flow_hidden=FLOW_HIDDEN,
            binary_hidden=BINARY_HIDDEN,
            log_sigma_clamp=LOG_SIGMA_CLAMP,
        )

    def condition(self, context: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _check_inputs(self, context: torch.Tensor, prior_logits: torch.Tensor) -> None:
        if tuple(context.shape[1:]) != (HISTORY_WINDOWS, HISTORY_DIM):
            raise ValueError(f"PAF context must be (N, 4, 28), got {tuple(context.shape)}")
        if prior_logits is None or tuple(prior_logits.shape) != (context.shape[0], N_AVAIL):
            raise ValueError("PAF requires prior logits of shape (N, 3)")

    def forward(
        self,
        context: torch.Tensor,
        prior_logits: torch.Tensor,
        values: torch.Tensor,
        observed: torch.Tensor,
        availability: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        self._check_inputs(context, prior_logits)
        if tuple(values.shape[1:]) != (N_VALUES,) or observed.shape != values.shape:
            raise ValueError("PAF values/observed must both be (N, 12)")
        mask = observed.to(values.dtype)
        # 未观测维度的数值在上游已置 0，这里再屏蔽一次，保证密度头的"x 在 m=0 处为 0"
        # 不变量不依赖调用方，避免脏值经流的条件输入泄漏进已观测维度。
        x = torch.where(observed.bool(), values, torch.zeros_like(values))
        return self.density.components(
            x, mask, availability.to(values.dtype), self.condition(context, prior_logits)
        )

    def architecture_metadata(self) -> Dict[str, object]:
        return dict(
            architecture=self.architecture,
            parameter_count=sum(parameter.numel() for parameter in self.parameters()),
            cond_dim=self.cond_dim,
            flow_layers=FLOW_LAYERS,
            flow_hidden=FLOW_HIDDEN,
            binary_hidden=BINARY_HIDDEN,
            target_order=TARGET_ORDER,
            prior_in_condition=True,
            log_sigma_clamp=self.density.log_sigma_clamp,
        )


class PafGFlowPredictor(_PafBase):
    architecture = "paf_g_flow"

    def __init__(self) -> None:
        super().__init__(GRU_HIDDEN + N_AVAIL)
        self.recurrent = nn.GRU(HISTORY_DIM, GRU_HIDDEN, batch_first=True)

    def condition(self, context: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
        _, hidden = self.recurrent(context)
        return torch.cat([hidden[-1], prior_logits], dim=1)


class PafFlowPredictor(_PafBase):
    architecture = "paf_flow"

    def __init__(self) -> None:
        super().__init__(64)
        self.encoder = nn.Sequential(
            nn.Linear(HISTORY_WINDOWS * HISTORY_DIM + N_AVAIL, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )

    def condition(self, context: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([context.flatten(1), prior_logits], dim=1))


PAF_MODELS = {cls.architecture: cls for cls in (PafFlowPredictor, PafGFlowPredictor)}


def verify_paf_metadata(model: _PafBase, metadata: Dict[str, object]) -> None:
    expected = model.architecture_metadata()
    mismatched = sorted(key for key, value in expected.items() if metadata.get(key) != value)
    if mismatched:
        raise ValueError(f"PAF checkpoint metadata mismatch: {mismatched}")
