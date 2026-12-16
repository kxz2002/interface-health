"""Dictionary-coupled LISTA-style corrections for the prior GRU."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_CONTEXT_SHAPE = (4, 28)
_HIDDEN_DIM = 32
_CODE_DIM = 27
_OUTPUT_DIM = 15
_THRESHOLD_FLOOR = 1e-6
_STEPS = {"L3": 3, "L1": 1, "L3-Dense": 3, "L3-Linear": 3}


class ListaDiagnostics(NamedTuple):
    """Detached diagnostics; filter [batch, step, atom] codes by ``has_history``."""

    codes: Tensor
    has_history: Tensor
    gram: Tensor
    thresholds: Tensor | None
    step_size: Tensor
    correction: Tensor


class ListaCorrection(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        if variant not in _STEPS:
            raise ValueError(f"Unsupported LISTA variant: {variant!r}")
        self.variant = variant
        self.steps = _STEPS[variant]
        self.dictionary_raw = nn.Parameter(torch.randn(_HIDDEN_DIM, _CODE_DIM))
        if variant == "L3-Linear":
            self.register_parameter("threshold_raw", None)
        else:
            initial = math.log(math.expm1(0.05 - _THRESHOLD_FLOOR))
            self.threshold_raw = nn.Parameter(self.dictionary_raw.new_full((_CODE_DIM,), initial))
        self.head = nn.Linear(_CODE_DIM, _OUTPUT_DIM)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _has_history(context: Tensor, hidden: Tensor) -> Tensor:
        if context.ndim != 3 or context.shape[1:] != _CONTEXT_SHAPE:
            raise ValueError("LISTA requires context shaped [batch, 4, 28]")
        if hidden.shape != (context.shape[0], _HIDDEN_DIM):
            raise ValueError("LISTA requires hidden shaped [batch, 32]")
        return (context[:, :, -1] > 0).any(dim=1)

    def _normalized_dictionary(self) -> Tensor:
        dtype = self.dictionary_raw.dtype
        norm_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        norms = torch.linalg.vector_norm(self.dictionary_raw, dim=0, dtype=norm_dtype)
        if not (torch.isfinite(norms) & (norms >= 1e-8)).all():
            raise ValueError("LISTA dictionary column norms must be finite and at least 1e-8")
        return (self.dictionary_raw / norms).to(dtype)

    @staticmethod
    @torch.no_grad()
    def _gram_and_step_size(dictionary: Tensor) -> tuple[Tensor, Tensor]:
        """Recompute the spectral bound without differentiating through the step size."""
        gram = dictionary.T @ dictionary
        return gram, 0.95 / gram.abs().sum(dim=1).amax().clamp_min(1.0)

    def _thresholds(self) -> Tensor | None:
        if self.threshold_raw is None:
            return None
        return F.softplus(self.threshold_raw) + _THRESHOLD_FLOOR

    def _encode(
        self,
        hidden: Tensor,
        dictionary: Tensor,
        step_size: Tensor,
        thresholds: Tensor | None,
        trajectory: list[Tensor] | None = None,
    ) -> Tensor:
        code = hidden.new_zeros(hidden.shape[0], _CODE_DIM)
        cutoff = None if thresholds is None else step_size * thresholds
        for _ in range(self.steps):
            proposal = code + step_size * ((hidden - code @ dictionary.T) @ dictionary)
            if cutoff is None:
                code = proposal
            elif self.variant == "L3-Dense":
                magnitude = proposal.abs()
                code = proposal * (magnitude / (magnitude + cutoff))
            else:
                code = proposal.sign() * F.relu(proposal.abs() - cutoff)
            if trajectory is not None:
                trajectory.append(code)
        return code

    def forward(self, context: Tensor, hidden: Tensor) -> Tensor:
        """Return 12 value and 3 logit corrections; no prior is applied here."""
        has_history = self._has_history(context, hidden)
        dictionary = self._normalized_dictionary()
        _, step_size = self._gram_and_step_size(dictionary)
        code = self._encode(hidden, dictionary, step_size, self._thresholds())
        return self.head(code).masked_fill(~has_history[:, None], 0)

    @torch.no_grad()
    def diagnostics(self, context: Tensor, hidden: Tensor) -> ListaDiagnostics:
        """Collect per-step codes and branch statistics only on explicit request."""
        has_history = self._has_history(context, hidden)
        dictionary = self._normalized_dictionary()
        gram, step_size = self._gram_and_step_size(dictionary)
        thresholds = self._thresholds()
        trajectory: list[Tensor] = []
        code = self._encode(hidden, dictionary, step_size, thresholds, trajectory)
        correction = self.head(code).masked_fill(~has_history[:, None], 0)
        return ListaDiagnostics(
            torch.stack(trajectory, dim=1), has_history, gram, thresholds, step_size, correction
        )
