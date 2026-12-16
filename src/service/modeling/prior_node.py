import torch
from torch import Tensor, nn
from torch.nn import functional as F

_SELECTOR_SHAPE = (6, 3, 32)
_CONTEXT_SHAPE = (4, 28)
_OUTPUT_DIM = 15
_TEMPERATURE = 0.25


def _sparsemax(logits: Tensor) -> Tensor:
    """Project the last axis onto the probability simplex."""
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    ordered = shifted.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, logits.shape[-1] + 1, device=logits.device, dtype=logits.dtype)
    thresholds = (ordered.cumsum(dim=-1) - 1) / ranks
    support_size = (ordered > thresholds).sum(dim=-1, keepdim=True)
    threshold = thresholds.gather(-1, support_size - 1)
    return (shifted - threshold).clamp_min(0)


class NODECorrection(nn.Module):
    """Soft oblivious trees producing a 12-value and 3-logit GRU correction."""

    def __init__(self, variant: str):
        super().__init__()
        if variant not in ("NODE", "NODE-Fixed", "NODE-Stump"):
            raise ValueError(f"Unknown NODE variant: {variant!r}")

        selectors = torch.empty(_SELECTOR_SHAPE).normal_(mean=0.0, std=0.1)
        self.thresholds = nn.Parameter(torch.empty(_SELECTOR_SHAPE[:2]).uniform_(-0.1, 0.1))
        if variant == "NODE-Fixed":
            self.register_buffer("selection_logits", selectors)
        else:
            self.selection_logits = nn.Parameter(selectors)

        # Keeping the same stored split grid makes the stump and deep initializations comparable.
        self._tree_count, self._depth = (18, 1) if variant == "NODE-Stump" else _SELECTOR_SHAPE[:2]
        self.leaf_values = nn.Parameter(torch.zeros(self._tree_count, 2**self._depth, _OUTPUT_DIM))

    def _leaf_probabilities(self, hidden: Tensor) -> Tensor:
        selectors = _sparsemax(self.selection_logits).flatten(0, 1)
        split_values = F.linear(hidden, selectors, bias=None) - self.thresholds.flatten()
        right = (split_values / _TEMPERATURE).sigmoid().reshape(-1, self._tree_count, self._depth)
        branches = torch.stack((1 - right, right), dim=-1).unbind(dim=-2)
        paths, *deeper = branches
        # Append each depth as a lower-order bit so the first split remains the highest bit.
        for branch in deeper:
            paths = (paths.unsqueeze(-1) * branch.unsqueeze(-2)).flatten(-2)
        return paths

    def forward(self, context: Tensor, hidden: Tensor) -> Tensor:
        if context.ndim != 3 or context.shape[1:] != _CONTEXT_SHAPE:
            raise ValueError("NODE correction requires context shaped [batch, 4, 28]")
        if hidden.shape != (context.shape[0], _SELECTOR_SHAPE[-1]):
            raise ValueError("NODE correction requires hidden shaped [batch, 32]")
        has_history = (context[..., -1] > 0).any(dim=1, keepdim=True)
        probabilities = self._leaf_probabilities(hidden)
        delta = torch.einsum("btl,tlo->bto", probabilities, self.leaf_values).mean(dim=1)
        return delta.masked_fill(~has_history, 0)
