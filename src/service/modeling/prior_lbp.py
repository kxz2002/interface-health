"""Pairwise history-only corrections for the prior GRU."""

from __future__ import annotations

import torch
from torch import Tensor, nn

_VARIANTS = ("LBP", "LBP-Add", "LBP-Mask", "LBP-Shift")
_MODALITY_SLICES = (slice(0, 3), slice(3, 8), slice(8, 12))
_PAIRS = ((0, 1), (0, 2), (1, 2))
_RANK_CHANNELS = 8


def _next_joint_projection(projected: Tensor, joint: Tensor) -> Tensor:
    history = joint.shape[1]
    positions = torch.arange(history, device=joint.device)
    joint_positions = torch.where(joint, positions, history)
    # A suffix minimum skips holes in this pair's support. Rolling the indices
    # (not the projections) and falling back to the first member wraps within S.
    at_or_after = joint_positions.flip((1,)).cummin(dim=1).values.flip((1,))
    successor = at_or_after.roll(-1, dims=1)
    first = at_or_after[:, :1].clamp_max(history - 1)
    successor = torch.where(successor < history, successor, first)
    return projected.gather(1, successor.unsqueeze(-1).expand_as(projected))


class LBPCorrection(nn.Module):
    """Pool three pairs of projected modalities without reading the GRU state."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        if variant not in _VARIANTS:
            raise ValueError(f"Unsupported LBP variant: {variant!r}")
        self.variant = variant
        self.projections = nn.ModuleList(
            nn.Linear(fields.stop - fields.start, _RANK_CHANNELS, bias=False)
            for fields in _MODALITY_SLICES
        )
        self.readout = nn.Sequential(
            nn.Linear(len(_PAIRS) * _RANK_CHANNELS, 30), nn.GELU(), nn.Linear(30, 15)
        )
        for projection in self.projections:
            nn.init.xavier_uniform_(projection.weight)
        nn.init.xavier_uniform_(self.readout[0].weight)
        nn.init.zeros_(self.readout[0].bias)
        nn.init.zeros_(self.readout[2].weight)
        nn.init.zeros_(self.readout[2].bias)

    def forward(self, context: Tensor, hidden: Tensor) -> Tensor:
        if context.ndim != 3 or context.shape[-1] != 28 or context.shape[1] == 0:
            raise ValueError("LBP requires context [batch, history, 28] with nonempty history")
        values, observed, available, exists = context.split((12, 12, 3, 1), dim=-1)
        projected, valid = [], []
        for modality, (fields, projection) in enumerate(zip(_MODALITY_SLICES, self.projections)):
            mask = (exists > 0) & (available[..., modality : modality + 1] > 0)
            mask = mask & (observed[..., fields] > 0)
            if self.variant == "LBP-Mask":
                inputs = mask.to(values.dtype)
            else:
                inputs = torch.where(mask, values[..., fields], 0)
            projected.append(projection(inputs))
            valid.append(mask.any(dim=-1))

        blocks, supported = [], []
        for left, right in _PAIRS:
            joint = valid[left] & valid[right]
            right_projection = projected[right]
            if self.variant == "LBP-Shift":
                right_projection = _next_joint_projection(right_projection, joint)
            if self.variant == "LBP-Add":
                terms = (projected[left] + right_projection) / 2
            else:
                terms = projected[left] * right_projection
            count = joint.sum(dim=1, keepdim=True)
            total = terms.masked_fill(~joint.unsqueeze(-1), 0).sum(dim=1)
            blocks.append(total / count.clamp_min(1))
            supported.append(count > 0)

        correction = self.readout(torch.cat(blocks, dim=-1))
        return correction.masked_fill(~torch.stack(supported).any(dim=0), 0)
