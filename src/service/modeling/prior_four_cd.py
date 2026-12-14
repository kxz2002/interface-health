"""Cross-modal and lattice corrections for the fixed temporal context."""

from __future__ import annotations

import torch
from torch import Tensor, nn

_MODALITY_SLICES = (slice(0, 3), slice(3, 8), slice(8, 12))
_MODALITIES = len(_MODALITY_SLICES)
_VALUE_FIELDS = _MODALITY_SLICES[-1].stop
_RESOURCE_FIELDS = _MODALITY_SLICES[0].stop
_COUNT_FIELD = _MODALITY_SLICES[1].start  # EXECUTION starts with observation_count.
_AVAILABILITY = slice(2 * _VALUE_FIELDS, 2 * _VALUE_FIELDS + _MODALITIES)
_CONTEXT_FIELDS = _AVAILABILITY.stop + 1


def _validate_context(context: Tensor, history_windows: int | None = None) -> None:
    if context.ndim != 3 or context.shape[-1] != _CONTEXT_FIELDS or context.shape[1] == 0:
        raise ValueError("Correction requires context [batch, history, 28] with nonempty history")
    if history_windows is not None and context.shape[1] != history_windows:
        raise ValueError("Context history length must match the configured history_windows")


def _check_integer(value: int, name: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_boolean(value: bool, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


class CrossModalCorrection(nn.Module):
    """Per-target attention from permitted history modalities; GRU state is unused."""

    def __init__(
        self, embedding_dim: int, heads: int, history_windows: int, isolate_target: bool
    ) -> None:
        super().__init__()
        _check_integer(embedding_dim, "embedding_dim")
        _check_integer(heads, "heads")
        _check_integer(history_windows, "history_windows")
        _check_boolean(isolate_target, "isolate_target")
        if embedding_dim % heads:
            raise ValueError("embedding_dim must be divisible by heads")
        self.history_windows = history_windows
        self.isolate_target = isolate_target
        widths = [fields.stop - fields.start for fields in _MODALITY_SLICES]
        self.source_projections = nn.ModuleList(
            nn.Linear(2 * width + 1, embedding_dim) for width in widths
        )
        self.modality_embeddings = nn.Parameter(torch.empty(_MODALITIES, embedding_dim))
        self.lag_embeddings = nn.Parameter(torch.empty(history_windows, embedding_dim))
        self.queries = nn.Parameter(torch.empty(_MODALITIES, embedding_dim))
        for parameter in (self.modality_embeddings, self.lag_embeddings, self.queries):
            nn.init.normal_(parameter, std=embedding_dim**-0.5)
        self.attention = nn.MultiheadAttention(embedding_dim, heads, batch_first=True)
        self.output_projections = nn.ModuleList(nn.Linear(embedding_dim, width) for width in widths)
        for projection in self.output_projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def _sources(self, target: int) -> tuple[int, ...]:
        return tuple(
            source for source in range(_MODALITIES) if not self.isolate_target or source != target
        )

    @torch.no_grad()
    def diagnostics(self, context: Tensor) -> dict[str, Tensor]:
        """Return source_mask[B,target,history,source] and has_source[B,target]."""
        _validate_context(context, self.history_windows)
        valid = (context[..., -1:] > 0) & (context[..., _AVAILABILITY] > 0)
        modality = torch.arange(_MODALITIES, device=context.device)
        allowed = (
            modality[:, None] != modality
            if self.isolate_target
            else torch.ones_like(modality[:, None] == modality)
        )
        source_mask = valid[:, None] & allowed[None, :, None, :]
        return {"source_mask": source_mask, "has_source": source_mask.any((2, 3))}

    def forward(self, context: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        source_mask = self.diagnostics(context)["source_mask"]
        batch, history, _ = context.shape
        values, observed, available = context.split(
            (_VALUE_FIELDS, _VALUE_FIELDS, _MODALITIES + 1), dim=-1
        )
        lag = self.lag_embeddings.flip(0)
        corrections = []
        for target, output in enumerate(self.output_projections):
            # Select sources before any projections. The target does not provide even a
            # key mask or a query; changes to its history cannot alter this expert.
            sources = self._sources(target)
            valid = source_mask[:, target, :, sources]
            has_source = valid.any((1, 2))
            rows = has_source.nonzero(as_tuple=True)[0]
            valid = valid[rows]
            correction = output.weight.new_zeros((batch, output.out_features))
            if rows.numel():
                tokens = []
                for position, source in enumerate(sources):
                    fields = _MODALITY_SLICES[source]
                    mask = observed[rows, :, fields]
                    signal = values[rows, :, fields].masked_fill(mask <= 0, 0)
                    inputs = torch.cat([signal, mask, available[rows, :, source : source + 1]], -1)
                    inputs = inputs.masked_fill(~valid[:, :, position, None], 0)
                    token = self.source_projections[source](inputs)
                    tokens.append(token + self.modality_embeddings[source] + lag)
                tokens = torch.stack(tokens, dim=2).flatten(1, 2)
                query = self.queries[target].expand(rows.numel(), 1, -1)
                attended, _ = self.attention(
                    query,
                    tokens,
                    tokens,
                    key_padding_mask=~valid.reshape(-1, history * len(sources)),
                    need_weights=False,
                )
                delta = output(attended[:, 0])
                correction = delta.new_zeros(correction.shape).index_copy(0, rows, delta)
            corrections.append(correction)
        return torch.cat(corrections, dim=-1), context.new_zeros((batch, _MODALITIES))


class LatticeCorrection(nn.Module):
    """Three bilinear resource tables indexed by execution count and resource history."""

    def __init__(self, grid_size: int, monotone: bool) -> None:
        super().__init__()
        _check_integer(grid_size, "grid_size", minimum=2)
        _check_boolean(monotone, "monotone")
        self.grid_size = grid_size
        self.monotone = monotone
        self.vertices = nn.Parameter(torch.zeros(_RESOURCE_FIELDS, grid_size, grid_size))

    def _latest_pairs(self, context: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        _validate_context(context)
        values = context[..., :_VALUE_FIELDS]
        observed = context[..., _VALUE_FIELDS : 2 * _VALUE_FIELDS] > 0
        pairs = (
            (context[..., -1:] > 0)
            & observed[..., :_RESOURCE_FIELDS]
            & observed[..., _COUNT_FIELD : _COUNT_FIELD + 1]
        )
        positions = torch.arange(context.shape[1], device=context.device)[None, :, None]
        latest = torch.where(pairs, positions, -1).amax(dim=1)
        index = latest.clamp_min(0).unsqueeze(1)
        resource = values[..., :_RESOURCE_FIELDS].gather(1, index).squeeze(1)
        count = values[..., _COUNT_FIELD : _COUNT_FIELD + 1].expand_as(pairs)
        count = count.gather(1, index).squeeze(1)
        valid = latest >= 0
        return latest, count.masked_fill(~valid, 0), resource.masked_fill(~valid, 0)

    @torch.no_grad()
    def diagnostics(self, context: Tensor) -> dict[str, Tensor]:
        """Return chosen history indices, pair validity, and asinh/grid coordinates."""
        latest, count, resource = self._latest_pairs(context)
        coordinates = torch.stack((count, resource), dim=-1)
        valid = latest >= 0
        return {
            "pair_index": latest,
            "pair_valid": valid,
            "asinh_coordinates": coordinates.masked_fill(~valid[..., None], 0),
            "grid_coordinates": coordinates.sigmoid().masked_fill(~valid[..., None], 0),
        }

    def forward(self, context: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        latest, count, resource = self._latest_pairs(context)
        count = count.sigmoid() * (self.grid_size - 1)
        resource = resource.sigmoid() * (self.grid_size - 1)
        row = count.long().clamp_max(self.grid_size - 2)
        column = resource.long().clamp_max(self.grid_size - 2)
        fields = torch.arange(_RESOURCE_FIELDS, device=context.device)
        fraction = resource - column
        lower = torch.lerp(
            self.vertices[fields, row, column], self.vertices[fields, row, column + 1], fraction
        )
        upper = torch.lerp(
            self.vertices[fields, row + 1, column],
            self.vertices[fields, row + 1, column + 1],
            fraction,
        )
        delta = torch.lerp(lower, upper, count - row).masked_fill(latest < 0, 0)
        values = torch.cat(
            (delta, delta.new_zeros((len(delta), _VALUE_FIELDS - _RESOURCE_FIELDS))), -1
        )
        return values, context.new_zeros((len(delta), _MODALITIES))

    @torch.no_grad()
    def project_(self) -> None:
        """Project each count-axis column onto its nondecreasing cone after an update."""
        if not self.monotone:
            return
        # The least-squares isotonic value at i is max over starts <= i of
        # min over ends >= i of the interval mean. Keep columns independent.
        columns = self.vertices.transpose(-1, -2)
        prefix = nn.functional.pad(columns.cumsum(dim=-1, dtype=torch.float64), (1, 0))
        index = torch.arange(self.grid_size, device=columns.device)
        lengths = index[None, :] - index[:, None] + 1
        means = (prefix[..., None, 1:] - prefix[..., :-1, None]) / lengths.clamp_min(1)
        means = means.masked_fill(lengths <= 0, torch.inf)
        suffix_min = means.flip(-1).cummin(-1).values.flip(-1)
        projected = suffix_min.cummax(-2).values.diagonal(dim1=-2, dim2=-1)
        columns.copy_(projected)
