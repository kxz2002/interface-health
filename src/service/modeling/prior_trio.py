from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.service.modeling.prior_four_ab import _history_presence, _zero_head
from src.service.modeling.temporal import TemporalPredictor

MATRIX_PATH = Path(__file__).resolve().parents[3] / "configs/service/prior_trio/matrix.json"
MATRIX_SHA256 = "dbc72a30c55450bb615a05435c8887ba1a8ee7e07b7a9c55a62825fa24ca1d6f"
BACKBONE_PARAMETERS = 6447


def load_matrix() -> dict:
    raw = MATRIX_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MATRIX_SHA256:
        raise ValueError("Trio matrix differs from the approved v0.2 matrix")
    return json.loads(raw)


_MATRIX = load_matrix()
SEEDS = tuple(_MATRIX["seeds"])
ARMS = tuple(_MATRIX["arm_order"])
ANCHORS = tuple(_MATRIX["anchors"])
NEW_ARMS = tuple(arm for arm in ARMS if arm not in ANCHORS)
ADDED_PARAMETERS = _MATRIX["added_trainable"]


def inference_paths(arm: str) -> tuple[str, ...]:
    if arm not in ARMS:
        raise ValueError(f"Unknown trio arm: {arm!r}")
    if arm == "A0":
        return ("A0",)
    stem = "A" if arm == "A-split" else arm
    return (f"{stem}-Full", f"{stem}-Off")


class SingleCorrection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Linear(32, 27)
        self.head = _zero_head(27, 15)

    def forward(self, context: Tensor, hidden: Tensor) -> Tensor:
        has_history = _history_presence(context).any(dim=1, keepdim=True)
        return self.head(F.gelu(F.gelu(self.branch(hidden)))).masked_fill(~has_history, 0)


def make_trio_correction(arm: str) -> nn.Module:
    if arm == "A-Single":
        return SingleCorrection()
    if arm in {"L1", "L3", "L3-Dense", "L3-Linear"}:
        from src.service.modeling.prior_lista import ListaCorrection

        return ListaCorrection(arm)
    if arm in {"LBP", "LBP-Add", "LBP-Mask", "LBP-Shift"}:
        from src.service.modeling.prior_lbp import LBPCorrection

        return LBPCorrection(arm)
    if arm in {"NODE", "NODE-Fixed", "NODE-Stump"}:
        from src.service.modeling.prior_node import NODECorrection

        return NODECorrection(arm)
    raise ValueError(f"Not a new trio correction arm: {arm!r}")


class TrioPredictor(TemporalPredictor):
    architecture = "service-prior-trio-v0.2"

    def __init__(self, arm: str, seed: int) -> None:
        if arm not in NEW_ARMS or type(seed) is not int or seed not in SEEDS:
            raise ValueError(f"Unknown new trio arm/seed: {arm!r}/{seed!r}")
        super().__init__()
        self.arm = arm
        self.seed = seed
        # Match the historical backbone initialization and leave the caller's RNG unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 1000)
            self.correction = make_trio_correction(arm)
        count = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        if count != BACKBONE_PARAMETERS + ADDED_PARAMETERS[arm]:
            raise ValueError(f"Trainable parameter count mismatch for {arm}: {count}")

    def forward(
        self,
        context: Tensor,
        prior_logits: Tensor | None = None,
        text_context: Tensor | None = None,
        *,
        correction_mode: str = "full",
    ) -> tuple[Tensor, Tensor]:
        if text_context is not None or context.ndim != 3 or context.shape[1:] != (4, 28):
            raise ValueError("Trio requires four 28-field numeric historical windows")
        if correction_mode not in {"full", "off"}:
            raise ValueError(f"Invalid trio inference path: {correction_mode!r}")
        if correction_mode == "off":
            return super().forward(context, prior_logits)
        _, hidden = self.recurrent(context)
        result = self.output(hidden[-1]) + self.correction(context, hidden[-1])
        prediction, logits = result.split((12, 3), dim=-1)
        if prior_logits is not None:
            if prior_logits.shape != logits.shape:
                raise ValueError("Temporal prior logits must match batch and modalities")
            logits = logits + prior_logits
        return prediction, logits

    def export_backbone(self) -> TemporalPredictor:
        weight = self.recurrent.weight_ih_l0
        with torch.random.fork_rng(devices=[]):
            backbone = TemporalPredictor().to(device=weight.device, dtype=weight.dtype)
        backbone.recurrent.load_state_dict(self.recurrent.state_dict())
        backbone.output.load_state_dict(self.output.state_dict())
        return backbone.train(self.training)
