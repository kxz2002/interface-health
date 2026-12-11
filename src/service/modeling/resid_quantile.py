"""Conditional residual q90 network on frozen A0 hidden states (C and D arms).

This module is standalone: it neither subclasses nor registers with the A0 predictor chain,
so ``temporal_model_metadata`` is never asked to classify it.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.service.modeling.resid_q90 import N_FIELDS, excess_from_bounds, score_b1

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 16
MLP_HIDDEN = 64
TAU = 0.9


class ResidualQuantileNet(nn.Module):
    def __init__(self, service_vocabulary, hidden_dim: int) -> None:
        super().__init__()
        vocabulary = list(service_vocabulary)
        if (
            not vocabulary
            or any(not isinstance(name, str) or not name for name in vocabulary)
            or vocabulary != sorted(set(vocabulary))
        ):
            raise ValueError("Service vocabulary must be nonempty, sorted, unique nonempty strings")
        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        self.service_vocabulary = vocabulary
        self.hidden_dim = hidden_dim
        self._index = {name: i for i, name in enumerate(vocabulary)}
        self.embedding = nn.Embedding(len(vocabulary), EMBEDDING_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(EMBEDDING_DIM + hidden_dim, MLP_HIDDEN),
            nn.ReLU(),
            nn.Linear(MLP_HIDDEN, N_FIELDS),
        )

    def encode_services(self, services) -> torch.Tensor:
        names = np.asarray(services).tolist()
        unknown = sorted(set(names) - set(self._index))
        if unknown:
            raise ValueError(f"unknown service(s) not in vocabulary: {unknown}")
        return torch.tensor([self._index[name] for name in names], dtype=torch.long)

    def forward(self, hidden: torch.Tensor, service_indices: torch.Tensor) -> torch.Tensor:
        if (
            hidden.ndim != 2
            or hidden.shape[1] != self.hidden_dim
            or service_indices.shape != (len(hidden),)
        ):
            raise ValueError(
                f"hidden state shape must be (n, {self.hidden_dim}) with one service index per row"
            )
        # A0 用 -1 表示未知服务；这里若按负下标取 embedding 会静默回绕到最后一个服务。
        if ((service_indices < 0) | (service_indices >= len(self.service_vocabulary))).any():
            raise ValueError("service index outside the vocabulary")
        features = torch.cat([self.embedding(service_indices), hidden.detach()], dim=1)
        return F.softplus(self.mlp(features))


def pinball_loss(
    pred: torch.Tensor, target: torch.Tensor, observed: torch.Tensor, tau: float = TAU
) -> torch.Tensor:
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must be in (0, 1)")
    if pred.shape != target.shape or observed.shape != pred.shape or observed.dtype != torch.bool:
        raise ValueError("pred, target and boolean observed mask must share one shape")
    # 观测位外的 target 可能是 NaN；先用 where 截断差值，乘 0 掩码会让 NaN 污染梯度。
    diff = torch.where(observed, target - pred, torch.zeros_like(pred))
    loss = torch.maximum(tau * diff, (tau - 1.0) * diff)
    return loss.sum() / observed.sum().clamp(min=1)


def shuffle_hidden_within_service(
    hidden: np.ndarray, services: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.asarray(hidden)
    services = np.asarray(services)
    if hidden.ndim != 2 or services.shape != (len(hidden),):
        raise ValueError("hidden state shape must be (n, dim) with one service per row")
    rng = np.random.default_rng(seed)
    perm = np.arange(len(services))
    for name in sorted(set(services.tolist())):
        rows = np.flatnonzero(services == name)
        if len(rows) < 2:
            logger.warning("service %s has a single window; its hidden state is not shuffled", name)
            continue
        # 随机排列平均留下约 1 个固定点，固定点窗口会保留自己的隐状态，把 D 的信号带进 C；
        # 随机顺序上的非零循环位移保证无固定点，且仍是服务内的双射。
        order = rng.permutation(rows)
        shift = int(rng.integers(1, len(rows)))
        perm[order] = np.roll(order, -shift)
    return hidden[perm], perm


def predict_q90(net: ResidualQuantileNet, hidden: np.ndarray, services: np.ndarray) -> np.ndarray:
    indices = net.encode_services(services)
    features = torch.as_tensor(np.asarray(hidden), dtype=torch.float32)
    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            out = net(features, indices)
    finally:
        net.train(was_training)
    return out.numpy().astype(np.float64)


def quantile_excess_loss(qhat, errors, observed, floor) -> np.ndarray:
    qhat = np.asarray(qhat, dtype=float)
    floor = np.asarray(floor, dtype=float)
    if qhat.ndim != 2 or qhat.shape[1] != N_FIELDS or floor.shape != (N_FIELDS,):
        raise ValueError("qhat must be (n, 12) and floor shape must be (12,)")
    if not (np.isfinite(qhat).all() and np.isfinite(floor).all()):
        raise ValueError("qhat and floor must be finite")
    return excess_from_bounds(errors, observed, np.maximum(qhat, floor))


def score_quantile_b1(
    net: ResidualQuantileNet,
    hidden: np.ndarray,
    services: np.ndarray,
    errors: np.ndarray,
    observed: np.ndarray,
    availability_loss: np.ndarray,
    floor: np.ndarray,
) -> np.ndarray:
    # C 与 D 都走这一个函数，区别只在调用方传入的 hidden（原始 vs 服务内打乱）。
    qhat = predict_q90(net, hidden, services)
    return score_b1(quantile_excess_loss(qhat, errors, observed, floor), availability_loss)
