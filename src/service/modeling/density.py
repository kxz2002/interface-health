"""Conditional joint density head for PAF / PAF-G (spec 5.1-5.3).

Factorisation: p(a|c) p(m|a,c) p(x_obs|m,a,c), autoregressive order
a1..a3 -> m1..m12 -> x1..x12, c being an externally computed condition vector.
"""

import logging
import math
from typing import Dict, Tuple

import torch
from torch import nn

logger = logging.getLogger(__name__)

N_AVAIL = 3
N_MASK = 12
N_BINARY = N_AVAIL + N_MASK
N_VALUES = 12
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


class PafDensityHead(nn.Module):
    """Bernoulli head for b=[a,m] plus a conditional MAF for observed values.

    Flow convention (MAF, density direction): ``flow_forward`` maps data x to the
    base latent z, layer by layer,
        z_i = (x_i - mu_i) / exp(s_i),  (mu_i, s_i) = MLP_{l,i}([c, b, (x_prev * m)_{<i}, m]),
        s_i clamped to [-clamp, clamp],
    which is exactly the inverse of spec 5.3's x = exp(s) z + mu (spec's NLL uses
    z=(x-mu)/exp(s), so the NLL direction is the one that must be cheap). Hence
        logdet(forward) = -sum_{observed i, l} s_i^l
        NLL_x = sum_{m_i=1} 0.5 z_i^2 + 0.5 log(2 pi) + sum_l s_i^l.
    ``flow_inverse`` maps latent z back to data (sequential over dimensions).
    ``flow_forward(x)`` therefore already returns the PIT latent (u = Phi(z)).
    Unobserved dimensions stay exactly 0 and never enter the logdet.
    """

    def __init__(
        self,
        cond_dim: int,
        flow_layers: int = 4,
        flow_hidden: int = 32,
        binary_hidden: int = 32,
        log_sigma_clamp: float = 7.0,
    ) -> None:
        super().__init__()
        if cond_dim <= 0 or flow_layers <= 0:
            raise ValueError(
                f"cond_dim and flow_layers must be positive, got {cond_dim}, {flow_layers}"
            )
        self.cond_dim = cond_dim
        self.log_sigma_clamp = log_sigma_clamp
        self.binary_heads = nn.ModuleList(
            _mlp(cond_dim + N_BINARY, binary_hidden, 1) for _ in range(N_BINARY)
        )
        flow_in = cond_dim + N_BINARY + 2 * N_VALUES
        self.flow_heads = nn.ModuleList(
            nn.ModuleList(_mlp(flow_in, flow_hidden, 2) for _ in range(N_VALUES))
            for _ in range(flow_layers)
        )
        self.register_buffer("_binary_prefix", torch.tril(torch.ones(N_BINARY, N_BINARY), -1))
        self.register_buffer("_value_prefix", torch.tril(torch.ones(N_VALUES, N_VALUES), -1))

    @staticmethod
    def _check_finite(name: str, t: torch.Tensor) -> None:
        if not torch.isfinite(t).all():
            raise ValueError(f"{name} contains non-finite values")

    def _validate(self, x: torch.Tensor, m: torch.Tensor, c: torch.Tensor, b: torch.Tensor) -> None:
        n = c.shape[0] if c.ndim == 2 else -1
        expected = {
            "x": (n, N_VALUES),
            "m": (n, N_VALUES),
            "c": (n, self.cond_dim),
            "b": (n, N_BINARY),
        }
        for name, t in (("x", x), ("m", m), ("c", c), ("b", b)):
            if t.ndim != 2 or tuple(t.shape) != expected[name]:
                raise ValueError(f"{name} has shape {tuple(t.shape)}, expected {expected[name]}")
            self._check_finite(name, t)
        if not ((m == 0) | (m == 1)).all():
            raise ValueError("m must be binary {0,1}")
        if (x[m == 0] != 0).any():
            raise ValueError("x must be 0 where m=0 (unobserved values must not leak)")

    def _split_binary(self, a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        if a.ndim != 2 or a.shape[1] != N_AVAIL or a.shape[0] != m.shape[0]:
            raise ValueError(f"a has shape {tuple(a.shape)}, expected ({m.shape[0]}, {N_AVAIL})")
        self._check_finite("a", a)
        if not ((a == 0) | (a == 1)).all():
            raise ValueError("a must be binary {0,1}")
        return torch.cat([a, m], dim=1)

    def binary_logits(self, c: torch.Tensor, b_prefix: torch.Tensor) -> torch.Tensor:
        logits = [
            head(torch.cat([c, b_prefix * self._binary_prefix[i]], dim=1))
            for i, head in enumerate(self.binary_heads)
        ]
        return torch.cat(logits, dim=1)

    def _layer_params(
        self, layer: int, x_in: torch.Tensor, m: torch.Tensor, c: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xm = x_in * m
        mus, sigmas = [], []
        for i, head in enumerate(self.flow_heads[layer]):
            out = head(torch.cat([c, b, xm * self._value_prefix[i], m], dim=1))
            mus.append(out[:, 0])
            sigmas.append(out[:, 1])
        sigma = torch.stack(sigmas, dim=1).clamp(-self.log_sigma_clamp, self.log_sigma_clamp)
        return torch.stack(mus, dim=1), sigma

    def _forward_with_sigma(
        self, x: torch.Tensor, m: torch.Tensor, c: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._validate(x, m, c, b)
        z = x
        sigma_sum = torch.zeros_like(x)
        for layer in range(len(self.flow_heads)):
            mu, sigma = self._layer_params(layer, z, m, c, b)
            z = (z - mu) * torch.exp(-sigma) * m
            sigma_sum = sigma_sum + sigma * m
        return z, sigma_sum

    def flow_forward(
        self, x: torch.Tensor, m: torch.Tensor, c: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z, sigma_sum = self._forward_with_sigma(x, m, c, b)
        return z, -sigma_sum.sum(dim=1)

    def flow_inverse(
        self, z: torch.Tensor, m: torch.Tensor, c: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        self._validate(z, m, c, b)
        x = z
        for layer in reversed(range(len(self.flow_heads))):
            x_prev = torch.zeros_like(x)
            for i, head in enumerate(self.flow_heads[layer]):
                out = head(torch.cat([c, b, x_prev * m * self._value_prefix[i], m], dim=1))
                sigma = out[:, 1].clamp(-self.log_sigma_clamp, self.log_sigma_clamp)
                col = (x[:, i] * torch.exp(sigma) + out[:, 0]) * m[:, i]
                x_prev = x_prev.clone()
                x_prev[:, i] = col
            x = x_prev
        return x

    def numeric_terms(
        self, x: torch.Tensor, m: torch.Tensor, c: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        z, sigma_sum = self._forward_with_sigma(x, m, c, b)
        return (0.5 * z.pow(2) + _HALF_LOG_2PI + sigma_sum) * m

    def components(
        self, x: torch.Tensor, m: torch.Tensor, a: torch.Tensor, c: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        b = self._split_binary(a, m)
        self._validate(x, m, c, b)
        logits = self.binary_logits(c, b)
        nll_binary = nn.functional.binary_cross_entropy_with_logits(
            logits, b, reduction="none"
        ).sum(dim=1)
        nll_numeric = self.numeric_terms(x, m, c, b).sum(dim=1)
        return {
            "nll_binary": nll_binary,
            "nll_numeric": nll_numeric,
            "score": nll_binary + nll_numeric,
        }
