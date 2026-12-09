import math

import pytest
import torch

from src.service.modeling.density import PafDensityHead

COND = 6
B = 5


def _head(seed: int = 0, dtype=torch.float32) -> PafDensityHead:
    torch.manual_seed(seed)
    head = PafDensityHead(cond_dim=COND)
    # 默认初始化使 mu/sigma 近零，因果/可逆测试会过于宽松；放大权重让依赖显式。
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return head.to(dtype)


def _batch(seed: int = 1, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(B, COND, generator=g)
    a = (torch.rand(B, 3, generator=g) > 0.3).float()
    m = (torch.rand(B, 12, generator=g) > 0.4).float()
    x = torch.randn(B, 12, generator=g) * m
    return x.to(dtype), m.to(dtype), a.to(dtype), c.to(dtype)


def test_nll_finite_and_decomposes():
    head = _head()
    x, m, a, c = _batch()
    out = head.components(x, m, a, c)
    assert set(out) == {"nll_binary", "nll_numeric", "score"}
    for v in out.values():
        assert v.shape == (B,)
        assert torch.isfinite(v).all()
    assert torch.allclose(out["nll_binary"] + out["nll_numeric"], out["score"])


def test_binary_causality():
    head = _head()
    _, m, a, c = _batch()
    b = torch.cat([a, m], dim=1)
    base = head.binary_logits(c, b)
    assert base.shape == (B, 15)
    for i in range(15):
        for j in range(i, 15):
            b2 = b.clone()
            b2[:, j] = 1 - b2[:, j]
            out = head.binary_logits(c, b2)
            assert torch.equal(out[:, i], base[:, i]), (i, j)
    b3 = b.clone()
    b3[:, 0] = 1 - b3[:, 0]
    assert not torch.equal(head.binary_logits(c, b3)[:, 1], base[:, 1])


def test_continuous_causality_per_dimension_terms():
    head = _head()
    x, m, a, c = _batch()
    b = torch.cat([a, m], dim=1)
    m_full = torch.ones_like(m)
    xf = torch.randn_like(x)
    base = head.numeric_terms(xf, m_full, c, b)
    assert base.shape == (B, 12)
    for i in range(12):
        for j in range(i + 1, 12):
            x2 = xf.clone()
            x2[:, j] += 1.7
            out = head.numeric_terms(x2, m_full, c, b)
            assert torch.allclose(out[:, i], base[:, i], atol=1e-6), (i, j)
    x2 = xf.clone()
    x2[:, 0] += 1.7
    assert not torch.allclose(head.numeric_terms(x2, m_full, c, b)[:, 5], base[:, 5])


def test_unobserved_values_rejected_and_do_not_leak():
    head = _head()
    x, m, a, c = _batch()
    assert (m == 0).any()
    leaked = x.clone()
    leaked[m == 0] = 3.0
    with pytest.raises(ValueError, match="unobserved"):
        head.components(leaked, m, a, c)
    out = head.components(x, m, a, c)
    b = torch.cat([a, m], dim=1)
    terms = head.numeric_terms(x, m, c, b)
    assert (terms[m == 0] == 0).all()
    assert torch.allclose(terms.sum(1), out["nll_numeric"], atol=1e-5)


def test_flow_round_trip_and_logdet_matches_autograd():
    head = _head(dtype=torch.float64)
    x, m, a, c = _batch(dtype=torch.float64)
    b = torch.cat([a, m], dim=1)
    z, logdet = head.flow_forward(x, m, c, b)
    assert (z[m == 0] == 0).all()
    x_back = head.flow_inverse(z, m, c, b)
    assert torch.allclose(x_back, x, atol=1e-9)

    for n in range(B):
        obs = m[n].bool().nonzero().flatten()
        if len(obs) == 0:
            assert logdet[n].item() == 0.0
            continue

        def f(xo: torch.Tensor) -> torch.Tensor:
            xx = torch.zeros(1, 12, dtype=torch.float64)
            xx[0, obs] = xo
            zz, _ = head.flow_forward(xx, m[n : n + 1], c[n : n + 1], b[n : n + 1])
            return zz[0, obs]

        jac = torch.autograd.functional.jacobian(f, x[n, obs])
        expected = torch.linalg.slogdet(jac).logabsdet
        assert math.isclose(logdet[n].item(), expected.item(), abs_tol=1e-8)


def test_nll_equals_gaussian_term_minus_logdet():
    head = _head()
    x, m, a, c = _batch()
    b = torch.cat([a, m], dim=1)
    z, logdet = head.flow_forward(x, m, c, b)
    expected = (0.5 * z**2 * m).sum(1) + 0.5 * math.log(2 * math.pi) * m.sum(1) - logdet
    assert torch.allclose(head.components(x, m, a, c)["nll_numeric"], expected, atol=1e-5)


def test_log_sigma_is_clamped():
    head = _head()
    with torch.no_grad():
        for p in head.parameters():
            p.mul_(8.0)
    x, m, a, c = _batch()
    out = head.components(x, m, a, c)
    b = torch.cat([a, m], dim=1)
    _, logdet = head.flow_forward(x, m, c, b)
    assert torch.isfinite(logdet).all()
    assert (logdet.abs() <= 7.0 * 4 * 12 + 1e-4).all()


def test_prior_only_enters_through_condition_and_has_no_logit_bypass():
    import inspect

    head = _head()
    for fn in (head.components, head.binary_logits, head.flow_forward):
        assert not any("prior" in p or "pi" == p for p in inspect.signature(fn).parameters)
    assert not any("prior" in name for name, _ in head.named_parameters())
    x, m, a, c = _batch()
    c2 = c.clone()
    c2[:, -3:] += 1.0
    s1 = head.components(x, m, a, c)["score"]
    s2 = head.components(x, m, a, c2)["score"]
    assert not torch.allclose(s1, s2)


def test_all_missing_is_finite():
    head = _head()
    _, _, _, c = _batch()
    a = torch.zeros(B, 3)
    m = torch.zeros(B, 12)
    x = torch.zeros(B, 12)
    out = head.components(x, m, a, c)
    for v in out.values():
        assert torch.isfinite(v).all()
    assert (out["nll_numeric"] == 0).all()


def test_reproducible_under_seed():
    x, m, a, c = _batch()
    s1 = _head(seed=7).components(x, m, a, c)["score"]
    s2 = _head(seed=7).components(x, m, a, c)["score"]
    assert torch.equal(s1, s2)


def test_no_forbidden_layers():
    head = _head()
    names = {type(mod).__name__ for mod in head.modules()}
    assert not names & {"Dropout", "BatchNorm1d", "LayerNorm"}
    assert not any("weight_g" in n or "parametrizations" in n for n, _ in head.named_parameters())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x, m, a, c: (x[:, :11], m, a, c),
        lambda x, m, a, c: (x, m[:, :11], a, c),
        lambda x, m, a, c: (x, m, a[:, :2], c),
        lambda x, m, a, c: (x, m, a, c[:, :3]),
        lambda x, m, a, c: (x, m, a, c[:2]),
        lambda x, m, a, c: (x.clone().index_fill_(1, torch.tensor([0]), float("nan")), m, a, c),
        lambda x, m, a, c: (x, m, a, c * float("inf")),
        lambda x, m, a, c: (x, m * 0.5, a, c),
    ],
)
def test_invalid_inputs_raise_value_error(mutate):
    head = _head()
    x, m, a, c = _batch()
    m[:, 0] = 1.0
    with pytest.raises(ValueError):
        head.components(*mutate(x, m, a, c))
