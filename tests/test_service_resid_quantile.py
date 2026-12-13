import inspect

import numpy as np
import pytest
import torch

from src.service.modeling import resid_quantile
from src.service.modeling.resid_q90 import (
    N_FIELDS,
    Q90Reference,
    excess_from_bounds,
    excess_loss,
    score_b1,
)
from src.service.modeling.resid_quantile import (
    EMBEDDING_DIM,
    MLP_HIDDEN,
    TAU,
    ResidualQuantileNet,
    pinball_loss,
    predict_q90,
    quantile_excess_loss,
    score_quantile_b1,
    shuffle_hidden_within_service,
)

HIDDEN_DIM = 8
VOCABULARY = ["a", "b", "c"]


def _net(seed=0):
    torch.manual_seed(seed)
    return ResidualQuantileNet(VOCABULARY, HIDDEN_DIM)


def _windows(n_per_service=20, seed=0):
    rng = np.random.default_rng(seed)
    services = np.array([name for name in VOCABULARY for _ in range(n_per_service)])
    hidden = 3.0 * rng.standard_normal((len(services), HIDDEN_DIM))
    errors = rng.uniform(0.0, 2.0, size=(len(services), N_FIELDS))
    observed = np.ones(errors.shape, dtype=bool)
    return hidden, services, errors, observed


def test_constants_match_spec():
    assert EMBEDDING_DIM == 16
    assert MLP_HIDDEN == 64
    assert TAU == 0.9


def test_net_structure_follows_spec():
    net = _net()
    assert net.embedding.num_embeddings == len(VOCABULARY)
    assert net.embedding.embedding_dim == 16
    assert net.mlp[0].weight.shape == (64, 16 + HIDDEN_DIM)
    assert isinstance(net.mlp[1], torch.nn.ReLU)
    assert net.mlp[2].weight.shape == (N_FIELDS, 64)
    assert len(net.mlp) == 3


@pytest.mark.parametrize("scale", [1.0, 1e4, -1e4])
def test_softplus_output_is_nonnegative_and_finite(scale):
    net = _net()
    hidden = torch.full((5, HIDDEN_DIM), scale)
    out = net(hidden, torch.tensor([0, 1, 2, 0, 1]))
    assert out.shape == (5, N_FIELDS)
    assert torch.isfinite(out).all()
    assert (out >= 0).all()


def test_hidden_state_is_stop_gradient():
    net = _net()
    hidden = torch.randn(4, HIDDEN_DIM, requires_grad=True)
    net(hidden, torch.tensor([0, 1, 2, 0])).sum().backward()
    assert hidden.grad is None
    assert net.embedding.weight.grad is not None


def test_unknown_service_name_raises():
    net = _net()
    with pytest.raises(ValueError, match="unknown service"):
        net.encode_services(["a", "zzz"])
    np.testing.assert_array_equal(net.encode_services(["c", "a"]).numpy(), [2, 0])


@pytest.mark.parametrize("bad_index", [-1, len(VOCABULARY)])
def test_out_of_vocabulary_index_raises_instead_of_wrapping(bad_index):
    net = _net()
    with pytest.raises(ValueError, match="service index"):
        net(torch.zeros(1, HIDDEN_DIM), torch.tensor([bad_index]))


@pytest.mark.parametrize("vocabulary", [[], ["b", "a"], ["a", "a"], ["a", ""]])
def test_invalid_vocabulary_raises(vocabulary):
    with pytest.raises(ValueError, match="vocabulary"):
        ResidualQuantileNet(vocabulary, HIDDEN_DIM)


def test_hidden_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="hidden"):
        _net()(torch.zeros(2, HIDDEN_DIM + 1), torch.tensor([0, 1]))


def test_pinball_known_values():
    observed = torch.ones(1, 2, dtype=torch.bool)
    under = pinball_loss(torch.zeros(1, 2), torch.ones(1, 2), observed)
    over = pinball_loss(torch.ones(1, 2), torch.zeros(1, 2), observed)
    assert under.item() == pytest.approx(0.9)
    assert over.item() == pytest.approx(0.1)


def test_pinball_symmetric_at_median():
    observed = torch.ones(1, 1, dtype=torch.bool)
    low = pinball_loss(torch.zeros(1, 1), torch.full((1, 1), 2.0), observed, tau=0.5)
    high = pinball_loss(torch.full((1, 1), 2.0), torch.zeros(1, 1), observed, tau=0.5)
    assert low.item() == pytest.approx(1.0)
    assert high.item() == pytest.approx(low.item())


def test_pinball_is_zero_at_exact_prediction():
    target = torch.rand(3, N_FIELDS)
    loss = pinball_loss(target.clone(), target, torch.ones_like(target, dtype=torch.bool))
    assert loss.item() == 0.0


def test_pinball_normalises_by_observed_count_not_matrix_size():
    pred = torch.zeros(2, N_FIELDS)
    target = torch.zeros(2, N_FIELDS)
    observed = torch.zeros(2, N_FIELDS, dtype=torch.bool)
    target[0, 0], target[1, 3] = 1.0, 1.0
    observed[0, 0] = observed[1, 3] = True
    assert pinball_loss(pred, target, observed).item() == pytest.approx(0.9)


def test_pinball_unobserved_positions_get_no_gradient_even_with_nan_target():
    pred = torch.zeros(2, 3, requires_grad=True)
    target = torch.full((2, 3), float("nan"))
    observed = torch.zeros(2, 3, dtype=torch.bool)
    observed[0, 1] = observed[1, 2] = True
    # 目标低于预测时走 (tau-1) 分支；目标恰等于预测会落在 max 的并列点，梯度被平分而无意义。
    target[0, 1], target[1, 2] = 1.0, -1.0
    loss = pinball_loss(pred, target, observed)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(pred.grad).all()
    assert (pred.grad[~observed] == 0).all()
    assert pred.grad[0, 1].item() == pytest.approx(-0.9 / 2)
    assert pred.grad[1, 2].item() == pytest.approx(0.1 / 2)


def test_pinball_without_observations_is_zero_and_differentiable():
    pred = torch.ones(2, 3, requires_grad=True)
    loss = pinball_loss(pred, torch.ones(2, 3), torch.zeros(2, 3, dtype=torch.bool))
    loss.backward()
    assert loss.item() == 0.0
    assert (pred.grad == 0).all()


def test_pinball_rejects_bad_inputs():
    ok = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="shape"):
        pinball_loss(torch.zeros(2, 3), torch.zeros(2, 4), ok)
    with pytest.raises(ValueError, match="shape"):
        pinball_loss(torch.zeros(2, 3), torch.zeros(2, 3), ok.long())
    for tau in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="tau"):
            pinball_loss(torch.zeros(2, 3), torch.zeros(2, 3), ok, tau=tau)


def test_pinball_trains_towards_conditional_quantile():
    torch.manual_seed(0)
    target = torch.randn(4000, 1)
    pred = torch.zeros(1, 1, requires_grad=True)
    optimizer = torch.optim.Adam([pred], lr=0.05)
    observed = torch.ones(4000, 1, dtype=torch.bool)
    for _ in range(400):
        optimizer.zero_grad()
        pinball_loss(pred.expand(4000, 1), target, observed).backward()
        optimizer.step()
    assert pred.item() == pytest.approx(np.quantile(target.numpy(), 0.9), abs=0.1)


def test_shuffle_preserves_each_services_hidden_multiset():
    hidden, services, _, _ = _windows()
    shuffled, _ = shuffle_hidden_within_service(hidden, services, seed=7)
    for name in VOCABULARY:
        rows = services == name
        before = hidden[rows][np.lexsort(hidden[rows].T)]
        after = shuffled[rows][np.lexsort(shuffled[rows].T)]
        np.testing.assert_array_equal(before, after)


def test_shuffle_permutation_stays_inside_service_and_matches_hidden():
    hidden, services, _, _ = _windows()
    shuffled, perm = shuffle_hidden_within_service(hidden, services, seed=7)
    assert sorted(perm.tolist()) == list(range(len(services)))
    np.testing.assert_array_equal(services[perm], services)
    np.testing.assert_array_equal(shuffled, hidden[perm])


def test_shuffle_has_no_fixed_points_for_services_with_two_or_more_windows():
    _, services, _, _ = _windows(n_per_service=2)
    hidden = np.arange(len(services) * HIDDEN_DIM, dtype=float).reshape(len(services), -1)
    for seed in range(20):
        _, perm = shuffle_hidden_within_service(hidden, services, seed=seed)
        assert (perm != np.arange(len(services))).all()


def test_shuffle_singleton_service_stays_put_and_is_logged(caplog):
    services = np.array(["a", "a", "a", "solo"])
    hidden = np.arange(8, dtype=float).reshape(4, 2)
    with caplog.at_level("WARNING"):
        shuffled, perm = shuffle_hidden_within_service(hidden, services, seed=0)
    assert perm[3] == 3
    np.testing.assert_array_equal(shuffled[3], hidden[3])
    assert "solo" in caplog.text


def test_shuffle_is_reproducible_for_fixed_seed_and_varies_across_seeds():
    hidden, services, _, _ = _windows()
    _, first = shuffle_hidden_within_service(hidden, services, seed=3)
    _, again = shuffle_hidden_within_service(hidden, services, seed=3)
    _, other = shuffle_hidden_within_service(hidden, services, seed=4)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_shuffle_interleaved_rows_still_stay_within_service():
    hidden, services, _, _ = _windows(n_per_service=6)
    order = np.random.default_rng(1).permutation(len(services))
    hidden, services = hidden[order], services[order]
    _, perm = shuffle_hidden_within_service(hidden, services, seed=5)
    np.testing.assert_array_equal(services[perm], services)


def test_shuffle_does_not_mutate_input():
    hidden, services, _, _ = _windows()
    snapshot = hidden.copy()
    shuffle_hidden_within_service(hidden, services, seed=0)
    np.testing.assert_array_equal(hidden, snapshot)


def test_shuffle_rejects_bad_shapes():
    with pytest.raises(ValueError, match="shape"):
        shuffle_hidden_within_service(np.zeros((3, 2)), np.array(["a", "a"]), seed=0)
    with pytest.raises(ValueError, match="shape"):
        shuffle_hidden_within_service(np.zeros(3), np.array(["a"] * 3), seed=0)


def test_excess_from_bounds_matches_service_reference_path():
    errors, observed = np.random.default_rng(0).uniform(0, 2, (4, N_FIELDS)), np.ones(
        (4, N_FIELDS), bool
    )
    bound = np.linspace(0.2, 1.5, N_FIELDS)
    reference = Q90Reference(
        services=("a",),
        q90={"a": bound},
        counts={"a": np.full(N_FIELDS, 100)},
        global_q90=bound,
        floor=np.zeros(N_FIELDS),
    )
    np.testing.assert_array_equal(
        excess_from_bounds(errors, observed, np.tile(bound, (4, 1))),
        excess_loss(errors, observed, np.array(["a"] * 4), reference),
    )


def test_excess_from_bounds_rejects_bad_bounds():
    errors, observed = np.ones((2, N_FIELDS)), np.ones((2, N_FIELDS), bool)
    with pytest.raises(ValueError, match="shape"):
        excess_from_bounds(errors, observed, np.ones((3, N_FIELDS)))
    with pytest.raises(ValueError, match="finite"):
        excess_from_bounds(errors, observed, np.full((2, N_FIELDS), np.nan))


def test_quantile_excess_applies_floor_to_network_output():
    errors = np.full((1, N_FIELDS), 0.5)
    observed = np.ones((1, N_FIELDS), dtype=bool)
    floor = np.full(N_FIELDS, 0.2)
    qhat = np.zeros((1, N_FIELDS))
    qhat[0, 0] = 0.4
    out = quantile_excess_loss(qhat, errors, observed, floor)
    # 字段 0 用网络输出 0.4（超出 0.1），其余 11 个字段被下限 0.2 抬高（各超出 0.3）。
    np.testing.assert_allclose(out, [(0.1 + 11 * 0.3) / N_FIELDS])


def test_quantile_excess_rejects_bad_inputs():
    errors, observed = np.ones((2, N_FIELDS)), np.ones((2, N_FIELDS), bool)
    floor = np.full(N_FIELDS, 0.1)
    with pytest.raises(ValueError, match="shape"):
        quantile_excess_loss(np.ones((3, N_FIELDS)), errors, observed, floor)
    with pytest.raises(ValueError, match="shape"):
        quantile_excess_loss(np.ones((2, N_FIELDS)), errors, observed, floor[:5])
    with pytest.raises(ValueError, match="finite"):
        quantile_excess_loss(np.full((2, N_FIELDS), np.nan), errors, observed, floor)


def test_predict_q90_is_gradient_free_and_restores_training_mode():
    net = _net()
    net.train()
    hidden, services, _, _ = _windows(n_per_service=3)
    out = predict_q90(net, hidden, services)
    assert out.shape == (len(services), N_FIELDS)
    assert (out >= 0).all()
    assert net.training


def test_predict_q90_unknown_service_raises():
    with pytest.raises(ValueError, match="unknown service"):
        predict_q90(_net(), np.zeros((1, HIDDEN_DIM)), np.array(["zzz"]))


def test_c_and_d_share_one_scoring_function_and_differ_only_in_hidden_input():
    parameters = list(inspect.signature(score_quantile_b1).parameters)
    assert not {"arm", "variant", "shuffle", "seed"} & set(parameters)

    net = _net()
    hidden, services, errors, observed = _windows()
    availability = np.linspace(0.0, 1.0, len(services))
    floor = np.full(N_FIELDS, 1e-4)
    shuffled, _ = shuffle_hidden_within_service(hidden, services, seed=11)

    score_d = score_quantile_b1(net, hidden, services, errors, observed, availability, floor)
    score_c = score_quantile_b1(net, shuffled, services, errors, observed, availability, floor)

    manual_c = score_b1(
        quantile_excess_loss(predict_q90(net, shuffled, services), errors, observed, floor),
        availability,
    )
    np.testing.assert_array_equal(score_c, manual_c)
    assert not np.allclose(score_c, score_d)


def test_score_is_deterministic_for_fixed_weights():
    net = _net()
    hidden, services, errors, observed = _windows(n_per_service=4)
    availability = np.zeros(len(services))
    floor = np.full(N_FIELDS, 1e-4)
    first = score_quantile_b1(net, hidden, services, errors, observed, availability, floor)
    again = score_quantile_b1(net, hidden, services, errors, observed, availability, floor)
    np.testing.assert_array_equal(first, again)


def test_same_seed_gives_identical_network_initialisation():
    for left, right in zip(_net(5).state_dict().values(), _net(5).state_dict().values()):
        assert torch.equal(left, right)


def test_module_does_not_touch_a0_registration_path():
    assert not hasattr(resid_quantile, "temporal_model_metadata")
    assert not issubclass(ResidualQuantileNet, resid_quantile.torch.nn.GRU)
