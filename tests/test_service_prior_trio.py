import pandas as pd
import pytest
import torch

from scripts.service_prior_trio_protocol import _compare_replay
from src.service.modeling.prior_trio import NEW_ARMS, TrioPredictor, inference_paths
from src.service.modeling.temporal import TemporalPredictor, prior_four_initial_sha256


@pytest.mark.parametrize("arm", NEW_ARMS)
def test_initial_backbone_paths_and_prior(arm):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        base = TemporalPredictor()
        expected_rng = torch.random.get_rng_state()
        torch.random.default_generator.manual_seed(7)
        candidate = TrioPredictor(arm, 7)
        assert torch.equal(torch.random.get_rng_state(), expected_rng)
        assert prior_four_initial_sha256(candidate) == prior_four_initial_sha256(base)
        context = torch.zeros(3, 4, 28)
        context[1:, :, 12:] = 1
        context[1:, :, :12] = torch.randn(2, 4, 12)
        prior = torch.randn(3, 3)
    expected = base(context, prior)
    full = candidate(context, prior)
    for prediction, reference in zip(full, expected):
        torch.testing.assert_close(prediction, reference, atol=0, rtol=0)

    def unexpected(*_args):
        raise AssertionError("Off must not execute the branch")

    with torch.no_grad():
        for parameter in candidate.correction.parameters():
            if parameter.requires_grad:
                parameter.add_(0.01)
        corrected = candidate(context, prior)
        for prediction, reference in zip(corrected, expected):
            torch.testing.assert_close(prediction[0], reference[0], atol=0, rtol=0)
        without_prior = candidate(context)
        torch.testing.assert_close(corrected[0], without_prior[0])
        torch.testing.assert_close(corrected[1], without_prior[1] + prior, atol=0, rtol=0)

    hook = candidate.correction.register_forward_pre_hook(unexpected)
    try:
        for prediction, reference in zip(
            candidate(context, prior, correction_mode="off"), expected
        ):
            torch.testing.assert_close(prediction, reference, atol=0, rtol=0)
        exported = candidate.export_backbone()
        assert all(not name.startswith("correction.") for name in exported.state_dict())
        for prediction, reference in zip(exported(context, prior), expected):
            torch.testing.assert_close(prediction, reference, atol=0, rtol=0)
    finally:
        hook.remove()


def test_refuses_unregistered_arms_seeds_modes_and_inputs():
    for arm, seed in [("A0", 7), ("L3-Off", 7), ("A-Single", 7.0), ("L3", 42)]:
        with pytest.raises(ValueError):
            TrioPredictor(arm, seed)
    with pytest.raises(ValueError):
        inference_paths("L3-Full")
    model = TrioPredictor("A-Single", 7)
    with pytest.raises(ValueError, match="path"):
        model(torch.zeros(1, 4, 28), correction_mode="stop")
    with pytest.raises(ValueError, match="numeric"):
        model(torch.zeros(1, 5, 28))


def test_anchor_replay_joins_by_id_without_allowing_drift():
    baseline = pd.DataFrame({"sample_id": ["a", "b"], "score": [0.09, 0.64]})
    _compare_replay(baseline.iloc[::-1], baseline, ["score"])
    with pytest.raises(AssertionError):
        _compare_replay(baseline.assign(sample_id=["b", "a"]), baseline, ["score"])
    with pytest.raises(AssertionError):
        _compare_replay(baseline.assign(score=[0.0900001, 0.64]), baseline, ["score"])
    with pytest.raises(ValueError):
        _compare_replay(baseline.assign(sample_id=["a", "a"]), baseline, ["score"])
