"""Frozen arm definitions for the four independent GRU corrections."""

from __future__ import annotations

from .prior_four_ab import CrossStitchCorrection, KalmanCorrection
from .prior_four_cd import CrossModalCorrection, LatticeCorrection

CS = dict(branch_dim=16, own_weight=0.9)
KF = dict(
    branch_dim=16,
    process_noise=0.05,
    observation_noise=1.0,
    initial_variance=1.0,
    clip_sigma=1.5,
    epsilon=1e-8,
)
CA = dict(embedding_dim=16, heads=2, history_windows=4)
LATTICE = dict(grid_size=4)

ARMS = {
    "A-CS": (CrossStitchCorrection, dict(CS, exchange=True)),
    "A-split": (CrossStitchCorrection, dict(CS, exchange=False)),
    "B-RKF": (KalmanCorrection, dict(KF, robust=True)),
    "B-KF": (KalmanCorrection, dict(KF, robust=False)),
    "C-CA": (CrossModalCorrection, dict(CA, isolate_target=True)),
    "C-all": (CrossModalCorrection, dict(CA, isolate_target=False)),
    "D-DLN": (LatticeCorrection, dict(LATTICE, monotone=True)),
    "D-free": (LatticeCorrection, dict(LATTICE, monotone=False)),
}
ARCHITECTURE = "prior_four_gru"
SCHEMA = "service-temporal-prior-four-v1"


def validate_arm(spec):
    if not isinstance(spec, dict) or set(spec) != {"arm", "parameters"}:
        raise ValueError("Expected a prior-four arm and its frozen parameters")
    arm, params = spec["arm"], spec["parameters"]
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError("Unknown prior-four arm")
    expected = ARMS[arm][1]
    if (
        not isinstance(params, dict)
        or set(params) != set(expected)
        or any(
            type(params[key]) is not type(value) or params[key] != value
            for key, value in expected.items()
        )
    ):
        raise ValueError(f"Parameters do not match the frozen contract for {arm}")


def make_correction(spec, hidden_dim):
    validate_arm(spec)
    factory, parameters = ARMS[spec["arm"]]
    if factory is CrossStitchCorrection:
        return factory(hidden_dim, **parameters)
    return factory(**parameters)
