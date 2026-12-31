"""Normal-only causal forecasting with explicit modality availability targets."""

from __future__ import annotations

import hashlib
import logging
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.utils.seed import set_seed

from .availability import availability_prior_logits
from .neighbors import load_neighbors, neighbor_inputs, neighbors_sha256
from .paf import PAF_MODELS, _PafBase, verify_paf_metadata
from .prior_four import ARCHITECTURE as PRIOR_FOUR_ARCHITECTURE
from .prior_four import SCHEMA as PRIOR_FOUR_SCHEMA
from .prior_four import make_correction
from .training import EXECUTION, RESOURCE

LOGGER = logging.getLogger(__name__)


def temporal_inputs(
    prepared,
    context_windows: int = 4,
    *,
    sample_ids=None,
    availability_prior=None,
    text_embeddings=None,
    availability_prior_scope="per_service",
    text_control="actual",
    feature_mode="base",
):
    if text_control not in {"actual", "zero", "reverse_past"}:
        raise ValueError("Unsupported temporal text control")
    if text_control != "actual" and text_embeddings is None:
        raise ValueError("Temporal text control requires text embeddings")
    if feature_mode not in {"base", "multiscale"}:
        raise ValueError("Unsupported temporal feature mode")
    if type(context_windows) is not int or context_windows < 1:
        raise ValueError("Temporal context must have a positive integer length")
    if sample_ids is None:
        ids = sorted(prepared.sample_ids)
    else:
        ids = sorted(sample_ids)
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(prepared.sample_ids):
            raise ValueError("Temporal sample_ids must be a nonempty subset of prepared IDs")
    if text_embeddings is not None:
        text_embeddings = np.asarray(text_embeddings, dtype=np.float32)
        if (
            text_embeddings.ndim != 2
            or text_embeddings.shape[0] != len(ids)
            or not text_embeddings.shape[1]
        ):
            raise ValueError("Temporal text embeddings must have one vector per sample")
        if not np.isfinite(text_embeddings).all():
            raise ValueError("Temporal text embeddings must be finite")
        text_lookup = {sample_id: text_embeddings[index] for index, sample_id in enumerate(ids)}
        text_dim = text_embeddings.shape[1]
    else:
        text_lookup = {}
        text_dim = 0
    identity = prepared.identity.set_index("sample_id").loc[ids]
    splits = prepared.splits.set_index("sample_id").split.loc[ids]
    if identity.index.duplicated().any() or splits.isna().any():
        raise ValueError("Invalid temporal input identity or partition")
    numeric = prepared.numeric["values"].set_index("sample_id").loc[ids, RESOURCE + EXECUTION]
    masks = prepared.numeric["masks"].set_index("sample_id").loc[ids, RESOURCE + EXECUTION]
    statistics = prepared.logs["statistics"]
    if statistics["state_hash"] != prepared.provenance["log_statistics_state_hash"]:
        raise ValueError("Temporal log statistics binding mismatch")
    columns = statistics["feature_order"]
    if len(columns) != 4:
        raise ValueError("Temporal predictor requires four fixed log statistics")
    stats = statistics["values"].set_index("sample_id").loc[ids, columns]
    stat_mask_frame = statistics["masks"].set_index("sample_id").loc[ids, columns]
    for frame in [masks, stat_mask_frame]:
        if any(
            not pd.api.types.is_bool_dtype(frame[column]) or frame[column].isna().any()
            for column in frame
        ):
            raise ValueError("Temporal field masks must be nonnull booleans")
    stat_masks = stat_mask_frame.to_numpy(bool)
    log_mask = np.asarray([prepared.logs["masks"][sample_id] for sample_id in ids])
    if log_mask.dtype != bool:
        raise ValueError("Temporal log availability must be boolean")
    observed = np.concatenate([masks.to_numpy(bool), stat_masks & log_mask[:, None]], axis=1)
    values = np.concatenate([numeric.to_numpy(float), stats.to_numpy(float)], axis=1)
    values = np.where(observed, values, 0.0)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite observed temporal values")
    values = np.arcsinh(values).astype(np.float32)
    availability = np.stack(
        [masks[RESOURCE].any(axis=1), masks[EXECUTION].any(axis=1), log_mask], axis=1
    ).astype(np.float32)
    features = np.concatenate([values, observed.astype(np.float32), availability], axis=1)
    keys = [
        (row.case_id, row.canonical_service_id, partition, int(row.window_start_ms))
        for row, partition in zip(identity.itertuples(), splits)
    ]
    lookup = {key: index for index, key in enumerate(keys)}
    if len(lookup) != len(ids):
        raise ValueError("Duplicate temporal case/service/partition/window key")
    fit_ids = set(prepared.lists.fit)
    context = np.zeros((len(ids), context_windows, features.shape[1] + 1), dtype=np.float32)
    text_context = (
        np.zeros((len(ids), context_windows, text_dim), dtype=np.float32) if text_dim else None
    )
    history_ids = {}
    for index, (sample_id, key) in enumerate(zip(ids, keys)):
        case, service, partition, timestamp = key
        history = []
        for lag in range(1, context_windows + 1):
            previous = lookup.get((case, service, partition, timestamp - lag * 15000))
            if previous is None or (partition == "fit" and ids[previous] not in fit_ids):
                break
            context[index, context_windows - lag, :-1] = features[previous]
            context[index, context_windows - lag, -1] = 1.0
            if text_context is not None:
                text_context[index, context_windows - lag] = text_lookup[ids[previous]]
            history.append(ids[previous])
        history_ids[sample_id] = list(reversed(history))
    if feature_mode == "multiscale":
        if text_embeddings is not None:
            raise ValueError("Multiscale context requires numeric history only")
        base = torch.from_numpy(context)
        context = multiscale_context(base).numpy()
    text_control_summary = None
    if text_context is not None:
        original = text_context.copy()
        eligible = (context[..., -1] > 0) & (context[..., -2] > 0)
        if text_control == "zero":
            text_context.fill(0)
        elif text_control == "reverse_past":
            for index in range(len(ids)):
                positions = np.flatnonzero(eligible[index])
                text_context[index, positions] = text_context[index, positions[::-1]].copy()
        text_control_summary = dict(
            mode=text_control,
            total_windows=len(ids),
            windows_with_two_available_logs=int((eligible.sum(1) >= 2).sum()),
            changed_windows=int(np.any(original != text_context, axis=(1, 2)).sum()),
        )
    return dict(
        ids=ids,
        identity=identity.reset_index(),
        context=context,
        values=values,
        observed=observed,
        availability=availability,
        features=features,
        history_ids=history_ids,
        feature_order=RESOURCE + EXECUTION + columns,
        prior_logits=(
            availability_prior_logits(
                availability_prior, prepared, ids, scope=availability_prior_scope
            )
            if availability_prior is not None
            else np.zeros((len(ids), 3), dtype=np.float32)
        ),
        availability_prior=availability_prior,
        text_context=text_context,
        text_embedding_dim=text_dim,
        text_control_summary=text_control_summary,
    )


def latest_observed_values(context):
    if context.ndim != 3 or context.shape[-1] != 28:
        raise ValueError("Residual reference requires the fixed 28-field temporal context")
    reference = context.new_zeros((context.shape[0], 12))
    for position in range(context.shape[1]):
        valid = (context[:, position, 12:24] > 0) & (context[:, position, -1:] > 0)
        reference = torch.where(valid, context[:, position, :12], reference)
    return reference


def multiscale_context(context):
    if context.ndim != 3 or context.shape[-1] != 28:
        raise ValueError("Multiscale context requires 28 fields")
    values = context[..., :12]
    valid = (context[..., 12:24] > 0) & (context[..., -1:] > 0)
    additions = []
    for lag in [1, 2]:
        change = torch.zeros_like(values)
        paired = torch.zeros_like(valid)
        paired[:, lag:] = valid[:, lag:] & valid[:, :-lag]
        change[:, lag:] = ((values[:, lag:] - values[:, :-lag]) / lag).masked_fill(
            ~paired[:, lag:], 0
        )
        additions.extend([change, paired.to(context.dtype)])
    return torch.cat([context[..., :-1], *additions, context[..., -1:]], dim=-1)


class TemporalPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int = 28,
        hidden_dim: int = 32,
        text_dim: int = 0,
        value_prediction: str = "absolute",
    ):
        super().__init__()
        if value_prediction not in {"absolute", "past_observed_residual"}:
            raise ValueError("Unsupported temporal value prediction")
        if value_prediction == "past_observed_residual" and (input_dim != 28 or text_dim):
            raise ValueError("Residual candidate requires numeric/log-statistics context only")
        self.value_prediction = value_prediction
        if type(text_dim) is not int or text_dim < 0:
            raise ValueError("Temporal text dimension must be a nonnegative integer")
        self.text_dim = text_dim
        self.text_projection = nn.Linear(text_dim, 64, bias=False) if text_dim else None
        self.recurrent = nn.GRU(input_dim + (64 if text_dim else 0), hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 15)

    def forward(self, context, prior_logits=None, text_context=None):
        reference = (
            latest_observed_values(context)
            if self.value_prediction == "past_observed_residual"
            else None
        )
        if self.text_projection is not None:
            if (
                text_context is None
                or text_context.ndim != 3
                or text_context.shape[-1] != self.text_dim
            ):
                raise ValueError("Temporal text context must match configured text dimension")
            if text_context.shape[:2] != context.shape[:2]:
                raise ValueError("Temporal text context must match batch and history length")
            text_valid = (context[..., -1] > 0) & (context[..., -2] > 0)
            projected = self.text_projection(text_context).masked_fill(~text_valid[..., None], 0)
            context = torch.cat([context, projected], dim=-1)
        elif text_context is not None:
            raise ValueError("Temporal model is not configured for text context")
        _, hidden = self.recurrent(context)
        result = self.output(hidden[-1])
        logits = result[:, 12:]
        if prior_logits is not None:
            if prior_logits.shape != logits.shape:
                raise ValueError("Temporal prior logits must match batch and modalities")
            logits = logits + prior_logits
        prediction = result[:, :12]
        if reference is not None:
            prediction = prediction + reference
        return prediction, logits


class PriorFourPredictor(TemporalPredictor):
    architecture = PRIOR_FOUR_ARCHITECTURE

    def __init__(self, hidden_dim, correction, seed):
        super().__init__(hidden_dim=hidden_dim)
        self.correction_spec = {
            "arm": correction["arm"],
            "parameters": dict(correction["parameters"]),
        }
        # Keep the A0 initialization and the caller's RNG stream independent of the branch.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 1000)
            self.correction = make_correction(self.correction_spec, hidden_dim)

    def forward(self, context, prior_logits=None, text_context=None, correction_mode="full"):
        if text_context is not None:
            raise ValueError("Prior-four architectures accept numeric context only")
        if correction_mode not in {"full", "off", "stop"}:
            raise ValueError("Prior-four correction_mode must be one of: full, off, stop")
        if correction_mode != "full" and self.correction_spec["arm"] != "A-split":
            raise ValueError("Explicit prior-four correction modes require the A-split arm")
        _, hidden = self.recurrent(context)
        prediction = self.output(hidden[-1])
        if correction_mode == "off":
            value, logits = prediction[:, :12], prediction[:, 12:]
        else:
            correction_hidden = hidden[-1].detach() if correction_mode == "stop" else hidden[-1]
            dv, dl = self.correction(context, correction_hidden)
            value, logits = prediction[:, :12] + dv, prediction[:, 12:] + dl
        if prior_logits is not None:
            if prior_logits.shape != logits.shape:
                raise ValueError("Temporal prior logits must match batch and modalities")
            logits = logits + prior_logits
        return value, logits

    def export_backbone(self):
        device = next(self.parameters()).device
        dtype = self.recurrent.weight_ih_l0.dtype
        with torch.random.fork_rng(devices=[]):
            backbone = TemporalPredictor(
                input_dim=self.recurrent.input_size,
                hidden_dim=self.recurrent.hidden_size,
            ).to(device=device, dtype=dtype)
        backbone.load_state_dict(
            {
                name: tensor.detach().clone()
                for name, tensor in self.state_dict().items()
                if name.startswith(("recurrent.", "output."))
            }
        )
        return backbone

    def project_after_step(self):
        if self.correction_spec["arm"] == "D-DLN":
            self.correction.project_()


def paired_order_generator(seed, device):
    return torch.Generator(device=device).manual_seed(seed + 2000)


def prior_four_initial_sha256(model):
    hasher = hashlib.sha256()
    for prefix, module in (("recurrent", model.recurrent), ("output", model.output)):
        for name, tensor in module.state_dict().items():
            hasher.update(f"{prefix}.{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
            hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


GAF_CONDITION_DIM = 7


def gaf_condition(context, prior_logits=None):
    """GAF 条件向量 (B,7)：[先验概率(3), 最近有效历史窗的可用性(3), 有效窗数/长度]。"""
    if context.ndim != 3 or context.shape[-1] != 28:
        raise ValueError("GAF condition requires the fixed 28-field temporal context")
    batch, length, _ = context.shape
    if prior_logits is None:
        prior = context.new_zeros((batch, 3))
    else:
        if prior_logits.shape != (batch, 3):
            raise ValueError("GAF prior logits must match batch and modalities")
        prior = torch.sigmoid(prior_logits)
    valid = context[..., 27] > 0
    positions = torch.arange(length, device=context.device)
    latest = torch.where(valid, positions, positions.new_full((), -1)).amax(dim=1)
    has_valid = latest >= 0
    gathered = context[torch.arange(batch, device=context.device), latest.clamp_min(0), 24:27]
    latest_availability = gathered * has_valid[:, None].to(context.dtype)
    count = valid.sum(dim=1, keepdim=True).to(context.dtype) / length
    return torch.cat([prior, latest_availability, count], dim=-1)


def mean_gaf_condition(context, prior_logits=None):
    return gaf_condition(context, prior_logits).mean(dim=0)


class GAFPredictor(TemporalPredictor):
    architecture = "gaf_gru"

    def __init__(
        self,
        input_dim: int = 28,
        hidden_dim: int = 32,
        text_dim: int = 0,
        value_prediction: str = "absolute",
        condition_mode: str = "actual",
        constant_condition=None,
    ):
        if value_prediction != "absolute" or text_dim:
            raise ValueError("GAF supports absolute value prediction without text context only")
        if input_dim != 28:
            raise ValueError("GAF requires the fixed 28-field temporal context")
        if condition_mode not in {"actual", "constant"}:
            raise ValueError("Unsupported GAF condition mode")
        if (condition_mode == "constant") != (constant_condition is not None):
            raise ValueError("GAF constant condition is required for, and only for, constant mode")
        super().__init__(input_dim, hidden_dim, text_dim, value_prediction)
        self.condition_mode = condition_mode
        if constant_condition is not None:
            constant = torch.as_tensor(constant_condition, dtype=torch.float32).detach().clone()
            if constant.shape != (GAF_CONDITION_DIM,) or not torch.isfinite(constant).all():
                raise ValueError("GAF constant condition must be a finite vector of length 7")
            self.register_buffer("constant_condition", constant)
        self.film_gamma = nn.Linear(GAF_CONDITION_DIM, hidden_dim)
        self.film_beta = nn.Linear(GAF_CONDITION_DIM, hidden_dim)
        for layer in (self.film_gamma, self.film_beta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, context, prior_logits=None, text_context=None):
        if text_context is not None:
            raise ValueError("GAF does not support text context")
        if prior_logits is not None and prior_logits.shape != (len(context), 3):
            raise ValueError("Temporal prior logits must match batch and modalities")
        _, hidden = self.recurrent(context)
        state = hidden[-1]
        if self.condition_mode == "constant":
            condition = self.constant_condition.expand(len(context), GAF_CONDITION_DIM)
        else:
            condition = gaf_condition(context, prior_logits)
        modulated = state * (1 + self.film_gamma(condition)) + self.film_beta(condition)
        # FiLM 只调制数值头。可用性头必须保持「父类 + 服务先验」不变：否则模块会把
        # 「观测模式作条件」与「改写可用性判别」混在一起，B2 常量控制的解读也随之失效。
        # 条件只含历史窗与服务先验，不含当前窗观测，严格历史预测协议不变。
        prediction = self.output(modulated)[:, :12]
        logits = self.output(state)[:, 12:]
        if prior_logits is not None:
            logits = logits + prior_logits
        return prediction, logits


GPG_MODES = ("history", "same_window")
GPG_NEIGHBOR_DIM = 12
GPG_ENCODER_DIM = 16
GPG_GATE_BIAS_INIT = -2.0
_SHA256_HEX = frozenset("0123456789abcdef")


class GPGPredictor(TemporalPredictor):
    """图先验门控：邻居服务的可用性位只修正可用性 logit，数值路径与父类逐元素相同。"""

    architecture = "gpg_gru"

    def __init__(
        self,
        neighbor_mode: str,
        neighbors_sha256: str,
        input_dim: int = 28,
        hidden_dim: int = 32,
        text_dim: int = 0,
        value_prediction: str = "absolute",
    ):
        if value_prediction != "absolute" or text_dim:
            raise ValueError("GPG supports absolute value prediction without text context only")
        if input_dim != 28:
            raise ValueError("GPG requires the fixed 28-field temporal context")
        if neighbor_mode not in GPG_MODES:
            raise ValueError(
                f"Unsupported GPG neighbor mode {neighbor_mode!r}; expected {GPG_MODES}"
            )
        if (
            not isinstance(neighbors_sha256, str)
            or len(neighbors_sha256) != 64
            or not set(neighbors_sha256) <= _SHA256_HEX
        ):
            raise ValueError("GPG requires the neighbor file SHA256 as 64 lowercase hex digits")
        super().__init__(input_dim, hidden_dim, text_dim, value_prediction)
        self.neighbor_mode = neighbor_mode
        self.neighbors_sha256 = neighbors_sha256
        self.neighbor_encoder = nn.Linear(GPG_NEIGHBOR_DIM, GPG_ENCODER_DIM)
        self.gate = nn.Linear(hidden_dim + GPG_ENCODER_DIM, 3)
        self.correction = nn.Linear(GPG_ENCODER_DIM, 3)
        # 邻居信息只是可选补充，初始必须不扰动基线：校正分支零初始化使训练起点的前向与
        # 父类一致；门 bias=-2 使初期平均门值约 0.12，邻居分支只在有收益时才被放大。
        nn.init.constant_(self.gate.bias, GPG_GATE_BIAS_INIT)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self._last_gate = None

    @property
    def last_gate(self):
        return self._last_gate

    def architecture_metadata(self) -> dict:
        return dict(
            architecture=self.architecture,
            neighbor_mode=self.neighbor_mode,
            neighbors_sha256=self.neighbors_sha256,
            neighbor_dim=GPG_NEIGHBOR_DIM,
            encoder_dim=GPG_ENCODER_DIM,
            gate_bias_init=GPG_GATE_BIAS_INIT,
        )

    def forward(self, context, prior_logits=None, text_context=None, neighbor_features=None):
        if text_context is not None:
            raise ValueError("GPG does not support text context")
        if prior_logits is not None and prior_logits.shape != (len(context), 3):
            raise ValueError("Temporal prior logits must match batch and modalities")
        if neighbor_features is None:
            raise ValueError("GPG requires neighbor features")
        if neighbor_features.shape != (len(context), GPG_NEIGHBOR_DIM):
            raise ValueError("GPG neighbor features must have shape (batch, 12)")
        if neighbor_features.dtype != context.dtype:
            raise ValueError("GPG neighbor features must share the context dtype")
        if not torch.isfinite(neighbor_features).all():
            raise ValueError("GPG neighbor features must be finite")
        _, hidden = self.recurrent(context)
        state = hidden[-1]
        result = self.output(state)
        encoded = torch.relu(self.neighbor_encoder(neighbor_features))
        gate = torch.sigmoid(self.gate(torch.cat([state, encoded], dim=-1)))
        self._last_gate = gate.detach()
        logits = result[:, 12:]
        if prior_logits is not None:
            logits = logits + prior_logits
        logits = logits + gate * self.correction(encoded)
        return result[:, :12], logits


def verify_gpg_metadata(model: GPGPredictor, metadata: dict) -> None:
    """恢复 checkpoint 时核对邻居文件 SHA256 与时间口径；不一致即报错，不回退。"""
    expected = model.architecture_metadata()
    for key, value in expected.items():
        if key not in metadata:
            raise ValueError(f"GPG metadata lacks {key!r}")
        if metadata[key] != value:
            raise ValueError(
                f"GPG metadata mismatch for {key!r}: checkpoint={metadata[key]!r} model={value!r}"
            )


def temporal_loss(prediction, logits, values, observed, availability):
    targets = values.masked_fill(~observed, 0)
    residual = (prediction - targets).square().masked_fill(~observed, 0)
    value_loss = residual.sum(-1) / observed.sum(-1).clamp_min(1)
    availability_loss = nn.functional.binary_cross_entropy_with_logits(
        logits, availability, reduction="none"
    ).mean(-1)
    return value_loss + availability_loss, value_loss, availability_loss


class OplPredictor(TemporalPredictor):
    """A0 加一个 12 维观测掩码 Bernoulli 头（spec-v2 §5.1）；掩码 logit 只吃 GRU 隐状态。"""

    architecture = "opl_gru"

    def __init__(self, hidden_dim: int = 32):
        super().__init__(28, hidden_dim)
        self.mask_head = nn.Linear(hidden_dim, 12)

    def forward(self, context, prior_logits=None, text_context=None):
        hidden = []
        # 父类 forward 只回传 (prediction, logits)，不暴露隐状态；用 pre-hook 抓 output 层的输入
        # 即 h，避免为取 h 把 GRU 再跑一遍（那会让训练开销翻倍）。
        handle = self.output.register_forward_pre_hook(lambda module, args: hidden.append(args[0]))
        try:
            prediction, logits = super().forward(context, prior_logits, text_context)
        finally:
            handle.remove()
        return prediction, logits, self.mask_head(hidden[-1])

    def architecture_metadata(self) -> dict:
        return dict(
            architecture=self.architecture,
            parameter_count=sum(parameter.numel() for parameter in self.parameters()),
            mask_head=True,
        )


def opl_loss(prediction, logits, mask_logits, values, observed, availability):
    score, value_loss, availability_loss = temporal_loss(
        prediction, logits, values, observed, availability
    )
    mask_loss = nn.functional.binary_cross_entropy_with_logits(
        mask_logits, observed.to(mask_logits.dtype), reduction="none"
    ).mean(-1)
    return score + mask_loss, value_loss, availability_loss, mask_loss


def verify_opl_metadata(model: OplPredictor, metadata: dict) -> None:
    expected = model.architecture_metadata()
    mismatched = sorted(key for key, value in expected.items() if metadata.get(key) != value)
    if mismatched:
        raise ValueError(f"OPL checkpoint metadata mismatch: {mismatched}")


class MaskedARPredictor(TemporalPredictor):
    """Add a per-field AR(4) correction in the same coordinates as the GRU prediction."""

    architecture = "masked_ar_gru"

    def __init__(self, hidden_dim=32):
        super().__init__(28, hidden_dim)
        self.lag_weights = nn.Parameter(torch.zeros(4, 12))

    def _branch_history(self, context):
        observed = (context[..., 12:24] > 0) & (context[..., -1:] > 0)
        return context[..., :12].masked_fill(~observed, 0)

    def forward(self, context, prior_logits=None, text_context=None):
        if context.ndim != 3 or context.shape[1:] != (4, 28):
            raise ValueError("History correction requires four 28-field history windows")
        prediction, logits = super().forward(context, prior_logits, text_context)
        history = self._branch_history(context)
        return prediction + (history * self.lag_weights).sum(dim=1), logits


class UnorderedHistoryPredictor(MaskedARPredictor):
    """Remove lag order only from the added branch, not from the GRU input."""

    architecture = "unordered_history_gru"

    def _branch_history(self, context):
        return super()._branch_history(context).sort(dim=1).values


class RBFPredictor(TemporalPredictor):
    """Correct each GRU value prediction with four fixed unit-width Gaussians."""

    architecture = "rbf_gru"

    def __init__(self, hidden_dim=32):
        super().__init__(28, hidden_dim)
        self.register_buffer("centers", torch.tensor([-1.5, -0.5, 0.5, 1.5]), persistent=False)
        self.coefficients = nn.Parameter(torch.zeros(12, 4))

    def forward(self, context, prior_logits=None, text_context=None):
        if context.ndim != 3 or context.shape[1:] != (4, 28):
            raise ValueError("RBF correction requires four 28-field history windows")
        prediction, logits = super().forward(context, prior_logits, text_context)
        distance = prediction.unsqueeze(-1) - self.centers
        basis = torch.exp(-0.5 * distance.square())
        return prediction + (basis * self.coefficients).sum(dim=-1), logits


VALUE_CORRECTION_MODELS = {
    model.architecture: model
    for model in (MaskedARPredictor, RBFPredictor, UnorderedHistoryPredictor)
}
VALUE_CORRECTION_SCHEMAS = {
    "service-temporal-prior-masked-ar-v1": "masked_ar_gru",
    "service-temporal-prior-rbf-v1": "rbf_gru",
    "service-temporal-prior-unordered-history-v1": "unordered_history_gru",
}


class ServiceConditionedPredictor(TemporalPredictor):
    def __init__(self, service_vocabulary, hidden_dim=32):
        super().__init__(hidden_dim=hidden_dim)
        self.service_vocabulary = list(service_vocabulary)
        if self.service_vocabulary != sorted(set(self.service_vocabulary)):
            raise ValueError("Service vocabulary must be sorted and unique")
        self.service_bias = nn.Parameter(torch.zeros(len(self.service_vocabulary), 12))

    def forward(self, context, prior_logits=None, text_context=None, service_indices=None):
        prediction, logits = super().forward(context, prior_logits, text_context)
        if service_indices is None or service_indices.shape != (len(context),):
            raise ValueError("Service-conditioned predictor requires batch service indices")
        known = service_indices >= 0
        if known.any():
            prediction = prediction.clone()
            prediction[known] += self.service_bias[service_indices[known]]
        return prediction, logits


class ShortLongPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.short_recurrent = nn.GRU(28, 16, batch_first=True)
        self.long_recurrent = nn.GRU(28, 16, batch_first=True)
        self.output = nn.Linear(32, 15)

    def forward(self, context, prior_logits=None, text_context=None):
        if context.shape[1:] != (8, 28) or text_context is not None:
            raise ValueError("Short-long predictor requires eight numeric history windows")
        _, short = self.short_recurrent(context[:, -4:])
        _, long = self.long_recurrent(context)
        result = self.output(torch.cat([short[-1], long[-1]], dim=-1))
        logits = result[:, 12:]
        if prior_logits is not None:
            if prior_logits.shape != logits.shape:
                raise ValueError("Temporal prior logits must match batch and modalities")
            logits = logits + prior_logits
        return result[:, :12], logits


class GroupedPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=16):
        super().__init__()
        if input_dim != 28:
            raise ValueError("Grouped predictor requires 28 numeric history fields")
        self.groups = [(0, 3), (3, 8), (8, 12)]
        self.branches = nn.ModuleList(
            [
                nn.GRU(2 * (end - start) + 2, hidden_dim, batch_first=True)
                for start, end in self.groups
            ]
        )
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim * 3), nn.Sigmoid())
        self.output = nn.Linear(hidden_dim * 3, 15)

    def forward(self, context, prior_logits=None, text_context=None):
        if text_context is not None:
            raise ValueError("Grouped predictor does not support text context")
        states = []
        for modality, (branch, (start, end)) in enumerate(zip(self.branches, self.groups)):
            grouped = torch.cat(
                [
                    context[..., start:end],
                    context[..., 12 + start : 12 + end],
                    context[..., 24 + modality : 25 + modality],
                    context[..., -1:],
                ],
                dim=-1,
            )
            _, hidden = branch(grouped)
            states.append(hidden[-1])
        joined = torch.cat(states, dim=-1)
        result = self.output(joined * self.gate(joined))
        logits = result[:, 12:]
        if prior_logits is not None:
            logits = logits + prior_logits
        return result[:, :12], logits


def attach_neighbor_inputs(prepared, inputs, settings):
    """Add (N,12) neighbor features when the settings name a neighbor file.

    Without a neighbor file the original ``inputs`` object is returned untouched so that
    every pre-existing architecture sees exactly the same data as before.
    """
    path = settings.get("neighbor_file")
    mode = settings.get("neighbor_mode")
    if path is None and mode is None:
        return inputs
    if path is None or mode is None:
        raise ValueError("Neighbor inputs require both neighbor_file and neighbor_mode")
    if settings.get("architecture") != GPGPredictor.architecture:
        raise ValueError("Neighbor settings are only supported by the gpg_gru architecture")
    neighbors = load_neighbors(path)
    return {
        **inputs,
        "neighbor_features": neighbor_inputs(prepared, inputs, neighbors, mode),
        "neighbor_mode": mode,
        "neighbors_sha256": neighbors_sha256(path),
    }


def build_temporal_model(
    inputs, settings, service_vocabulary=None, *, fit_indices=None, constant_condition=None
):
    architecture = settings.get("architecture", "shared_gru")
    if architecture == PRIOR_FOUR_ARCHITECTURE:
        if (
            inputs["context"].shape[1:] != (4, 28)
            or inputs.get("text_embedding_dim", 0)
            or settings["hidden_dim"] != 32
            or settings.get("value_prediction", "absolute") != "absolute"
            or settings.get("paired_order") is not True
        ):
            raise ValueError("Prior four requires the paired absolute hidden32 numeric GRU")
        return PriorFourPredictor(settings["hidden_dim"], settings["correction"], settings["seed"])
    if architecture in VALUE_CORRECTION_MODELS:
        if inputs["context"].shape[1:] != (4, 28) or inputs.get("text_embedding_dim", 0):
            raise ValueError("Value correction requires four numeric history windows")
        if (
            settings["hidden_dim"] != 32
            or settings.get("value_prediction", "absolute") != "absolute"
        ):
            raise ValueError("Value correction requires the absolute hidden32 GRU")
        return VALUE_CORRECTION_MODELS[architecture](settings["hidden_dim"])
    if architecture == "service_bias_gru":
        if service_vocabulary is None:
            raise ValueError("Service-conditioned model requires a fit-only vocabulary")
        return ServiceConditionedPredictor(service_vocabulary, settings["hidden_dim"])
    if architecture == "short_long_gru":
        if inputs["context"].shape[1:] != (8, 28) or settings["hidden_dim"] != 16:
            raise ValueError("Short-long architecture requires eight windows and hidden16")
        return ShortLongPredictor()
    if architecture == "grouped_gru":
        if inputs.get("text_embedding_dim", 0):
            raise ValueError("Grouped predictor does not support text context")
        return GroupedPredictor(inputs["context"].shape[-1], settings["hidden_dim"])
    if architecture == GAFPredictor.architecture:
        condition_mode = settings.get("condition_mode")
        if condition_mode == "constant" and constant_condition is None:
            if fit_indices is None:
                raise ValueError("GAF constant condition needs fit indices or a stored vector")
            # 常量条件只能由 fit Normal 估计：B2 控制臂的目的是剔除「样本相关条件信息」，
            # 若混入校准/评价窗，常量本身就携带了评价数据的信息。
            constant_condition = mean_gaf_condition(
                torch.as_tensor(inputs["context"][fit_indices]),
                torch.as_tensor(inputs["prior_logits"][fit_indices]),
            )
        return GAFPredictor(
            inputs["context"].shape[-1],
            settings["hidden_dim"],
            inputs.get("text_embedding_dim", 0),
            value_prediction=settings.get("value_prediction", "absolute"),
            condition_mode=condition_mode,
            constant_condition=constant_condition,
        )
    if architecture == GPGPredictor.architecture:
        if inputs.get("neighbor_features") is None or inputs.get("neighbors_sha256") is None:
            raise ValueError("GPG requires neighbor inputs; call attach_neighbor_inputs first")
        if inputs.get("neighbor_mode") != settings.get("neighbor_mode"):
            raise ValueError("GPG neighbor inputs were built with a different neighbor mode")
        return GPGPredictor(
            settings["neighbor_mode"],
            inputs["neighbors_sha256"],
            inputs["context"].shape[-1],
            settings["hidden_dim"],
            inputs.get("text_embedding_dim", 0),
            value_prediction=settings.get("value_prediction", "absolute"),
        )
    if architecture == OplPredictor.architecture:
        if inputs["context"].shape[1:] != (4, 28) or inputs.get("text_embedding_dim", 0):
            raise ValueError("OPL requires four numeric history windows without text")
        if settings["hidden_dim"] != 32:
            raise ValueError("OPL requires hidden_dim 32")
        return OplPredictor(settings["hidden_dim"])
    if architecture in PAF_MODELS:
        if inputs["context"].shape[1:] != (4, 28) or inputs.get("text_embedding_dim", 0):
            raise ValueError("PAF requires four numeric history windows without text")
        if settings["hidden_dim"] != 32:
            raise ValueError("PAF requires hidden_dim 32")
        return PAF_MODELS[architecture]()
    if architecture != "shared_gru":
        raise ValueError("Unsupported temporal architecture")
    return TemporalPredictor(
        inputs["context"].shape[-1],
        settings["hidden_dim"],
        inputs.get("text_embedding_dim", 0),
        value_prediction=settings.get("value_prediction", "absolute"),
    )


def temporal_model_metadata(model):
    metadata = dict(
        architecture=(
            model.architecture
            if isinstance(
                model,
                (
                    PriorFourPredictor,
                    GAFPredictor,
                    GPGPredictor,
                    MaskedARPredictor,
                    RBFPredictor,
                    OplPredictor,
                    _PafBase,
                ),
            )
            else (
                "service_bias_gru"
                if isinstance(model, ServiceConditionedPredictor)
                else (
                    "short_long_gru"
                    if isinstance(model, ShortLongPredictor)
                    else "grouped_gru" if isinstance(model, GroupedPredictor) else "shared_gru"
                )
            )
        ),
        service_vocabulary=getattr(model, "service_vocabulary", []),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        service_bias_norm=(
            float(model.service_bias.detach().norm().cpu())
            if isinstance(model, ServiceConditionedPredictor)
            else None
        ),
        service_bias_norms=(
            dict(
                zip(
                    model.service_vocabulary, model.service_bias.detach().norm(dim=1).cpu().tolist()
                )
            )
            if isinstance(model, ServiceConditionedPredictor)
            else {}
        ),
    )
    if isinstance(model, GAFPredictor):
        metadata["condition_mode"] = model.condition_mode
        metadata["constant_condition"] = (
            model.constant_condition.detach().cpu().tolist()
            if model.condition_mode == "constant"
            else None
        )
    elif isinstance(model, PriorFourPredictor):
        metadata["correction"] = model.correction_spec
    elif isinstance(model, (GPGPredictor, OplPredictor, _PafBase)):
        metadata.update(model.architecture_metadata())
    return metadata


def restore_temporal_model(checkpoint, inputs, device="cpu"):
    config = checkpoint.get("config", {})
    config_settings = config.get("training", {})
    settings = checkpoint.get("settings", config_settings)
    metadata = checkpoint.get("architecture_metadata")
    architecture = settings.get("architecture", "shared_gru")
    configured_architecture = config_settings.get("architecture", "shared_gru")
    if (
        config_settings
        and (
            architecture in VALUE_CORRECTION_MODELS
            or configured_architecture in VALUE_CORRECTION_MODELS
        )
        and architecture != configured_architecture
    ):
        raise ValueError("Value correction checkpoint settings/config architecture mismatch")
    schema = config.get("schema_version")
    if (
        schema is not None
        and (schema in VALUE_CORRECTION_SCHEMAS or architecture in VALUE_CORRECTION_MODELS)
        and VALUE_CORRECTION_SCHEMAS.get(schema) != architecture
    ):
        raise ValueError("Value correction checkpoint schema/architecture mismatch")
    if architecture != "shared_gru" and (
        metadata is None or metadata.get("architecture") != architecture
    ):
        raise ValueError("Independent architecture checkpoint metadata mismatch")
    if (schema == PRIOR_FOUR_SCHEMA or architecture == PRIOR_FOUR_ARCHITECTURE) and (
        schema != PRIOR_FOUR_SCHEMA
        or architecture != PRIOR_FOUR_ARCHITECTURE
        or settings != config_settings
        or metadata.get("correction") != settings.get("correction")
    ):
        raise ValueError("Prior-four checkpoint protocol or arm mismatch")
    constant_condition = None
    if architecture == GAFPredictor.architecture:
        if metadata.get("condition_mode") != settings.get("condition_mode"):
            raise ValueError("GAF checkpoint condition_mode disagrees with its settings")
        if settings.get("condition_mode") == "constant":
            constant_condition = metadata.get("constant_condition")
            if constant_condition is None:
                raise ValueError("GAF checkpoint metadata lacks the constant condition")
    model = build_temporal_model(
        inputs,
        settings,
        metadata.get("service_vocabulary", []) if metadata else None,
        constant_condition=constant_condition,
    ).to(device)
    if isinstance(model, GPGPredictor):
        verify_gpg_metadata(model, metadata)
    if isinstance(model, OplPredictor):
        verify_opl_metadata(model, metadata)
    if isinstance(model, _PafBase):
        verify_paf_metadata(model, metadata)
    model.load_state_dict(checkpoint["model_state"])
    if isinstance(model, GAFPredictor) and model.condition_mode == "constant":
        stored = torch.as_tensor(metadata["constant_condition"], dtype=torch.float32)
        if not torch.equal(model.constant_condition.cpu(), stored):
            raise ValueError("GAF constant condition in state_dict disagrees with metadata")
    return model


def _paf_components(model, tensors):
    return model(
        tensors["context"],
        tensors["prior_logits"],
        tensors["values"],
        tensors["observed"],
        tensors["availability"],
    )


def _model_forward(model, inputs, tensors, selected, correction_mode=None):
    if correction_mode is not None:
        if not isinstance(model, PriorFourPredictor):
            raise ValueError("correction_mode is only supported by prior-four models")
        if correction_mode not in {"full", "off", "stop"}:
            raise ValueError("Prior-four correction_mode must be one of: full, off, stop")
    if isinstance(model, _PafBase):
        return _paf_components(model, tensors)
    extra = {}
    if isinstance(model, GPGPredictor):
        if "neighbor_features" not in tensors:
            raise ValueError("GPG forward requires neighbor features in the batch tensors")
        extra["neighbor_features"] = tensors["neighbor_features"]
    if isinstance(model, ServiceConditionedPredictor):
        lookup = {service: index for index, service in enumerate(model.service_vocabulary)}
        services = inputs["identity"].canonical_service_id.astype(str).to_numpy()
        extra["service_indices"] = torch.tensor(
            [lookup.get(services[index], -1) for index in selected],
            device=tensors["context"].device,
            dtype=torch.long,
        )
    if isinstance(model, PriorFourPredictor):
        return model(
            tensors["context"],
            tensors["prior_logits"],
            tensors.get("text_context"),
            correction_mode="full" if correction_mode is None else correction_mode,
            **extra,
        )
    return model(tensors["context"], tensors["prior_logits"], tensors.get("text_context"), **extra)


def _fit_indices(prepared, inputs):
    ids = sorted(prepared.lists.fit)
    labels = prepared.labels.set_index("sample_id").label.reindex(ids)
    splits = prepared.splits.set_index("sample_id").split.reindex(ids)
    if (
        not ids
        or len(ids) != len(set(ids))
        or not labels.eq(0).fillna(False).all()
        or not splits.eq("fit").all()
    ):
        raise ValueError("Temporal fitting requires nonempty known-normal frozen fit IDs")
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    return np.asarray([lookup[sample_id] for sample_id in ids], dtype=int)


def modulation_diagnostics(model, tensors, batch_size=1024):
    """Normal-only diagnostics of the GAF/GPG modules, computed on the given (fit) tensors.

    GAF: mean per-sample L2 norm of gamma(c) and beta(c) (the FiLM modulation actually
    applied to the numeric head). GPG: mean gate value and the share of gate values > 0.5.
    Other architectures have nothing to report.
    """
    count = len(tensors["context"])
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if isinstance(model, GAFPredictor):
                gamma, beta = [], []
                for start in range(0, count, batch_size):
                    context = tensors["context"][start : start + batch_size]
                    if model.condition_mode == "constant":
                        condition = model.constant_condition.expand(len(context), GAF_CONDITION_DIM)
                    else:
                        condition = gaf_condition(
                            context, tensors["prior_logits"][start : start + batch_size]
                        )
                    gamma.append(model.film_gamma(condition).norm(dim=1))
                    beta.append(model.film_beta(condition).norm(dim=1))
                return dict(
                    gaf_gamma_norm=float(torch.cat(gamma).mean()),
                    gaf_beta_norm=float(torch.cat(beta).mean()),
                )
            if isinstance(model, GPGPredictor):
                gates = []
                for start in range(0, count, batch_size):
                    window = slice(start, start + batch_size)
                    model(
                        tensors["context"][window],
                        tensors["prior_logits"][window],
                        neighbor_features=tensors["neighbor_features"][window],
                    )
                    gates.append(model.last_gate.flatten())
                gate = torch.cat(gates)
                return dict(
                    gpg_gate_mean=float(gate.mean()),
                    gpg_gate_open_rate=float((gate > 0.5).float().mean()),
                )
    finally:
        model.train(was_training)
    return {}


@torch.inference_mode(False)
def fit_gradient_diagnostics(model, inputs, tensors, selected, correction_mode=None):
    """Report numeric/BCE gradients of the fixed Normal fit probe without updating state."""
    recurrent = getattr(model, "recurrent", None)
    if recurrent is None:
        raise ValueError("Fit gradient diagnostics require a shared GRU recurrent module")
    device = next(model.parameters()).device
    previous_mode = recurrent.training
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        # fork_rng is needed because a diagnostic forward must not consume the training RNG;
        # train mode is still required for cuDNN GRU to retain intermediates for autograd.
        with torch.random.fork_rng(devices=devices):
            recurrent.train()
            with torch.enable_grad():
                output = _model_forward(model, inputs, tensors, selected, correction_mode)
                if isinstance(model, _PafBase):
                    raise ValueError("Fit gradient diagnostics do not support PAF models")
                if isinstance(model, OplPredictor):
                    prediction, logits, mask_logits = output
                    _, value_loss, availability_loss, _ = opl_loss(
                        prediction,
                        logits,
                        mask_logits,
                        tensors["values"],
                        tensors["observed"],
                        tensors["availability"],
                    )
                else:
                    prediction, logits = output
                    _, value_loss, availability_loss = temporal_loss(
                        prediction,
                        logits,
                        tensors["values"],
                        tensors["observed"],
                        tensors["availability"],
                    )
                parameters = tuple(recurrent.parameters())
                gradients = [
                    torch.autograd.grad(
                        loss.mean(),
                        parameters,
                        retain_graph=position == 0,
                        allow_unused=True,
                    )
                    for position, loss in enumerate((value_loss, availability_loss))
                ]
    finally:
        recurrent.train(previous_mode)

    flattened = []
    for gradients_for_loss in gradients:
        flattened.append(
            torch.cat(
                [
                    (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
                    for parameter, gradient in zip(parameters, gradients_for_loss)
                ]
            )
        )
    norms = [float(gradient.norm()) for gradient in flattened]
    cosine = float(torch.nn.functional.cosine_similarity(*flattened, dim=0)) if all(norms) else None
    return dict(
        fit_ids=[inputs["ids"][int(index)] for index in selected],
        value_loss=float(value_loss.mean().detach()),
        availability_loss=float(availability_loss.mean().detach()),
        shared_gru_gradient_norms=norms,
        shared_gru_gradient_cosine=cosine,
    )


def train_temporal(
    prepared,
    inputs,
    settings,
    progress=None,
    validation_ids=None,
    *,
    record_clip_rate=False,
    record_fit_gradients=False,
    model_factory=None,
):
    indices = _fit_indices(prepared, inputs)
    if validation_ids is not None:
        # G1 的验证集必须与拟合集不相交，否则逐 epoch 验证 NLL 不再能反映泛化。
        overlap = set(validation_ids) & set(prepared.lists.fit)
        if not validation_ids or overlap:
            raise ValueError("Validation IDs must be nonempty and disjoint from fit IDs")
    correction_mode = settings.get("correction_mode")
    if correction_mode == "off":
        raise ValueError("Prior-four training cannot use correction_mode='off'")
    set_seed(settings["seed"])
    device = torch.device(settings["device"])
    vocabulary = sorted(set(inputs["identity"].iloc[indices].canonical_service_id.astype(str)))
    model = (
        build_temporal_model(inputs, settings, vocabulary, fit_indices=indices)
        if model_factory is None
        else model_factory()
    ).to(device)
    paired = settings.get("paired_order") is True
    generator = paired_order_generator(settings["seed"], device) if paired else None
    fit_initial = prior_four_initial_sha256(model) if paired else None
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    tensors = {
        name: torch.as_tensor(inputs[name][indices], device=device)
        for name in ["context", "values", "observed", "availability", "prior_logits"]
    }
    if inputs.get("text_context") is not None:
        tensors["text_context"] = torch.as_tensor(inputs["text_context"][indices], device=device)
    if inputs.get("neighbor_features") is not None:
        tensors["neighbor_features"] = torch.as_tensor(
            inputs["neighbor_features"][indices], device=device
        )
    probe_size = min(128, len(indices))
    probe_indices = indices[:probe_size]
    probe_tensors = {name: tensor[:probe_size] for name, tensor in tensors.items()}
    history = []
    started = time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total = 0.0
        clipped = batches = 0
        order = torch.randperm(len(indices), device=device, generator=generator)
        for start in range(0, len(order), settings["batch_size"]):
            selected = order[start : start + settings["batch_size"]]
            batch = {name: tensor[selected] for name, tensor in tensors.items()}
            output = _model_forward(
                model,
                inputs,
                batch,
                indices[selected.cpu().numpy()],
                correction_mode=correction_mode,
            )
            if isinstance(model, _PafBase):
                loss = output["score"].mean()
            elif isinstance(model, OplPredictor):
                prediction, logits, mask_logits = output
                loss, _, _, _ = opl_loss(
                    prediction,
                    logits,
                    mask_logits,
                    tensors["values"][selected],
                    tensors["observed"][selected],
                    tensors["availability"][selected],
                )
                loss = loss.mean()
            else:
                prediction, logits = output
                loss, _, _ = temporal_loss(
                    prediction,
                    logits,
                    tensors["values"][selected],
                    tensors["observed"][selected],
                    tensors["availability"][selected],
                )
                loss = loss.mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite temporal training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
            )
            if record_clip_rate:
                clipped += int(norm > settings["gradient_clip"])
                batches += 1
            optimizer.step()
            if isinstance(model, PriorFourPredictor):
                model.project_after_step()
            total += float(loss.detach()) * len(selected)
        record = dict(
            epoch=epoch,
            mean_loss=total / len(indices),
            elapsed_seconds=time.perf_counter() - started,
        )
        if record_clip_rate:
            record["clip_rate"] = clipped / batches
        if record_fit_gradients:
            record["fit_gradients"] = fit_gradient_diagnostics(
                model,
                inputs,
                probe_tensors,
                probe_indices,
                correction_mode=correction_mode,
            )
        if paired:
            from .config import content_hash

            ordered_ids = [inputs["ids"][int(index)] for index in indices[order.cpu().numpy()]]
            record.update(
                initial_backbone_sha256=fit_initial,
                ordered_fit_ids_sha256=content_hash({"ids": ordered_ids}),
            )
        if validation_ids is not None:
            record["validation_nll"] = float(
                score_temporal(model, inputs, validation_ids).score.mean()
            )
        if isinstance(model, (GAFPredictor, GPGPredictor)):
            record["diagnostics"] = modulation_diagnostics(model, tensors)
        history.append(record)
        LOGGER.info(
            "Temporal epoch %s/%s loss=%.6f elapsed=%.2fs",
            epoch,
            settings["epochs"],
            record["mean_loss"],
            record["elapsed_seconds"],
        )
        if progress is not None:
            progress(record)
    return model, history


def score_temporal(model, inputs, ids, batch_size=256, *, correction_mode=None):
    if correction_mode is not None:
        if not isinstance(model, PriorFourPredictor):
            raise ValueError("correction_mode is only supported by prior-four models")
        if correction_mode not in {"full", "off", "stop"}:
            raise ValueError("Prior-four correction_mode must be one of: full, off, stop")
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    ids = sorted(ids)
    indices = [lookup[sample_id] for sample_id in ids]
    device = next(model.parameters()).device
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            tensors = {
                name: torch.as_tensor(inputs[name][selected], device=device)
                for name in ["context", "values", "observed", "availability", "prior_logits"]
            }
            if inputs.get("text_context") is not None:
                tensors["text_context"] = torch.as_tensor(
                    inputs["text_context"][selected], device=device
                )
            if inputs.get("neighbor_features") is not None:
                tensors["neighbor_features"] = torch.as_tensor(
                    inputs["neighbor_features"][selected], device=device
                )
            output = _model_forward(
                model, inputs, tensors, selected, correction_mode=correction_mode
            )
            if isinstance(model, _PafBase):
                components = [
                    output["score"],
                    output["nll_numeric"],
                    output["nll_binary"],
                    output["nll_binary"],
                    output["nll_numeric"],
                ]
            elif isinstance(model, OplPredictor):
                prediction, logits, mask_logits = output
                components = opl_loss(
                    prediction,
                    logits,
                    mask_logits,
                    tensors["values"],
                    tensors["observed"],
                    tensors["availability"],
                )
            else:
                prediction, logits = output
                components = temporal_loss(
                    prediction,
                    logits,
                    tensors["values"],
                    tensors["observed"],
                    tensors["availability"],
                )
            rows.extend(torch.stack(components, dim=1).cpu().tolist())
    width = 5 if isinstance(model, _PafBase) else 4 if isinstance(model, OplPredictor) else 3
    scores = np.asarray(rows, dtype=float).reshape(-1, width)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite temporal scores")
    frame = inputs["identity"].set_index("sample_id").loc[ids].reset_index()
    names = ["score", "value_loss", "availability_loss"]
    if width == 5:
        names += ["nll_binary", "nll_numeric"]
    elif width == 4:
        names += ["mask_loss"]
    frame[names] = scores
    if isinstance(model, ServiceConditionedPredictor):
        frame["service_conditioning_known"] = frame.canonical_service_id.astype(str).isin(
            model.service_vocabulary
        )
    return frame


def lag_features(inputs):
    parts = [inputs["context"].reshape(len(inputs["ids"]), -1), inputs["features"]]
    if inputs.get("text_context") is not None:
        parts.append(inputs["text_context"].reshape(len(inputs["ids"]), -1))
    if inputs.get("availability_prior") is not None:
        parts.append(inputs["prior_logits"])
    return np.concatenate(parts, axis=1)
