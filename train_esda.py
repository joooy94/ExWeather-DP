import argparse
import json
import math
import random
from contextlib import ExitStack, nullcontext
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.func import functional_call
from torch.utils.data import DataLoader, Dataset


FEATURES = ["t2m", "d2m", "tcwv", "msl", "u10", "v10", "tp", "ssrd"]
TP_INDEX = FEATURES.index("tp")
SSRD_INDEX = FEATURES.index("ssrd")
SOURCE_REGION = "South_China"
TARGET_REGIONS = ["East_China", "North_China"]
MONTH_HOURS_2021 = [31 * 24, 28 * 24, 31 * 24, 30 * 24, 31 * 24, 30 * 24, 31 * 24, 31 * 24, 30 * 24, 31 * 24, 30 * 24, 31 * 24]
BACKBONES = ["cnn", "lstm", "gru", "transformer"]
LEGACY_VARIANTS = ["da", "meta", "esda"]
V3_VARIANTS = ["baseline", "evt", "incontext", "evt_incontext"]
ALL_VARIANTS = LEGACY_VARIANTS + V3_VARIANTS


@dataclass
class SplitRanges:
    train: tuple[int, int]
    meta: tuple[int, int]
    test: tuple[int, int]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def month_boundaries(hours_per_month: list[int]) -> list[int]:
    boundaries = [0]
    running = 0
    for hours in hours_per_month:
        running += hours
        boundaries.append(running)
    return boundaries


def get_split_ranges_2021() -> SplitRanges:
    # train: Jan-Aug, meta: Sep-Oct, test: Nov-Dec
    bounds = month_boundaries(MONTH_HOURS_2021)
    return SplitRanges(train=(bounds[0], bounds[8]), meta=(bounds[8], bounds[10]), test=(bounds[10], bounds[12]))


def parse_rain_thresholds(raw: str) -> list[float]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    return values


def threshold_key(value: float) -> str:
    return f"rain_{format(value, 'g').replace('.', 'p')}"


def detect_tp_scale_to_mm(tp_values: np.ndarray) -> float:
    """
    自动判断 tp 单位是否为 m。
    若 p99 < 1.0，通常是米，转换到 mm 需要乘 1000。
    """
    p99 = float(np.nanpercentile(tp_values, 99))
    return 1000.0 if p99 < 1.0 else 1.0


class FeatureNormalizer:
    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mean = None
        self.std = None

    @staticmethod
    def _log_transform(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[..., TP_INDEX] = np.log1p(np.clip(out[..., TP_INDEX], 0.0, None))
        out[..., SSRD_INDEX] = np.log1p(np.clip(out[..., SSRD_INDEX], 0.0, None))
        return out

    def fit(self, source_train_arr: np.ndarray) -> None:
        transformed = self._log_transform(source_train_arr)
        self.mean = transformed.mean(axis=(0, 1))
        self.std = transformed.std(axis=(0, 1))
        self.std = np.where(self.std < self.eps, 1.0, self.std)

    def transform(self, arr: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer must be fitted before transform.")
        transformed = self._log_transform(arr)
        return (transformed - self.mean) / self.std

    def inverse_tp(self, tp_normalized: np.ndarray) -> np.ndarray:
        tp_log = tp_normalized * self.std[TP_INDEX] + self.mean[TP_INDEX]
        return np.clip(np.expm1(tp_log), 0.0, None)


class RegionWindowDataset(Dataset):
    def __init__(
        self,
        arrays: list[np.ndarray],
        time_range: tuple[int, int],
        input_len: int,
        horizon: int,
        target_index: int,
        stride: int = 1,
        with_labels: bool = True,
        extreme_threshold: float | None = None,
        max_samples: int | None = None,
        seed: int = 42,
    ):
        self.arrays = arrays
        self.input_len = input_len
        self.horizon = horizon
        self.target_index = target_index
        self.with_labels = with_labels
        self.indices = self._build_indices(time_range, stride, extreme_threshold)
        if max_samples is not None and len(self.indices) > max_samples:
            rng = np.random.default_rng(seed)
            chosen = rng.choice(len(self.indices), size=max_samples, replace=False)
            self.indices = self.indices[chosen]

    def _build_indices(self, time_range: tuple[int, int], stride: int, extreme_threshold: float | None) -> np.ndarray:
        start, end = time_range
        rows = []
        for region_id, arr in enumerate(self.arrays):
            num_stations = arr.shape[0]
            valid_t = np.arange(start + self.input_len, end - self.horizon + 1, stride, dtype=np.int32)
            if valid_t.size == 0:
                continue
            for station_id in range(num_stations):
                station_t = valid_t
                if extreme_threshold is not None:
                    series = arr[station_id, :, self.target_index]
                    windows = np.lib.stride_tricks.sliding_window_view(series, self.horizon)
                    extreme_score = windows[valid_t].max(axis=1)
                    station_t = valid_t[extreme_score >= extreme_threshold]
                if station_t.size == 0:
                    continue
                block = np.column_stack(
                    [
                        np.full(station_t.shape[0], region_id, dtype=np.int32),
                        np.full(station_t.shape[0], station_id, dtype=np.int32),
                        station_t.astype(np.int32),
                    ]
                )
                rows.append(block)
        if not rows:
            return np.zeros((0, 3), dtype=np.int32)
        return np.concatenate(rows, axis=0)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int):
        region_id, station_id, t = self.indices[idx]
        arr = self.arrays[region_id]
        x = arr[station_id, t - self.input_len : t, :]
        if self.with_labels:
            y = arr[station_id, t : t + self.horizon, self.target_index]
        else:
            y = np.zeros((self.horizon,), dtype=np.float32)
        return torch.from_numpy(x).float(), torch.from_numpy(y).float(), torch.tensor(region_id, dtype=torch.long)


class InContextRetriever:
    def __init__(self, bank_x: torch.Tensor, bank_y: torch.Tensor, target_feature_idx: int):
        # bank_x: [N, T, F], bank_y: [N, H]
        self.bank_x = bank_x
        self.bank_y = bank_y
        self.target_feature_idx = target_feature_idx
        self.bank_embed = F.normalize(bank_x.mean(dim=1), dim=1)

    @classmethod
    def from_dataset(
        cls,
        dataset: RegionWindowDataset,
        target_feature_idx: int,
        max_bank_size: int,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        n = len(dataset)
        if n == 0:
            raise RuntimeError("Context bank dataset is empty.")
        select = min(max_bank_size, n)
        if select < n:
            chosen = rng.choice(n, size=select, replace=False)
        else:
            chosen = np.arange(n)

        xs = []
        ys = []
        for idx in chosen:
            x, y, _ = dataset[int(idx)]
            xs.append(x)
            ys.append(y)
        bank_x = torch.stack(xs, dim=0)
        bank_y = torch.stack(ys, dim=0)
        return cls(bank_x=bank_x, bank_y=bank_y, target_feature_idx=target_feature_idx)

    def to(self, device: torch.device):
        self.bank_x = self.bank_x.to(device)
        self.bank_y = self.bank_y.to(device)
        self.bank_embed = self.bank_embed.to(device)
        return self

    def build_prompted_inputs(self, x_target: torch.Tensor, k: int) -> torch.Tensor:
        # x_target: [B, T, F]
        if k <= 0:
            return x_target
        k = min(k, self.bank_x.shape[0])
        query = F.normalize(x_target.mean(dim=1), dim=1)
        sim = query @ self.bank_embed.transpose(0, 1)
        topk_idx = torch.topk(sim, k=k, dim=1).indices

        bsz, _, num_feat = x_target.shape
        horizon = self.bank_y.shape[1]
        prompted = []
        for i in range(bsz):
            parts = []
            for j in topk_idx[i]:
                ctx_x = self.bank_x[j]
                ctx_y = self.bank_y[j]
                y_tokens = torch.zeros((horizon, num_feat), dtype=x_target.dtype, device=x_target.device)
                y_tokens[:, self.target_feature_idx] = ctx_y
                parts.append(ctx_x)
                parts.append(y_tokens)
            parts.append(x_target[i])
            prompted.append(torch.cat(parts, dim=0))
        return torch.stack(prompted, dim=0)


class GradientReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReverseFn.apply(x, lambd)


class ESDARegressor(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        horizon: int,
        backbone: str = "gru",
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        dropout: float = 0.1,
        evt_xi_max: float = 0.3,
    ):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone}")
        if backbone == "transformer" and hidden_dim % transformer_heads != 0:
            raise ValueError("hidden_dim must be divisible by transformer_heads for transformer backbone.")

        self.backbone = backbone
        self.hidden_dim = hidden_dim
        self.evt_xi_max = evt_xi_max

        if backbone == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif backbone in {"lstm", "gru"}:
            rnn_cls = nn.LSTM if backbone == "lstm" else nn.GRU
            self.rnn = rnn_cls(
                input_size=in_features,
                hidden_size=hidden_dim,
                num_layers=2,
                dropout=dropout,
                batch_first=True,
            )
        else:
            self.input_proj = nn.Linear(in_features, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=transformer_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=transformer_layers)

        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, horizon),
        )
        self.evt_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, horizon * 3),
        )
        self.domain_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def _sinusoidal_positional_encoding(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        _, seq_len, hidden_dim = x.shape
        position = torch.arange(seq_len, device=x.device).unsqueeze(1)
        dim = torch.arange(hidden_dim, device=x.device).unsqueeze(0)
        exponent = (2 * (dim // 2)) / float(hidden_dim)
        angles = position / torch.pow(10000.0, exponent)

        pe = torch.zeros(seq_len, hidden_dim, device=x.device, dtype=x.dtype)
        pe[:, 0::2] = torch.sin(angles[:, 0::2])
        pe[:, 1::2] = torch.cos(angles[:, 1::2])
        return pe.unsqueeze(0)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, F]
        if self.backbone == "cnn":
            feat = self.encoder(x.transpose(1, 2))  # [B, H, T]
            h_last = feat[:, :, -1]
            h_dom = feat.mean(dim=-1)
            return h_last, h_dom

        if self.backbone in {"lstm", "gru"}:
            out, _ = self.rnn(x)  # [B, T, H]
            h_last = out[:, -1, :]
            h_dom = out.mean(dim=1)
            return h_last, h_dom

        z = self.input_proj(x)
        z = z + self._sinusoidal_positional_encoding(z)
        out = self.transformer(z)
        h_last = out[:, -1, :]
        h_dom = out.mean(dim=1)
        return h_last, h_dom

    def forward(self, x: torch.Tensor, grl_lambda: float = 1.0):
        h_reg, h_dom = self._encode(x)
        pred = self.reg_head(h_reg)
        if grl_lambda > 0:
            h_dom = grad_reverse(h_dom, grl_lambda)
        dom_logits = self.domain_head(h_dom)
        return pred, dom_logits

    def forward_evt(self, x: torch.Tensor):
        h_reg, _ = self._encode(x)
        raw = self.evt_head(h_reg).view(h_reg.shape[0], -1, 3)
        rain_logit = raw[:, :, 0]
        pos_mu = raw[:, :, 1]
        pos_sigma = F.softplus(raw[:, :, 2]) + 1e-4
        return rain_logit, pos_mu, pos_sigma


def domain_adv_loss(dom_src: torch.Tensor, dom_tgt: torch.Tensor) -> torch.Tensor:
    src_labels = torch.zeros(dom_src.shape[0], dtype=torch.long, device=dom_src.device)
    tgt_labels = torch.ones(dom_tgt.shape[0], dtype=torch.long, device=dom_tgt.device)
    return F.cross_entropy(dom_src, src_labels) + F.cross_entropy(dom_tgt, tgt_labels)


def second_order_context(model: ESDARegressor, device: torch.device):
    """
    Meta/ESDA 需要二阶梯度。
    - cuDNN RNN 不支持 double backward，RNN 时临时关 cuDNN。
    - CUDA SDPA 高性能后端常不支持二阶，Transformer 时强制走 math kernel。
    """
    stack = ExitStack()
    if device.type == "cuda":
        if model.backbone in {"lstm", "gru"}:
            stack.enter_context(torch.backends.cudnn.flags(enabled=False))
        if model.backbone == "transformer":
            stack.enter_context(
                torch.backends.cuda.sdp_kernel(
                    enable_flash=False,
                    enable_mem_efficient=False,
                    enable_math=True,
                )
            )
    else:
        stack.enter_context(nullcontext())
    return stack


def compute_meta_weights(
    model: ESDARegressor,
    x_src: torch.Tensor,
    y_src: torch.Tensor,
    x_meta: torch.Tensor,
    y_meta: torch.Tensor,
    inner_lr: float,
    use_adv: bool = False,
    x_tgt: torch.Tensor | None = None,
    lambda_adv: float = 0.0,
) -> torch.Tensor:
    named_params = OrderedDict((name, p) for name, p in model.named_parameters())

    with second_order_context(model, x_src.device):
        pred_src, dom_src = model(x_src, grl_lambda=1.0)
        src_loss_vec = F.mse_loss(pred_src, y_src, reduction="none").mean(dim=1)
        if use_adv:
            if x_tgt is None:
                raise ValueError("x_tgt must be provided when use_adv=True")
            _, dom_tgt = model(x_tgt, grl_lambda=1.0)
            adv_loss = domain_adv_loss(dom_src, dom_tgt)
        else:
            adv_loss = torch.tensor(0.0, device=x_src.device)

        eps = torch.zeros_like(src_loss_vec, requires_grad=True)
        inner_loss = torch.sum(eps * src_loss_vec) + lambda_adv * adv_loss
        grads = torch.autograd.grad(inner_loss, tuple(named_params.values()), create_graph=True, allow_unused=True)

        fast_params = OrderedDict()
        for (name, p), g in zip(named_params.items(), grads):
            if g is None:
                g = torch.zeros_like(p)
            fast_params[name] = p - inner_lr * g

        pred_meta, _ = functional_call(model, fast_params, (x_meta, 0.0))
        meta_loss = F.mse_loss(pred_meta, y_meta)
        grad_eps = torch.autograd.grad(meta_loss, eps, only_inputs=True)[0]

    weights = torch.relu(-grad_eps)
    weights_sum = torch.sum(weights)
    if float(weights_sum) <= 1e-12:
        weights = torch.full_like(weights, 1.0 / weights.numel())
    else:
        weights = weights / weights_sum
    return weights.detach()


def zi_two_stage_loss(
    y: torch.Tensor,
    rain_logit: torch.Tensor,
    pos_mu: torch.Tensor,
    pos_sigma: torch.Tensor,
    rain_threshold_norm: float,
    bce_weight: float = 1.0,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """
    Zero-inflated two-stage objective:
    1) Bernoulli event loss: rain / no-rain
    2) Conditional Gaussian NLL for rainy samples only
    y, rain_logit, pos_mu, pos_sigma: [B, H]
    """
    is_rain = (y > rain_threshold_norm).float()
    bce = F.binary_cross_entropy_with_logits(rain_logit, is_rain)

    # Gaussian NLL only on rainy positions
    diff = (y - pos_mu) / pos_sigma
    nll = 0.5 * diff * diff + torch.log(pos_sigma) + 0.5 * math.log(2.0 * math.pi)
    mask = is_rain
    denom = torch.clamp(mask.sum(), min=1.0)
    pos_nll = torch.sum(nll * mask) / denom

    return bce_weight * bce + pos_weight * pos_nll


def maybe_iter_next(loader_iter, loader):
    try:
        batch = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        batch = next(loader_iter)
    return batch, loader_iter


def csi_at_threshold(pred_flat: np.ndarray, true_flat: np.ndarray, threshold: float) -> float:
    pred_event = pred_flat >= threshold
    true_event = true_flat >= threshold
    hits = np.sum(pred_event & true_event)
    misses = np.sum(~pred_event & true_event)
    false_alarm = np.sum(pred_event & ~true_event)
    denom = hits + misses + false_alarm
    return float(hits / denom) if denom > 0 else math.nan


def compute_metric_bundle(
    pred_phys: np.ndarray,
    true_phys: np.ndarray,
    csi_thresholds: OrderedDict[str, float],
    csi_main_key: str,
) -> dict:
    diff = pred_phys - true_phys
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))

    true_flat = true_phys.reshape(-1)
    pred_flat = pred_phys.reshape(-1)

    csi_by_threshold = {}
    for key, threshold in csi_thresholds.items():
        csi_by_threshold[key] = csi_at_threshold(pred_flat, true_flat, threshold)

    main_threshold = csi_thresholds[csi_main_key]
    tail_mask = true_flat >= main_threshold
    if np.any(tail_mask):
        tail_rmse = float(np.sqrt(np.mean((pred_flat[tail_mask] - true_flat[tail_mask]) ** 2)))
    else:
        tail_rmse = math.nan

    true_anom = true_flat - np.mean(true_flat)
    pred_anom = pred_flat - np.mean(true_flat)
    anom_denom = float(np.sqrt(np.sum(true_anom**2) * np.sum(pred_anom**2)))
    acc = float(np.sum(true_anom * pred_anom) / anom_denom) if anom_denom > 0 else math.nan

    return {
        "rmse": rmse,
        "mae": mae,
        "tail_rmse": tail_rmse,
        "csi": csi_by_threshold[csi_main_key],
        "acc": acc,
        "tail_threshold": main_threshold,
        "csi_by_threshold": csi_by_threshold,
    }


def evaluate(
    model: ESDARegressor,
    loader: DataLoader,
    device: torch.device,
    normalizer: FeatureNormalizer,
    csi_thresholds: OrderedDict[str, float],
    csi_main_key: str,
    tp_scale_to_mm: float = 1.0,
    region_names: list[str] | None = None,
) -> dict:
    model.eval()
    preds = []
    trues = []
    region_ids = []

    with torch.no_grad():
        for x, y, rid in loader:
            x = x.to(device)
            y = y.to(device)
            pred, _ = model(x, grl_lambda=0.0)
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())
            region_ids.append(rid.cpu().numpy())

    if not preds:
        return {
            "rmse": math.nan,
            "mae": math.nan,
            "tail_rmse": math.nan,
            "csi": math.nan,
            "acc": math.nan,
            "tail_threshold": math.nan,
            "csi_by_threshold": {},
            "per_region": {},
        }

    pred_arr = np.concatenate(preds, axis=0)
    true_arr = np.concatenate(trues, axis=0)
    rid_arr = np.concatenate(region_ids, axis=0)

    pred_phys = normalizer.inverse_tp(pred_arr) * tp_scale_to_mm
    true_phys = normalizer.inverse_tp(true_arr) * tp_scale_to_mm
    overall = compute_metric_bundle(pred_phys, true_phys, csi_thresholds=csi_thresholds, csi_main_key=csi_main_key)

    per_region = {}
    if region_names is not None:
        for rid, name in enumerate(region_names):
            mask = rid_arr == rid
            if np.any(mask):
                per_region[name] = compute_metric_bundle(
                    pred_phys[mask],
                    true_phys[mask],
                    csi_thresholds=csi_thresholds,
                    csi_main_key=csi_main_key,
                )

    return {**overall, "per_region": per_region}


def evaluate_v3(
    model: ESDARegressor,
    loader: DataLoader,
    device: torch.device,
    normalizer: FeatureNormalizer,
    csi_thresholds: OrderedDict[str, float],
    csi_main_key: str,
    tp_scale_to_mm: float,
    use_evt: bool = False,
    use_incontext: bool = False,
    context_retriever: InContextRetriever | None = None,
    context_k: int = 0,
    rain_threshold_norm: float = 0.0,
    region_names: list[str] | None = None,
) -> dict:
    model.eval()
    preds = []
    trues = []
    region_ids = []

    with torch.no_grad():
        for x, y, rid in loader:
            x = x.to(device)
            y = y.to(device)
            if use_incontext:
                if context_retriever is None:
                    raise RuntimeError("use_incontext=True requires context_retriever")
                x = context_retriever.build_prompted_inputs(x, context_k)

            if use_evt:
                rain_logit, pos_mu, _ = model.forward_evt(x)
                rain_prob = torch.sigmoid(rain_logit)
                pos_mm = torch.from_numpy(normalizer.inverse_tp(pos_mu.detach().cpu().numpy())).to(x.device) * tp_scale_to_mm
                pred_mm = rain_prob * pos_mm
                true_mm = torch.from_numpy(normalizer.inverse_tp(y.detach().cpu().numpy())).to(x.device) * tp_scale_to_mm
                pred = pred_mm
                true = true_mm
            else:
                pred, _ = model(x, grl_lambda=0.0)
                true = y

            preds.append(pred.cpu().numpy())
            trues.append(true.cpu().numpy())
            region_ids.append(rid.cpu().numpy())

    if not preds:
        return {
            "rmse": math.nan,
            "mae": math.nan,
            "tail_rmse": math.nan,
            "csi": math.nan,
            "acc": math.nan,
            "tail_threshold": math.nan,
            "csi_by_threshold": {},
            "per_region": {},
        }

    pred_arr = np.concatenate(preds, axis=0)
    true_arr = np.concatenate(trues, axis=0)
    rid_arr = np.concatenate(region_ids, axis=0)

    if use_evt:
        pred_phys = pred_arr
        true_phys = true_arr
    else:
        pred_phys = normalizer.inverse_tp(pred_arr) * tp_scale_to_mm
        true_phys = normalizer.inverse_tp(true_arr) * tp_scale_to_mm
    overall = compute_metric_bundle(pred_phys, true_phys, csi_thresholds=csi_thresholds, csi_main_key=csi_main_key)

    per_region = {}
    if region_names is not None:
        for rid, name in enumerate(region_names):
            mask = rid_arr == rid
            if np.any(mask):
                per_region[name] = compute_metric_bundle(
                    pred_phys[mask],
                    true_phys[mask],
                    csi_thresholds=csi_thresholds,
                    csi_main_key=csi_main_key,
                )
    return {**overall, "per_region": per_region}


def build_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Train weather paradigms on station-level ERA5 matrices.")
    parser.add_argument("--data-dir", type=str, default="./processed_data")
    parser.add_argument("--variant", type=str, default="evt_incontext", choices=ALL_VARIANTS)
    parser.add_argument("--backbone", type=str, default="gru", choices=BACKBONES)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--input-len", type=int, default=168)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-adv", type=float, default=0.2)
    parser.add_argument("--meta-inner-lr", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csi-main-key", type=str, default="p95_train")
    parser.add_argument("--csi-rain-thresholds", type=str, default="0.1,1,5,10,20")
    parser.add_argument("--few-shot-samples", type=int, default=4096)
    parser.add_argument("--context-k", type=int, default=2)
    parser.add_argument("--context-bank-size", type=int, default=1024)
    parser.add_argument("--evt-xi-max", type=float, default=0.3)
    parser.add_argument("--rain-event-mm", type=float, default=0.1)
    parser.add_argument("--zi-bce-weight", type=float, default=1.0)
    parser.add_argument("--zi-pos-weight", type=float, default=1.0)
    parser.add_argument("--quick", action="store_true", help="Small-sample sanity run for local verification.")
    parser.add_argument("--save-json", type=str, default="./processed_data/train_metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = build_device(prefer_mps=True)
    print(f"[Info] device={device} variant={args.variant} backbone={args.backbone}")

    data_dir = Path(args.data_dir)
    source_path = data_dir / f"{SOURCE_REGION}_2021_matrix.npy"
    target_paths = [data_dir / f"{region}_2021_matrix.npy" for region in TARGET_REGIONS]
    if not source_path.exists():
        raise FileNotFoundError(f"Missing source data file: {source_path}")
    for p in target_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing target data file: {p}")

    source_raw = np.load(source_path).astype(np.float32)
    targets_raw = [np.load(p).astype(np.float32) for p in target_paths]

    splits = get_split_ranges_2021()
    source_train_raw = source_raw[:, splits.train[0] : splits.train[1], :]

    normalizer = FeatureNormalizer()
    normalizer.fit(source_train_raw)
    source = normalizer.transform(source_raw)
    targets = [normalizer.transform(arr) for arr in targets_raw]

    # 统一 tp 到毫米单位做阈值与 CSI 评估
    target_train_tp_raw = np.concatenate(
        [arr[:, splits.train[0] : splits.train[1], TP_INDEX] for arr in targets_raw],
        axis=0,
    ).reshape(-1)
    tp_scale_to_mm = detect_tp_scale_to_mm(target_train_tp_raw)
    train_tp_phys_mm = np.clip(target_train_tp_raw, 0.0, None) * tp_scale_to_mm
    rain_event_raw = args.rain_event_mm / tp_scale_to_mm
    rain_threshold_norm = float((np.log1p(rain_event_raw) - normalizer.mean[TP_INDEX]) / normalizer.std[TP_INDEX])

    csi_thresholds = OrderedDict()
    csi_thresholds["p90_train"] = float(np.percentile(train_tp_phys_mm, 90))
    csi_thresholds["p95_train"] = float(np.percentile(train_tp_phys_mm, 95))
    for value in parse_rain_thresholds(args.csi_rain_thresholds):
        csi_thresholds[threshold_key(value)] = float(value)
    if args.csi_main_key not in csi_thresholds:
        raise ValueError(f"--csi-main-key={args.csi_main_key} not found in thresholds {list(csi_thresholds.keys())}")

    max_test = 2048 if args.quick else None
    max_source = 4096 if args.quick else None
    max_meta = 1024 if args.quick else None
    max_target_unlabeled = 4096 if args.quick else None
    few_shot_samples = min(args.few_shot_samples, 2048) if args.quick else args.few_shot_samples
    context_bank_size = min(args.context_bank_size, 512) if args.quick else args.context_bank_size

    src_train_ds = RegionWindowDataset(
        arrays=[source],
        time_range=splits.train,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=True,
        max_samples=max_source,
        seed=args.seed,
    )
    src_meta_ds = RegionWindowDataset(
        arrays=[source],
        time_range=splits.meta,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=True,
        extreme_threshold=float(np.percentile(source[:, splits.train[0] : splits.train[1], TP_INDEX].reshape(-1), 95)),
        max_samples=max_meta,
        seed=args.seed,
    )
    tgt_train_unlabeled_ds = RegionWindowDataset(
        arrays=targets,
        time_range=splits.train,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=False,
        max_samples=max_target_unlabeled,
        seed=args.seed,
    )
    tgt_train_labeled_ds = RegionWindowDataset(
        arrays=targets,
        time_range=splits.train,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=True,
        max_samples=few_shot_samples,
        seed=args.seed,
    )
    tgt_test_ds = RegionWindowDataset(
        arrays=targets,
        time_range=splits.test,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=True,
        max_samples=max_test,
        seed=args.seed,
    )

    if len(tgt_test_ds) == 0:
        raise RuntimeError("Target test set is empty. Check split windows and input/horizon settings.")

    model = ESDARegressor(
        in_features=len(FEATURES),
        hidden_dim=args.hidden_dim,
        horizon=args.horizon,
        backbone=args.backbone,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        dropout=args.dropout,
        evt_xi_max=args.evt_xi_max,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history = {
        "config": vars(args),
        "device": str(device),
        "tp_scale_to_mm": tp_scale_to_mm,
        "rain_event_mm": args.rain_event_mm,
        "rain_threshold_norm": rain_threshold_norm,
        "dataset_sizes": {
            "src_train": len(src_train_ds),
            "src_meta": len(src_meta_ds),
            "tgt_train_unlabeled": len(tgt_train_unlabeled_ds),
            "tgt_train_labeled": len(tgt_train_labeled_ds),
            "tgt_test": len(tgt_test_ds),
        },
        "csi_thresholds": csi_thresholds,
        "epochs": [],
    }

    print(
        f"[Data] src_train={len(src_train_ds)} src_meta={len(src_meta_ds)} "
        f"tgt_train_unlabeled={len(tgt_train_unlabeled_ds)} tgt_train_labeled={len(tgt_train_labeled_ds)} "
        f"tgt_test={len(tgt_test_ds)} input_len={args.input_len} tp_scale={tp_scale_to_mm}"
    )

    if args.variant in LEGACY_VARIANTS:
        if len(src_train_ds) == 0 or len(tgt_train_unlabeled_ds) == 0:
            raise RuntimeError("Legacy variants require non-empty source/target-unlabeled training sets.")
        if args.variant in {"meta", "esda"} and len(src_meta_ds) == 0:
            raise RuntimeError("Meta dataset is empty for legacy meta/esda.")

        src_train_loader = DataLoader(src_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
        src_meta_loader = DataLoader(src_meta_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=False)
        tgt_train_loader = DataLoader(tgt_train_unlabeled_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=False)
        tgt_test_loader = DataLoader(tgt_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        needs_target = args.variant in {"da", "esda"}
        needs_meta = args.variant in {"meta", "esda"}

        for epoch in range(1, args.epochs + 1):
            model.train()
            src_iter = iter(src_train_loader)
            tgt_iter = iter(tgt_train_loader) if needs_target else None
            meta_iter = iter(src_meta_loader) if needs_meta else None

            step_losses = []
            num_steps = min(len(src_train_loader), len(tgt_train_loader)) if needs_target else len(src_train_loader)
            for _ in range(num_steps):
                (x_src, y_src, _), src_iter = maybe_iter_next(src_iter, src_train_loader)
                x_src = x_src.to(device)
                y_src = y_src.to(device)
                x_tgt = None
                if needs_target:
                    (x_tgt, _, _), tgt_iter = maybe_iter_next(tgt_iter, tgt_train_loader)
                    x_tgt = x_tgt.to(device)

                optimizer.zero_grad(set_to_none=True)
                pred_src, dom_src = model(x_src, grl_lambda=1.0)
                src_loss_vec = F.mse_loss(pred_src, y_src, reduction="none").mean(dim=1)
                src_loss = src_loss_vec.mean()

                if args.variant == "meta":
                    (x_meta, y_meta, _), meta_iter = maybe_iter_next(meta_iter, src_meta_loader)
                    x_meta = x_meta.to(device)
                    y_meta = y_meta.to(device)
                    weights = compute_meta_weights(
                        model=model,
                        x_src=x_src,
                        y_src=y_src,
                        x_meta=x_meta,
                        y_meta=y_meta,
                        inner_lr=args.meta_inner_lr,
                        use_adv=False,
                    )
                    total_loss = torch.sum(weights * src_loss_vec)
                elif args.variant == "da":
                    _, dom_tgt = model(x_tgt, grl_lambda=1.0)
                    total_loss = src_loss + args.lambda_adv * domain_adv_loss(dom_src, dom_tgt)
                else:  # legacy esda
                    _, dom_tgt = model(x_tgt, grl_lambda=1.0)
                    adv_loss = domain_adv_loss(dom_src, dom_tgt)
                    (x_meta, y_meta, _), meta_iter = maybe_iter_next(meta_iter, src_meta_loader)
                    x_meta = x_meta.to(device)
                    y_meta = y_meta.to(device)
                    weights = compute_meta_weights(
                        model=model,
                        x_src=x_src,
                        y_src=y_src,
                        x_meta=x_meta,
                        y_meta=y_meta,
                        inner_lr=args.meta_inner_lr,
                        use_adv=True,
                        x_tgt=x_tgt,
                        lambda_adv=args.lambda_adv,
                    )
                    total_loss = torch.sum(weights * src_loss_vec) + args.lambda_adv * adv_loss

                total_loss.backward()
                optimizer.step()
                step_losses.append(float(total_loss.detach().cpu().item()))

            eval_metrics = evaluate(
                model=model,
                loader=tgt_test_loader,
                device=device,
                normalizer=normalizer,
                csi_thresholds=csi_thresholds,
                csi_main_key=args.csi_main_key,
                tp_scale_to_mm=tp_scale_to_mm,
                region_names=TARGET_REGIONS,
            )
            epoch_log = {"epoch": epoch, "train_loss": float(np.mean(step_losses)), **eval_metrics}
            history["epochs"].append(epoch_log)
            print(
                f"[Epoch {epoch:02d}] loss={epoch_log['train_loss']:.4f} rmse={epoch_log['rmse']:.4f} "
                f"tail_rmse={epoch_log['tail_rmse']:.4f} csi({args.csi_main_key})={epoch_log['csi']:.4f}"
            )
    else:
        # V3 few-shot paradigms: baseline / evt / incontext / evt_incontext
        if len(tgt_train_labeled_ds) == 0:
            raise RuntimeError("V3 variants require non-empty few-shot labeled target training set.")
        if args.variant in {"incontext", "evt_incontext"} and len(src_train_ds) == 0:
            raise RuntimeError("In-context variants require non-empty source context set.")

        drop_last = len(tgt_train_labeled_ds) >= args.batch_size
        tgt_train_loader = DataLoader(
            tgt_train_labeled_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=drop_last,
        )
        tgt_test_loader = DataLoader(tgt_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        context_retriever = None
        use_incontext = args.variant in {"incontext", "evt_incontext"}
        use_evt = args.variant in {"evt", "evt_incontext"}
        if use_incontext:
            context_retriever = InContextRetriever.from_dataset(
                dataset=src_train_ds,
                target_feature_idx=TP_INDEX,
                max_bank_size=context_bank_size,
                seed=args.seed,
            ).to(device)

        for epoch in range(1, args.epochs + 1):
            model.train()
            step_losses = []
            for x_tgt, y_tgt, _ in tgt_train_loader:
                x_tgt = x_tgt.to(device)
                y_tgt = y_tgt.to(device)
                if use_incontext:
                    x_input = context_retriever.build_prompted_inputs(x_tgt, args.context_k)
                else:
                    x_input = x_tgt

                optimizer.zero_grad(set_to_none=True)
                if use_evt:
                    rain_logit, pos_mu, pos_sigma = model.forward_evt(x_input)
                    loss = zi_two_stage_loss(
                        y=y_tgt,
                        rain_logit=rain_logit,
                        pos_mu=pos_mu,
                        pos_sigma=pos_sigma,
                        rain_threshold_norm=rain_threshold_norm,
                        bce_weight=args.zi_bce_weight,
                        pos_weight=args.zi_pos_weight,
                    )
                else:
                    pred, _ = model(x_input, grl_lambda=0.0)
                    loss = F.mse_loss(pred, y_tgt)
                loss.backward()
                optimizer.step()
                step_losses.append(float(loss.detach().cpu().item()))

            eval_metrics = evaluate_v3(
                model=model,
                loader=tgt_test_loader,
                device=device,
                normalizer=normalizer,
                csi_thresholds=csi_thresholds,
                csi_main_key=args.csi_main_key,
                tp_scale_to_mm=tp_scale_to_mm,
                use_evt=use_evt,
                use_incontext=use_incontext,
                context_retriever=context_retriever,
                context_k=args.context_k,
                rain_threshold_norm=rain_threshold_norm,
                region_names=TARGET_REGIONS,
            )
            epoch_log = {"epoch": epoch, "train_loss": float(np.mean(step_losses)), **eval_metrics}
            history["epochs"].append(epoch_log)
            print(
                f"[Epoch {epoch:02d}] loss={epoch_log['train_loss']:.4f} rmse={epoch_log['rmse']:.4f} "
                f"tail_rmse={epoch_log['tail_rmse']:.4f} csi({args.csi_main_key})={epoch_log['csi']:.4f}"
            )

    save_path = Path(args.save_json)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"[Done] metrics saved to {save_path}")


if __name__ == "__main__":
    main()
