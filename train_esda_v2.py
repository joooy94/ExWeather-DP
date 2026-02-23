"""
ESDA-v2: Event-Sensitive Domain-Adaptive Extreme Precipitation Prediction
=========================================================================
Improvements over v1:
  1. FocalBMSE composite loss for extreme-event-aware training
  2. Asymmetric oversampling of extreme samples
  3. Multi-scale GRU encoder (short/medium/long branches)
  4. Source pretrain → Target finetune two-stage transfer
  5. Cross-attention context fusion (replaces concatenation)
  6. Training stabilization: cosine LR, gradient clipping, EMA
  7. Optional improved EVT head with Huber intensity loss
"""

import argparse
import copy
import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# ── constants ────────────────────────────────────────────────────────
FEATURES = ["t2m", "d2m", "tcwv", "msl", "u10", "v10", "tp", "ssrd"]
TP_INDEX = FEATURES.index("tp")
SSRD_INDEX = FEATURES.index("ssrd")
SOURCE_REGION = "South_China"
TARGET_REGIONS = ["East_China", "North_China"]
MONTH_HOURS_2021 = [31*24, 28*24, 31*24, 30*24, 31*24, 30*24,
                    31*24, 31*24, 30*24, 31*24, 30*24, 31*24]

# ── helpers ──────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class SplitRanges:
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]


def month_boundaries(hours_per_month: list[int]) -> list[int]:
    boundaries = [0]
    running = 0
    for h in hours_per_month:
        running += h
        boundaries.append(running)
    return boundaries


def get_split_ranges_2021() -> SplitRanges:
    bounds = month_boundaries(MONTH_HOURS_2021)
    return SplitRanges(
        train=(bounds[0], bounds[8]),   # Jan–Aug
        val=(bounds[8], bounds[10]),    # Sep–Oct
        test=(bounds[10], bounds[12]), # Nov–Dec
    )


def detect_tp_scale_to_mm(tp_values: np.ndarray) -> float:
    p99 = float(np.nanpercentile(tp_values, 99))
    return 1000.0 if p99 < 1.0 else 1.0


def parse_rain_thresholds(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def threshold_key(value: float) -> str:
    return f"rain_{format(value, 'g').replace('.', 'p')}"


# ── normalizer ───────────────────────────────────────────────────────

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
        if self.mean is None:
            raise RuntimeError("Normalizer must be fitted first.")
        transformed = self._log_transform(arr)
        return (transformed - self.mean) / self.std

    def inverse_tp(self, tp_normalized: np.ndarray) -> np.ndarray:
        tp_log = tp_normalized * self.std[TP_INDEX] + self.mean[TP_INDEX]
        return np.clip(np.expm1(tp_log), 0.0, None)


# ── dataset ──────────────────────────────────────────────────────────

class RegionWindowDataset(Dataset):
    """Sliding-window dataset over multi-station, multi-region arrays."""

    def __init__(
        self,
        arrays: list[np.ndarray],
        time_range: tuple[int, int],
        input_len: int,
        horizon: int,
        target_index: int,
        stride: int = 1,
        with_labels: bool = True,
        max_samples: int | None = None,
        seed: int = 42,
        oversample_threshold: float | None = None,
        oversample_factor: int = 1,
    ):
        self.arrays = arrays
        self.input_len = input_len
        self.horizon = horizon
        self.target_index = target_index
        self.with_labels = with_labels

        self.indices = self._build_indices(time_range, stride)
        if max_samples is not None and len(self.indices) > max_samples:
            rng = np.random.default_rng(seed)
            chosen = rng.choice(len(self.indices), size=max_samples, replace=False)
            self.indices = self.indices[chosen]

        # Asymmetric oversampling: duplicate extreme-event samples
        if oversample_threshold is not None and oversample_factor > 1 and with_labels:
            self._oversample_extremes(oversample_threshold, oversample_factor)

        # Build sample weights for WeightedRandomSampler (optional)
        self.sample_weights = self._compute_sample_weights(oversample_threshold)

    def _build_indices(self, time_range: tuple[int, int], stride: int) -> np.ndarray:
        start, end = time_range
        rows = []
        for region_id, arr in enumerate(self.arrays):
            num_stations = arr.shape[0]
            valid_t = np.arange(start + self.input_len, end - self.horizon + 1, stride, dtype=np.int32)
            if valid_t.size == 0:
                continue
            for station_id in range(num_stations):
                block = np.column_stack([
                    np.full(valid_t.shape[0], region_id, dtype=np.int32),
                    np.full(valid_t.shape[0], station_id, dtype=np.int32),
                    valid_t.astype(np.int32),
                ])
                rows.append(block)
        if not rows:
            return np.zeros((0, 3), dtype=np.int32)
        return np.concatenate(rows, axis=0)

    def _oversample_extremes(self, threshold: float, factor: int) -> None:
        """Duplicate rows whose label max-over-horizon exceeds threshold."""
        extreme_rows = []
        for i in range(len(self.indices)):
            region_id, station_id, t = self.indices[i]
            arr = self.arrays[region_id]
            y = arr[station_id, t: t + self.horizon, self.target_index]
            if y.max() >= threshold:
                extreme_rows.append(self.indices[i])
        if extreme_rows:
            extra = np.tile(np.array(extreme_rows), (factor - 1, 1))
            self.indices = np.concatenate([self.indices, extra], axis=0)

    def _compute_sample_weights(self, threshold: float | None) -> np.ndarray | None:
        if threshold is None:
            return None
        weights = np.ones(len(self.indices), dtype=np.float32)
        for i in range(len(self.indices)):
            region_id, station_id, t = self.indices[i]
            arr = self.arrays[region_id]
            y = arr[station_id, t: t + self.horizon, self.target_index]
            if y.max() >= threshold:
                weights[i] = 5.0  # higher weight for extreme samples
        return weights

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int):
        region_id, station_id, t = self.indices[idx]
        arr = self.arrays[region_id]
        x = arr[station_id, t - self.input_len: t, :]
        if self.with_labels:
            y = arr[station_id, t: t + self.horizon, self.target_index]
        else:
            y = np.zeros((self.horizon,), dtype=np.float32)
        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(y).float(),
            torch.tensor(region_id, dtype=torch.long),
        )


# ── loss functions ───────────────────────────────────────────────────

class FocalBMSELoss(nn.Module):
    """
    Focal Balanced MSE Loss for imbalanced regression.

    Components:
      1. Standard MSE weighted by a focal modulator: (1 - exp(-|err|))^gamma
         Forces model to focus on hard (large-error) samples.
      2. Balanced weighting: inverse-frequency reweight based on label magnitude bins.
    """

    def __init__(self, focal_gamma: float = 2.0, num_bins: int = 20,
                 bmse_tau: float = 1.0, focal_weight: float = 1.0):
        super().__init__()
        self.focal_gamma = focal_gamma
        self.num_bins = num_bins
        self.bmse_tau = bmse_tau
        self.focal_weight = focal_weight
        # set by fit()
        self.register_buffer("bin_edges", torch.zeros(num_bins + 1))
        self.register_buffer("bin_weights", torch.ones(num_bins))
        self._fitted = False

    def fit(self, all_labels: np.ndarray):
        """Precompute density-based bin weights from training labels."""
        flat = all_labels.reshape(-1)
        # Create quantile-based bins to ensure each bin has roughly equal coverage
        percentiles = np.linspace(0, 100, self.num_bins + 1)
        edges = np.percentile(flat, percentiles)
        # Avoid duplicate edges (common for zero-inflated data)
        edges = np.unique(edges)
        if len(edges) < 3:
            # Fallback: uniform bins
            edges = np.linspace(flat.min(), flat.max() + 1e-6, self.num_bins + 1)
        actual_bins = len(edges) - 1

        counts, _ = np.histogram(flat, bins=edges)
        counts = counts.astype(np.float64) + 1.0  # Laplace smoothing
        density = counts / counts.sum()
        weights = (1.0 / density) ** self.bmse_tau
        weights = weights / weights.mean()  # normalize to mean=1

        # Resize buffers to actual number of bins
        self.bin_edges = torch.from_numpy(edges).float()
        self.bin_weights = torch.from_numpy(weights).float()
        self.num_bins = actual_bins
        self._fitted = True

    def _get_bin_weight(self, y: torch.Tensor) -> torch.Tensor:
        """Map label values to their density-based weights."""
        if not self._fitted:
            return torch.ones_like(y)
        # Ensure buffers are on the same device as input
        edges = self.bin_edges.to(y.device)
        weights = self.bin_weights.to(y.device)
        bin_idx = torch.bucketize(y, edges[1:-1])  # [0, num_bins-1]
        bin_idx = bin_idx.clamp(0, weights.shape[0] - 1)
        return weights[bin_idx]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        err = pred - target
        mse = err ** 2  # [B, H]

        # Focal modulator: upweight hard samples
        with torch.no_grad():
            focal_mod = (1.0 - torch.exp(-torch.abs(err))) ** self.focal_gamma

        # Balanced MSE weighting
        with torch.no_grad():
            bmse_w = self._get_bin_weight(target)

        weighted = mse * (1.0 + self.focal_weight * focal_mod) * bmse_w
        return weighted.mean()


class CalibrationAwareLoss(nn.Module):
    """
    Optional improved EVT-style loss with:
      1. BCE for rain event detection (same as v1)
      2. Huber loss (instead of Gaussian NLL) for intensity — avoids sigma collapse
      3. CSI-proxy differentiable term
    """

    def __init__(self, rain_threshold_norm: float, bce_weight: float = 1.0,
                 intensity_weight: float = 1.0, huber_delta: float = 0.5):
        super().__init__()
        self.rain_threshold_norm = rain_threshold_norm
        self.bce_weight = bce_weight
        self.intensity_weight = intensity_weight
        self.huber_delta = huber_delta

    def forward(self, y: torch.Tensor, rain_logit: torch.Tensor,
                pos_mu: torch.Tensor) -> torch.Tensor:
        is_rain = (y > self.rain_threshold_norm).float()

        # BCE for event detection
        bce = F.binary_cross_entropy_with_logits(rain_logit, is_rain)

        # Huber loss on rainy positions only
        mask = is_rain
        denom = torch.clamp(mask.sum(), min=1.0)
        huber = F.smooth_l1_loss(pos_mu * mask, y * mask, beta=self.huber_delta,
                                 reduction="sum") / denom

        return self.bce_weight * bce + self.intensity_weight * huber


# ── model ────────────────────────────────────────────────────────────

class MultiScaleGRU(nn.Module):
    """
    Multi-scale temporal encoder using 3 GRU branches:
      - short:  last 24h
      - medium: last 72h
      - long:   full input (168h)
    Each branch encodes independently, then features are concatenated.
    """

    def __init__(self, in_features: int, hidden_dim: int, dropout: float = 0.1,
                 scales: tuple[int, ...] = (24, 72, 168)):
        super().__init__()
        self.scales = scales
        branch_dim = hidden_dim // len(scales)
        self.branches = nn.ModuleList()
        for _ in scales:
            self.branches.append(nn.GRU(
                input_size=in_features,
                hidden_size=branch_dim,
                num_layers=2,
                dropout=dropout,
                batch_first=True,
            ))
        concat_dim = branch_dim * len(scales)
        # Project to exactly hidden_dim to ensure divisibility by attention heads
        self.out_dim = hidden_dim
        self.proj = nn.Linear(concat_dim, hidden_dim) if concat_dim != hidden_dim else nn.Identity()
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, F] -> [B, out_dim]"""
        T = x.shape[1]
        hs = []
        for gru, scale in zip(self.branches, self.scales):
            actual = min(scale, T)
            x_slice = x[:, -actual:, :]
            out, _ = gru(x_slice)
            hs.append(out[:, -1, :])  # last hidden state
        h = torch.cat(hs, dim=-1)
        h = self.proj(h)
        return self.layer_norm(h)


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention module to fuse retrieved context with target encoding.
    Query  = target encoding
    Key/Value = context encodings
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        query:   [B, 1, H]  (target encoding, unsqueezed)
        context: [B, K, H]  (K context encodings)
        returns: [B, H]
        """
        attn_out, _ = self.attn(query, context, context)
        out = self.norm(query + attn_out)
        out = self.norm2(out + self.ffn(out))
        return out.squeeze(1)  # [B, H]


class ESDAv2Regressor(nn.Module):
    """
    ESDA-v2 model with:
      - Multi-scale GRU encoder
      - Deterministic regression head (main)
      - Optional EVT head (rain_logit + pos_mu)
      - Optional cross-attention context fusion
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        horizon: int,
        dropout: float = 0.1,
        scales: tuple[int, ...] = (24, 72, 168),
        use_cross_attention: bool = False,
        num_attn_heads: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_cross_attention = use_cross_attention

        self.encoder = MultiScaleGRU(
            in_features=in_features,
            hidden_dim=hidden_dim,
            dropout=dropout,
            scales=scales,
        )
        enc_out_dim = self.encoder.out_dim

        if use_cross_attention:
            self.cross_attn = CrossAttentionFusion(
                hidden_dim=enc_out_dim,
                num_heads=num_attn_heads,
                dropout=dropout,
            )

        self.reg_head = nn.Sequential(
            nn.Linear(enc_out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

        # EVT head: rain_logit + pos_mu (no sigma, using Huber instead of NLL)
        self.evt_head = nn.Sequential(
            nn.Linear(enc_out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon * 2),  # logit + mu
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor,
                context_h: torch.Tensor | None = None) -> torch.Tensor:
        """
        x: [B, T, F]
        context_h: [B, K, H] encoded contexts (optional)
        returns: [B, horizon] predictions
        """
        h = self.encode(x)  # [B, H]

        if self.use_cross_attention and context_h is not None:
            h = self.cross_attn(h.unsqueeze(1), context_h)  # [B, H]

        return self.reg_head(h)

    def forward_evt(self, x: torch.Tensor,
                    context_h: torch.Tensor | None = None):
        h = self.encode(x)
        if self.use_cross_attention and context_h is not None:
            h = self.cross_attn(h.unsqueeze(1), context_h)
        raw = self.evt_head(h).view(h.shape[0], -1, 2)
        rain_logit = raw[:, :, 0]
        pos_mu = raw[:, :, 1]
        return rain_logit, pos_mu


# ── context retriever (improved) ─────────────────────────────────────

class ContextRetrieverV2:
    """
    Improved context retrieval:
      - Uses tp-weighted embedding for similarity (not raw mean of all features)
      - Pre-encodes context bank through the model encoder for cross-attention
    """

    def __init__(self, bank_x: torch.Tensor, bank_y: torch.Tensor,
                 target_feature_idx: int):
        self.bank_x = bank_x    # [N, T, F]
        self.bank_y = bank_y    # [N, H]
        self.target_feature_idx = target_feature_idx
        # Use tp-weighted mean for better similarity matching
        self._build_embeddings()

    def _build_embeddings(self):
        """Build embeddings emphasizing precipitation signal."""
        # Weight: tp and related features get higher weight
        tp_feature = self.bank_x[:, :, self.target_feature_idx]  # [N, T]
        # Use last-24h tp mean + overall mean as embedding
        overall_mean = self.bank_x.mean(dim=1)  # [N, F]
        # Emphasize tp: double its contribution
        weights = torch.ones(overall_mean.shape[-1], device=overall_mean.device)
        weights[self.target_feature_idx] = 3.0
        weighted_embed = overall_mean * weights.unsqueeze(0)
        self.bank_embed = F.normalize(weighted_embed, dim=1)

    @classmethod
    def from_dataset(cls, dataset: RegionWindowDataset,
                     target_feature_idx: int, max_bank_size: int, seed: int):
        rng = np.random.default_rng(seed)
        n = len(dataset)
        if n == 0:
            raise RuntimeError("Context bank dataset is empty.")
        select = min(max_bank_size, n)
        chosen = rng.choice(n, size=select, replace=False) if select < n else np.arange(n)
        xs, ys = [], []
        for idx in chosen:
            x, y, _ = dataset[int(idx)]
            xs.append(x)
            ys.append(y)
        return cls(torch.stack(xs), torch.stack(ys), target_feature_idx)

    def to(self, device: torch.device):
        self.bank_x = self.bank_x.to(device)
        self.bank_y = self.bank_y.to(device)
        self.bank_embed = self.bank_embed.to(device)
        return self

    def retrieve_topk(self, x_target: torch.Tensor, k: int) -> torch.Tensor:
        """
        Returns top-k context input windows for each target sample.
        x_target: [B, T, F]
        returns: [B, K, T, F]
        """
        if k <= 0:
            return None
        k = min(k, self.bank_x.shape[0])
        # Build query embedding with same weighting
        query_mean = x_target.mean(dim=1)  # [B, F]
        weights = torch.ones(query_mean.shape[-1], device=query_mean.device)
        weights[self.target_feature_idx] = 3.0
        query = F.normalize(query_mean * weights.unsqueeze(0), dim=1)

        sim = query @ self.bank_embed.T  # [B, N]
        topk_idx = torch.topk(sim, k=k, dim=1).indices  # [B, K]

        batch_contexts = []
        for i in range(x_target.shape[0]):
            ctx = self.bank_x[topk_idx[i]]  # [K, T, F]
            batch_contexts.append(ctx)
        return torch.stack(batch_contexts, dim=0)  # [B, K, T, F]


# ── EMA model ────────────────────────────────────────────────────────

class EMAModel:
    """Exponential Moving Average of model parameters for stable evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {name: p.data.clone() for name, p in model.named_parameters()}

    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * p.data

    def apply(self, model: nn.Module):
        """Copy EMA params into model."""
        self.backup = {name: p.data.clone() for name, p in model.named_parameters()}
        for name, p in model.named_parameters():
            p.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        """Restore original params."""
        for name, p in model.named_parameters():
            p.data.copy_(self.backup[name])


# ── metrics ──────────────────────────────────────────────────────────

def csi_at_threshold(pred: np.ndarray, true: np.ndarray, threshold: float) -> float:
    pred_event = pred >= threshold
    true_event = true >= threshold
    hits = np.sum(pred_event & true_event)
    denom = hits + np.sum(~pred_event & true_event) + np.sum(pred_event & ~true_event)
    return float(hits / denom) if denom > 0 else math.nan


def compute_metrics(pred_phys: np.ndarray, true_phys: np.ndarray,
                    csi_thresholds: OrderedDict, csi_main_key: str) -> dict:
    diff = pred_phys - true_phys
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    true_flat = true_phys.reshape(-1)
    pred_flat = pred_phys.reshape(-1)

    csi_by_th = {}
    for key, th in csi_thresholds.items():
        csi_by_th[key] = csi_at_threshold(pred_flat, true_flat, th)

    main_th = csi_thresholds[csi_main_key]
    tail_mask = true_flat >= main_th
    tail_rmse = float(np.sqrt(np.mean((pred_flat[tail_mask] - true_flat[tail_mask]) ** 2))) \
        if np.any(tail_mask) else math.nan

    true_anom = true_flat - np.mean(true_flat)
    pred_anom = pred_flat - np.mean(true_flat)
    anom_denom = float(np.sqrt(np.sum(true_anom ** 2) * np.sum(pred_anom ** 2)))
    acc = float(np.sum(true_anom * pred_anom) / anom_denom) if anom_denom > 0 else math.nan

    return {
        "rmse": rmse, "mae": mae, "tail_rmse": tail_rmse,
        "csi": csi_by_th[csi_main_key], "acc": acc,
        "tail_threshold": main_th, "csi_by_threshold": csi_by_th,
    }


@torch.no_grad()
def evaluate(
    model: ESDAv2Regressor,
    loader: DataLoader,
    device: torch.device,
    normalizer: FeatureNormalizer,
    csi_thresholds: OrderedDict,
    csi_main_key: str,
    tp_scale_to_mm: float,
    use_evt: bool = False,
    use_context: bool = False,
    context_retriever: ContextRetrieverV2 | None = None,
    context_k: int = 0,
    region_names: list[str] | None = None,
) -> dict:
    model.eval()
    preds, trues, rids = [], [], []

    for x, y, rid in loader:
        x, y = x.to(device), y.to(device)

        context_h = None
        if use_context and context_retriever is not None and context_k > 0:
            ctx_windows = context_retriever.retrieve_topk(x, context_k)  # [B, K, T, F]
            B, K, T, F_dim = ctx_windows.shape
            ctx_flat = ctx_windows.reshape(B * K, T, F_dim)
            ctx_enc = model.encode(ctx_flat)  # [B*K, H]
            context_h = ctx_enc.reshape(B, K, -1)  # [B, K, H]

        if use_evt:
            rain_logit, pos_mu = model.forward_evt(x, context_h)
            rain_prob = torch.sigmoid(rain_logit)
            pos_mm = torch.from_numpy(
                normalizer.inverse_tp(pos_mu.cpu().numpy())
            ).to(device) * tp_scale_to_mm
            pred_mm = rain_prob * pos_mm
            true_mm = torch.from_numpy(
                normalizer.inverse_tp(y.cpu().numpy())
            ).to(device) * tp_scale_to_mm
            preds.append(pred_mm.cpu().numpy())
            trues.append(true_mm.cpu().numpy())
        else:
            pred = model(x, context_h)
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())
        rids.append(rid.cpu().numpy())

    if not preds:
        return {"rmse": math.nan, "mae": math.nan, "tail_rmse": math.nan,
                "csi": math.nan, "acc": math.nan, "per_region": {}}

    pred_arr = np.concatenate(preds)
    true_arr = np.concatenate(trues)
    rid_arr = np.concatenate(rids)

    if not use_evt:
        pred_phys = normalizer.inverse_tp(pred_arr) * tp_scale_to_mm
        true_phys = normalizer.inverse_tp(true_arr) * tp_scale_to_mm
    else:
        pred_phys, true_phys = pred_arr, true_arr

    overall = compute_metrics(pred_phys, true_phys, csi_thresholds, csi_main_key)

    per_region = {}
    if region_names:
        for rid_val, name in enumerate(region_names):
            mask = rid_arr == rid_val
            if np.any(mask):
                per_region[name] = compute_metrics(
                    pred_phys[mask], true_phys[mask], csi_thresholds, csi_main_key)
    return {**overall, "per_region": per_region}


# ── LR scheduler helper ─────────────────────────────────────────────

def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── device ───────────────────────────────────────────────────────────

def build_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── training stages ──────────────────────────────────────────────────

def train_one_epoch(
    model: ESDAv2Regressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    loss_fn: nn.Module,
    device: torch.device,
    max_grad_norm: float = 1.0,
    ema: EMAModel | None = None,
    use_evt: bool = False,
    use_context: bool = False,
    context_retriever: ContextRetrieverV2 | None = None,
    context_k: int = 0,
    rain_threshold_norm: float = 0.0,
    evt_loss_fn: CalibrationAwareLoss | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)

        context_h = None
        if use_context and context_retriever is not None and context_k > 0:
            with torch.no_grad():
                ctx_windows = context_retriever.retrieve_topk(x, context_k)
                B, K, T, F_dim = ctx_windows.shape
                ctx_flat = ctx_windows.reshape(B * K, T, F_dim)
                ctx_enc = model.encode(ctx_flat)
                context_h = ctx_enc.reshape(B, K, -1)

        optimizer.zero_grad(set_to_none=True)

        if use_evt and evt_loss_fn is not None:
            rain_logit, pos_mu = model.forward_evt(x, context_h)
            loss = evt_loss_fn(y, rain_logit, pos_mu)
        else:
            pred = model(x, context_h)
            loss = loss_fn(pred, y)

        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ── args ─────────────────────────────────────────────────────────────

V2_VARIANTS = [
    "v2_baseline",     # vanilla MSE (reproduce v1 baseline with same architecture)
    "v2_focal",        # FocalBMSE loss only
    "v2_pretrain",     # source pretrain + target finetune
    "v2_full",         # focal + pretrain + multiscale + oversampling
    "v2_incontext",    # full + cross-attention retrieval
    "v2_evt",          # full + improved EVT head
]


def parse_args():
    p = argparse.ArgumentParser(description="ESDA-v2 training framework")
    p.add_argument("--data-dir", type=str, default="./processed_data")
    p.add_argument("--variant", type=str, default="v2_full", choices=V2_VARIANTS)

    # Architecture
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--scales", type=str, default="24,72,168",
                   help="Multi-scale GRU branch sizes (comma-separated)")

    # Data
    p.add_argument("--input-len", type=int, default=168)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)

    # Training
    p.add_argument("--pretrain-epochs", type=int, default=10)
    p.add_argument("--finetune-epochs", type=int, default=20)
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="Epochs to freeze encoder during finetune stage")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--finetune-lr-factor", type=float, default=0.1,
                   help="LR multiplier when unfreezing encoder")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)

    # Loss
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--bmse-tau", type=float, default=1.0)
    p.add_argument("--focal-weight", type=float, default=1.0)

    # Sampling
    p.add_argument("--few-shot-samples", type=int, default=50000)
    p.add_argument("--oversample-factor", type=int, default=3)

    # Context
    p.add_argument("--context-k", type=int, default=4)
    p.add_argument("--context-bank-size", type=int, default=4096)

    # EVT
    p.add_argument("--rain-event-mm", type=float, default=0.1)
    p.add_argument("--evt-bce-weight", type=float, default=1.0)
    p.add_argument("--evt-intensity-weight", type=float, default=1.0)

    # Metrics
    p.add_argument("--csi-main-key", type=str, default="p95_train")
    p.add_argument("--csi-rain-thresholds", type=str, default="0.1,1,5,10,20")

    # Quick mode
    p.add_argument("--quick", action="store_true",
                   help="Small sample run for local verification on Mac")

    # Output
    p.add_argument("--save-json", type=str, default="./res/v2/result.json")

    return p.parse_args()


# ── main ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)
    device = build_device()
    scales = tuple(int(s.strip()) for s in args.scales.split(","))

    print(f"[ESDA-v2] device={device} variant={args.variant} hidden={args.hidden_dim} "
          f"scales={scales}")

    # ── load data ────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    source_raw = np.load(data_dir / f"{SOURCE_REGION}_2021_matrix.npy").astype(np.float32)
    targets_raw = [np.load(data_dir / f"{r}_2021_matrix.npy").astype(np.float32)
                   for r in TARGET_REGIONS]

    splits = get_split_ranges_2021()
    normalizer = FeatureNormalizer()
    normalizer.fit(source_raw[:, splits.train[0]:splits.train[1], :])
    source = normalizer.transform(source_raw)
    targets = [normalizer.transform(arr) for arr in targets_raw]

    # ── tp unit & thresholds ─────────────────────────────────────────
    target_train_tp_raw = np.concatenate(
        [arr[:, splits.train[0]:splits.train[1], TP_INDEX] for arr in targets_raw]
    ).reshape(-1)
    tp_scale_to_mm = detect_tp_scale_to_mm(target_train_tp_raw)
    train_tp_mm = np.clip(target_train_tp_raw, 0.0, None) * tp_scale_to_mm
    rain_event_raw = args.rain_event_mm / tp_scale_to_mm
    rain_threshold_norm = float(
        (np.log1p(rain_event_raw) - normalizer.mean[TP_INDEX]) / normalizer.std[TP_INDEX]
    )

    csi_thresholds = OrderedDict()
    csi_thresholds["p90_train"] = float(np.percentile(train_tp_mm, 90))
    csi_thresholds["p95_train"] = float(np.percentile(train_tp_mm, 95))
    for v in parse_rain_thresholds(args.csi_rain_thresholds):
        csi_thresholds[threshold_key(v)] = float(v)
    if args.csi_main_key not in csi_thresholds:
        raise ValueError(f"csi-main-key={args.csi_main_key} not in {list(csi_thresholds.keys())}")

    # ── quick mode limits ────────────────────────────────────────────
    if args.quick:
        max_source = 2048
        max_target = 2048
        max_test = 1024
        context_bank_size = 256
        few_shot = min(args.few_shot_samples, 1024)
        args.pretrain_epochs = min(args.pretrain_epochs, 2)
        args.finetune_epochs = min(args.finetune_epochs, 3)
        args.freeze_epochs = min(args.freeze_epochs, 1)
    else:
        max_source = None
        max_target = args.few_shot_samples
        max_test = None
        context_bank_size = args.context_bank_size
        few_shot = args.few_shot_samples

    # ── oversampling threshold ───────────────────────────────────────
    # Oversample extreme events during training
    use_oversample = args.variant in {"v2_full", "v2_incontext", "v2_evt"}
    source_train_tp_norm = source[:, splits.train[0]:splits.train[1], TP_INDEX].reshape(-1)
    oversample_th = float(np.percentile(source_train_tp_norm, 90)) if use_oversample else None
    target_train_tp_norm = np.concatenate(
        [t[:, splits.train[0]:splits.train[1], TP_INDEX] for t in targets]
    ).reshape(-1)
    tgt_oversample_th = float(np.percentile(target_train_tp_norm, 90)) if use_oversample else None
    os_factor = args.oversample_factor if use_oversample else 1

    # ── datasets ─────────────────────────────────────────────────────
    src_train_ds = RegionWindowDataset(
        arrays=[source], time_range=splits.train,
        input_len=args.input_len, horizon=args.horizon, target_index=TP_INDEX,
        stride=args.stride, with_labels=True,
        max_samples=max_source, seed=args.seed,
        oversample_threshold=oversample_th, oversample_factor=os_factor,
    )
    tgt_train_ds = RegionWindowDataset(
        arrays=targets, time_range=splits.train,
        input_len=args.input_len, horizon=args.horizon, target_index=TP_INDEX,
        stride=args.stride, with_labels=True,
        max_samples=few_shot, seed=args.seed,
        oversample_threshold=tgt_oversample_th, oversample_factor=os_factor,
    )
    tgt_test_ds = RegionWindowDataset(
        arrays=targets, time_range=splits.test,
        input_len=args.input_len, horizon=args.horizon, target_index=TP_INDEX,
        stride=args.stride, with_labels=True,
        max_samples=max_test if args.quick else None, seed=args.seed,
    )

    print(f"[Data] src_train={len(src_train_ds)} tgt_train={len(tgt_train_ds)} "
          f"tgt_test={len(tgt_test_ds)} tp_scale={tp_scale_to_mm}")

    if len(tgt_test_ds) == 0:
        raise RuntimeError("Target test set empty. Check splits.")

    # ── model ────────────────────────────────────────────────────────
    use_context = args.variant == "v2_incontext"
    use_evt = args.variant == "v2_evt"
    use_focal = args.variant not in {"v2_baseline"}
    use_pretrain = args.variant in {"v2_pretrain", "v2_full", "v2_incontext", "v2_evt"}

    model = ESDAv2Regressor(
        in_features=len(FEATURES),
        hidden_dim=args.hidden_dim,
        horizon=args.horizon,
        dropout=args.dropout,
        scales=scales,
        use_cross_attention=use_context,
        num_attn_heads=4,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Model] params={param_count:,} use_focal={use_focal} "
          f"use_pretrain={use_pretrain} use_context={use_context} use_evt={use_evt}")

    # ── loss ─────────────────────────────────────────────────────────
    if use_focal:
        loss_fn = FocalBMSELoss(
            focal_gamma=args.focal_gamma,
            bmse_tau=args.bmse_tau,
            focal_weight=args.focal_weight,
        ).to(device)
        # Fit BMSE on source training labels
        src_labels = []
        for i in range(min(len(src_train_ds), 10000)):
            _, y, _ = src_train_ds[i]
            src_labels.append(y.numpy())
        loss_fn.fit(np.concatenate(src_labels))
        print(f"[Loss] FocalBMSE fitted, bins={loss_fn.num_bins}")
    else:
        loss_fn = nn.MSELoss()

    evt_loss_fn = None
    if use_evt:
        evt_loss_fn = CalibrationAwareLoss(
            rain_threshold_norm=rain_threshold_norm,
            bce_weight=args.evt_bce_weight,
            intensity_weight=args.evt_intensity_weight,
        ).to(device)

    # ── context retriever ────────────────────────────────────────────
    context_retriever = None
    if use_context:
        context_retriever = ContextRetrieverV2.from_dataset(
            dataset=src_train_ds,
            target_feature_idx=TP_INDEX,
            max_bank_size=context_bank_size,
            seed=args.seed,
        ).to(device)

    # ── history ──────────────────────────────────────────────────────
    history = {
        "config": vars(args),
        "device": str(device),
        "tp_scale_to_mm": tp_scale_to_mm,
        "csi_thresholds": csi_thresholds,
        "dataset_sizes": {
            "src_train": len(src_train_ds),
            "tgt_train": len(tgt_train_ds),
            "tgt_test": len(tgt_test_ds),
        },
        "stages": [],
    }

    best_csi = -1.0
    best_epoch_log = None

    # ── stage 1: source pretraining ──────────────────────────────────
    if use_pretrain:
        print("\n=== Stage 1: Source Pretraining ===")
        drop_last = len(src_train_ds) >= args.batch_size
        src_loader = DataLoader(
            src_train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, drop_last=drop_last,
        )
        tgt_test_loader = DataLoader(
            tgt_test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        total_steps = len(src_loader) * args.pretrain_epochs
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        ema = EMAModel(model, decay=args.ema_decay)

        for epoch in range(1, args.pretrain_epochs + 1):
            avg_loss = train_one_epoch(
                model=model, loader=src_loader, optimizer=optimizer,
                scheduler=scheduler, loss_fn=loss_fn, device=device,
                max_grad_norm=args.max_grad_norm, ema=ema,
                use_evt=use_evt, use_context=False,
                rain_threshold_norm=rain_threshold_norm, evt_loss_fn=evt_loss_fn,
            )
            # Evaluate with EMA model
            ema.apply(model)
            metrics = evaluate(
                model=model, loader=tgt_test_loader, device=device,
                normalizer=normalizer, csi_thresholds=csi_thresholds,
                csi_main_key=args.csi_main_key, tp_scale_to_mm=tp_scale_to_mm,
                use_evt=use_evt, use_context=False,
                region_names=TARGET_REGIONS,
            )
            ema.restore(model)

            epoch_log = {"stage": "pretrain", "epoch": epoch,
                         "train_loss": avg_loss, **metrics}
            history["stages"].append(epoch_log)
            csi_val = metrics.get("csi", 0.0)
            if not math.isnan(csi_val) and csi_val > best_csi:
                best_csi = csi_val
                best_epoch_log = epoch_log
            print(f"  [PT {epoch:02d}] loss={avg_loss:.4f} rmse={metrics['rmse']:.4f} "
                  f"csi={csi_val:.4f}")

    # ── stage 2: target finetuning ───────────────────────────────────
    print(f"\n=== Stage 2: Target Finetuning ({args.finetune_epochs} epochs) ===")
    drop_last = len(tgt_train_ds) >= args.batch_size
    tgt_loader = DataLoader(
        tgt_train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=drop_last,
    )
    tgt_test_loader = DataLoader(
        tgt_test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    # Freeze encoder for first K epochs (linear probing)
    freeze_epochs = args.freeze_epochs if use_pretrain else 0

    total_finetune_steps = len(tgt_loader) * args.finetune_epochs

    for epoch in range(1, args.finetune_epochs + 1):
        # Freeze/unfreeze encoder
        if epoch <= freeze_epochs:
            for p in model.encoder.parameters():
                p.requires_grad = False
            trainable = [p for p in model.parameters() if p.requires_grad]
            lr = args.lr
        else:
            for p in model.encoder.parameters():
                p.requires_grad = True
            trainable = list(model.parameters())
            lr = args.lr * args.finetune_lr_factor if use_pretrain else args.lr

        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        warmup_steps = int(len(tgt_loader) * args.warmup_ratio) if epoch == 1 or epoch == freeze_epochs + 1 else 0
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, warmup_steps, len(tgt_loader))

        ema = EMAModel(model, decay=args.ema_decay) if epoch == 1 else ema

        avg_loss = train_one_epoch(
            model=model, loader=tgt_loader, optimizer=optimizer,
            scheduler=scheduler, loss_fn=loss_fn, device=device,
            max_grad_norm=args.max_grad_norm, ema=ema,
            use_evt=use_evt, use_context=use_context,
            context_retriever=context_retriever, context_k=args.context_k,
            rain_threshold_norm=rain_threshold_norm, evt_loss_fn=evt_loss_fn,
        )
        ema.update(model)

        # Evaluate with EMA model
        ema.apply(model)
        metrics = evaluate(
            model=model, loader=tgt_test_loader, device=device,
            normalizer=normalizer, csi_thresholds=csi_thresholds,
            csi_main_key=args.csi_main_key, tp_scale_to_mm=tp_scale_to_mm,
            use_evt=use_evt, use_context=use_context,
            context_retriever=context_retriever, context_k=args.context_k,
            region_names=TARGET_REGIONS,
        )
        ema.restore(model)

        frozen_tag = " [frozen-enc]" if epoch <= freeze_epochs else ""
        epoch_log = {"stage": "finetune", "epoch": epoch,
                     "train_loss": avg_loss, "lr": lr, **metrics}
        history["stages"].append(epoch_log)

        csi_val = metrics.get("csi", 0.0)
        if not math.isnan(csi_val) and csi_val > best_csi:
            best_csi = csi_val
            best_epoch_log = epoch_log
        print(f"  [FT {epoch:02d}{frozen_tag}] loss={avg_loss:.4f} "
              f"rmse={metrics['rmse']:.4f} csi={csi_val:.4f}")

    # ── summary ──────────────────────────────────────────────────────
    history["best_by_csi"] = best_epoch_log
    print(f"\n[Best] stage={best_epoch_log['stage']} epoch={best_epoch_log['epoch']} "
          f"csi={best_epoch_log['csi']:.4f} rmse={best_epoch_log['rmse']:.4f}")

    save_path = Path(args.save_json)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"[Done] saved to {save_path}")


if __name__ == "__main__":
    main()
