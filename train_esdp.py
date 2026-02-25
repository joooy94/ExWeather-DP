"""
ESDP: Event-Sensitive Domain-adaptive Precipitation Framework
==============================================================
A backbone-agnostic training framework that enables any temporal model
(GRU, LSTM, Transformer, Informer) to achieve improved extreme
precipitation prediction via three plug-in modules:

  M1 - Event-Balanced Training:   adaptive threshold + focal loss + stratified sampling
  M2 - Progressive Domain Transfer: curriculum unfreezing + domain alignment regularization
  M3 - Event-Aware Contextual Retrieval: precipitation event signature + cross-attention

Usage:
  python train_esdp.py --backbone gru --modules m1,m2,m3 --quick
"""

import argparse
import copy
import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# ═══════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════
FEATURES = ["t2m", "d2m", "tcwv", "msl", "u10", "v10", "tp", "ssrd"]
TP_INDEX = FEATURES.index("tp")
SSRD_INDEX = FEATURES.index("ssrd")
N_FEATURES = len(FEATURES)
DEFAULT_SOURCE_REGION = "South_China"
DEFAULT_TARGET_REGIONS = ["East_China", "North_China"]
MONTH_HOURS_2021 = [31*24, 28*24, 31*24, 30*24, 31*24, 30*24,
                    31*24, 31*24, 30*24, 31*24, 30*24, 31*24]
BACKBONES = ["gru", "lstm", "transformer", "informer"]


# ═══════════════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════════════

def set_seed(seed: int):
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


def get_split_ranges() -> SplitRanges:
    bounds = [0]
    s = 0
    for h in MONTH_HOURS_2021:
        s += h
        bounds.append(s)
    return SplitRanges(
        train=(bounds[0], bounds[8]),
        val=(bounds[8], bounds[10]),
        test=(bounds[10], bounds[12]),
    )


def detect_tp_scale_to_mm(tp: np.ndarray) -> float:
    return 1000.0 if float(np.nanpercentile(tp, 99)) < 1.0 else 1.0


def threshold_key(v: float) -> str:
    return f"rain_{format(v, 'g').replace('.', 'p')}"


def parse_region_list(s: str) -> list[str]:
    regions = [x.strip() for x in s.split(",") if x.strip()]
    return list(OrderedDict.fromkeys(regions))


class FeatureNormalizer:
    def __init__(self, eps=1e-6):
        self.eps = eps
        self.mean = self.std = None

    @staticmethod
    def _log_transform(a):
        o = a.copy()
        o[..., TP_INDEX] = np.log1p(np.clip(o[..., TP_INDEX], 0, None))
        o[..., SSRD_INDEX] = np.log1p(np.clip(o[..., SSRD_INDEX], 0, None))
        return o

    def fit(self, arr):
        t = self._log_transform(arr)
        self.mean = t.mean(axis=(0, 1))
        self.std = t.std(axis=(0, 1))
        self.std = np.where(self.std < self.eps, 1.0, self.std)

    def transform(self, arr):
        return (self._log_transform(arr) - self.mean) / self.std

    def inverse_tp(self, tp_norm):
        return np.clip(np.expm1(tp_norm * self.std[TP_INDEX] + self.mean[TP_INDEX]), 0, None)


# ═══════════════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════════════

class RegionWindowDataset(Dataset):
    def __init__(self, arrays, time_range, input_len, horizon,
                 target_index=TP_INDEX, stride=1, with_labels=True,
                 max_samples=None, seed=42):
        self.arrays = arrays
        self.input_len = input_len
        self.horizon = horizon
        self.target_index = target_index
        self.with_labels = with_labels
        self.indices = self._build(time_range, stride)
        if max_samples and len(self.indices) > max_samples:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(self.indices), max_samples, replace=False)
            self.indices = self.indices[sel]

    def _build(self, tr, stride):
        rows = []
        for rid, arr in enumerate(self.arrays):
            vt = np.arange(tr[0] + self.input_len, tr[1] - self.horizon + 1,
                           stride, dtype=np.int32)
            if vt.size == 0:
                continue
            for sid in range(arr.shape[0]):
                rows.append(np.column_stack([
                    np.full(len(vt), rid, dtype=np.int32),
                    np.full(len(vt), sid, dtype=np.int32),
                    vt,
                ]))
        return np.concatenate(rows) if rows else np.zeros((0, 3), dtype=np.int32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        rid, sid, t = self.indices[idx]
        a = self.arrays[rid]
        x = a[sid, t - self.input_len:t, :]
        y = a[sid, t:t + self.horizon, self.target_index] if self.with_labels \
            else np.zeros(self.horizon, dtype=np.float32)
        return (torch.from_numpy(x).float(),
                torch.from_numpy(y).float(),
                torch.tensor(rid, dtype=torch.long))

    def get_all_labels(self, max_n=50000):
        """Get label array for threshold estimation, limited to max_n samples."""
        n = min(len(self), max_n)
        labels = []
        for i in range(n):
            _, y, _ = self[i]
            labels.append(y.numpy())
        return np.stack(labels)


# ═══════════════════════════════════════════════════════════════════════
#  M1 — Event-Balanced Training
# ═══════════════════════════════════════════════════════════════════════
#  1) Adaptive event threshold from target-domain precipitation CDF
#  2) Focal-balanced MSE loss with density-aware reweighting
#  3) Stratified sampler balancing event / non-event mini-batches

@dataclass
class EventConfig:
    """Automatically determined from data statistics."""
    event_threshold_norm: float = 0.0   # adaptive threshold in normalized space
    event_threshold_mm: float = 0.0     # same in mm (physical)
    event_ratio: float = 0.0            # fraction of event samples

    @classmethod
    def from_labels(cls, labels_norm: np.ndarray, normalizer: FeatureNormalizer,
                    tp_scale_mm: float, percentile: float = 90.0):
        """Adaptively determine event threshold from label distribution."""
        flat = labels_norm.reshape(-1)
        th_norm = float(np.percentile(flat, percentile))
        th_phys = float(normalizer.inverse_tp(np.array([th_norm]))[0] * tp_scale_mm)
        ratio = float((flat >= th_norm).mean())
        return cls(event_threshold_norm=th_norm,
                   event_threshold_mm=th_phys,
                   event_ratio=ratio)


class FocalBalancedMSE(nn.Module):
    """
    M1 Loss Component — Event-aware focal-balanced MSE.

    L = MSE × (1 + α·focal_mod) × bin_weight

    focal_mod = (1 - exp(-|err|))^γ   — forces focus on hard samples
    bin_weight = inverse-density weight — upweights rare (extreme) label ranges
    """

    def __init__(self, gamma=2.0, tau=1.0, alpha=1.0, n_bins=20):
        super().__init__()
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.n_bins = n_bins
        self._edges = None
        self._weights = None

    def fit(self, labels: np.ndarray):
        flat = labels.reshape(-1)
        pcts = np.linspace(0, 100, self.n_bins + 1)
        edges = np.unique(np.percentile(flat, pcts))
        if len(edges) < 3:
            edges = np.linspace(flat.min(), flat.max() + 1e-6, self.n_bins + 1)
        counts = np.histogram(flat, bins=edges)[0].astype(np.float64) + 1.0
        density = counts / counts.sum()
        w = (1.0 / density) ** self.tau
        w /= w.mean()
        self._edges = torch.from_numpy(edges).float()
        self._weights = torch.from_numpy(w).float()

    def _bin_weight(self, y):
        if self._edges is None:
            return torch.ones_like(y)
        e = self._edges.to(y.device)
        w = self._weights.to(y.device)
        idx = torch.bucketize(y, e[1:-1]).clamp(0, w.shape[0] - 1)
        return w[idx]

    def forward(self, pred, target):
        err = pred - target
        mse = err ** 2
        with torch.no_grad():
            focal = (1.0 - torch.exp(-err.abs())) ** self.gamma
            bw = self._bin_weight(target)
        return (mse * (1.0 + self.alpha * focal) * bw).mean()


def build_stratified_sampler(dataset: RegionWindowDataset,
                             event_threshold: float,
                             event_oversample: int = 3) -> WeightedRandomSampler:
    """
    M1 Sampler — Stratified sampling with event overweighting.
    Ensures each mini-batch has balanced event/non-event ratio.
    """
    weights = np.ones(len(dataset), dtype=np.float64)
    for i in range(len(dataset)):
        _, y, _ = dataset[i]
        if y.max().item() >= event_threshold:
            weights[i] = float(event_oversample)
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(dataset),
        replacement=True,
    )


# ═══════════════════════════════════════════════════════════════════════
#  M2 — Progressive Domain Transfer
# ═══════════════════════════════════════════════════════════════════════
#  1) Curriculum-style layer unfreezing (bottom → top)
#  2) Domain alignment regularization (MMD between source & target repr)

class DomainAlignmentLoss(nn.Module):
    """
    M2 Component — Maximum Mean Discrepancy (MMD) loss for domain alignment.
    Minimizes distributional shift between source and target representations.
    Uses Gaussian RBF kernel.
    """

    def __init__(self, kernel_bandwidth: float = 1.0):
        super().__init__()
        self.bw = kernel_bandwidth

    def _rbf_kernel(self, x, y):
        xx = (x * x).sum(dim=1, keepdim=True)
        yy = (y * y).sum(dim=1, keepdim=True)
        dist = xx + yy.T - 2.0 * x @ y.T
        return torch.exp(-dist / (2.0 * self.bw ** 2))

    def forward(self, h_source: torch.Tensor, h_target: torch.Tensor) -> torch.Tensor:
        k_ss = self._rbf_kernel(h_source, h_source).mean()
        k_tt = self._rbf_kernel(h_target, h_target).mean()
        k_st = self._rbf_kernel(h_source, h_target).mean()
        return k_ss + k_tt - 2.0 * k_st


class CurriculumUnfreezer:
    """
    M2 Component — Progressive layer unfreezing schedule.

    During finetuning:
      Phase 1 (epoch 1..K1): only head trainable
      Phase 2 (epoch K1+1..K2): head + top encoder layers
      Phase 3 (epoch K2+1..): all layers with reduced lr
    """

    def __init__(self, model: nn.Module, freeze_epochs: int = 3,
                 partial_epochs: int = 5):
        self.model = model
        self.freeze_epochs = freeze_epochs
        self.partial_epochs = partial_epochs
        # Identify layer groups
        self.encoder_params = list(model.encoder.parameters())
        self.head_params = [p for n, p in model.named_parameters()
                           if not n.startswith("encoder")]

    def get_phase(self, epoch: int) -> str:
        if epoch <= self.freeze_epochs:
            return "head_only"
        elif epoch <= self.freeze_epochs + self.partial_epochs:
            return "partial_unfreeze"
        return "full_unfreeze"

    def apply(self, epoch: int, base_lr: float):
        phase = self.get_phase(epoch)
        if phase == "head_only":
            for p in self.encoder_params:
                p.requires_grad = False
            for p in self.head_params:
                p.requires_grad = True
            param_groups = [{"params": [p for p in self.head_params if p.requires_grad],
                           "lr": base_lr}]
        elif phase == "partial_unfreeze":
            # Unfreeze top half of encoder
            n_enc = len(self.encoder_params)
            for i, p in enumerate(self.encoder_params):
                p.requires_grad = (i >= n_enc // 2)
            for p in self.head_params:
                p.requires_grad = True
            param_groups = [
                {"params": [p for p in self.encoder_params if p.requires_grad],
                 "lr": base_lr * 0.1},
                {"params": self.head_params, "lr": base_lr},
            ]
        else:
            for p in self.model.parameters():
                p.requires_grad = True
            param_groups = [
                {"params": self.encoder_params, "lr": base_lr * 0.05},
                {"params": self.head_params, "lr": base_lr * 0.5},
            ]
        return param_groups, phase


# ═══════════════════════════════════════════════════════════════════════
#  M3 — Event-Aware Contextual Retrieval
# ═══════════════════════════════════════════════════════════════════════
#  1) Event signature embedding (tp-channel focused, precursor-aware)
#  2) Cross-attention fusion (not concatenation)

class EventSignatureRetriever:
    """
    M3 Component — Precipitation-event-aware context retrieval.

    Instead of using the mean of ALL features for similarity,
    we build a "precipitation event signature" that focuses on:
      - tp (precipitation) itself
      - d2m (dew point — humidity precursor)
      - tcwv (total column water vapor — precursor)
    with temporal structure preserved (last-24h statistics).
    """

    PRECURSOR_INDICES = [
        FEATURES.index("d2m"),   # dew point
        FEATURES.index("tcwv"),  # total column water vapor
        FEATURES.index("tp"),    # precipitation
    ]

    def __init__(self, bank_x: torch.Tensor, bank_y: torch.Tensor):
        self.bank_x = bank_x
        self.bank_y = bank_y
        self.bank_embed = self._build_signature(bank_x)

    def _build_signature(self, x: torch.Tensor) -> torch.Tensor:
        """
        Build event signature: concat of
          - last-24h mean of precursor channels
          - last-24h max of tp
          - full-window mean of precursor channels
        → [N, D] normalized vector
        """
        prec_idx = self.PRECURSOR_INDICES
        last24 = x[:, -24:, :]  # [N, 24, F]
        full = x  # [N, T, F]

        parts = [
            last24[:, :, prec_idx].mean(dim=1),       # [N, 3] — recent precursor means
            last24[:, :, TP_INDEX:TP_INDEX+1].max(dim=1).values,  # [N, 1] — recent tp max
            full[:, :, prec_idx].mean(dim=1),          # [N, 3] — overall precursor means
            full[:, :, TP_INDEX:TP_INDEX+1].std(dim=1),  # [N, 1] — tp variability
        ]
        sig = torch.cat(parts, dim=-1)  # [N, 8]
        return F.normalize(sig, dim=1)

    @classmethod
    def from_dataset(cls, dataset, max_bank_size, seed):
        rng = np.random.default_rng(seed)
        n = len(dataset)
        sel = min(max_bank_size, n)
        chosen = rng.choice(n, sel, replace=False) if sel < n else np.arange(n)
        xs, ys = [], []
        for i in chosen:
            x, y, _ = dataset[int(i)]
            xs.append(x)
            ys.append(y)
        return cls(torch.stack(xs), torch.stack(ys))

    def to(self, device):
        self.bank_x = self.bank_x.to(device)
        self.bank_y = self.bank_y.to(device)
        self.bank_embed = self.bank_embed.to(device)
        return self

    def retrieve_topk(self, x_target: torch.Tensor, k: int):
        """Returns [B, K, T, F] top-k context windows."""
        if k <= 0:
            return None
        k = min(k, self.bank_x.shape[0])
        query = self._build_signature(x_target)
        sim = query @ self.bank_embed.T
        topk = torch.topk(sim, k=k, dim=1).indices
        return torch.stack([self.bank_x[topk[i]] for i in range(x_target.shape[0])])


class CrossAttentionFusion(nn.Module):
    """
    M3 Component — Fuse retrieved context encodings with target encoding
    using multi-head cross-attention + FFN.
    """

    def __init__(self, d_model, n_heads=4, dropout=0.1, gated_residual=False):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.gated_residual = gated_residual
        self.gate = nn.Linear(d_model, d_model) if gated_residual else None

    def forward(self, query, context):
        """query: [B,1,H], context: [B,K,H] → [B,H]"""
        out, _ = self.attn(query, context, context)
        out = self.norm1(query + out)
        out = self.norm2(out + self.ffn(out))
        out = out.squeeze(1)
        if not self.gated_residual:
            return out
        base = query.squeeze(1)
        g = torch.sigmoid(self.gate(base))
        return g * out + (1.0 - g) * base


# ═══════════════════════════════════════════════════════════════════════
#  Backbone Registry — Pluggable Temporal Encoders
# ═══════════════════════════════════════════════════════════════════════

class BackboneGRU(nn.Module):
    def __init__(self, in_f, hidden, dropout=0.1, n_layers=2):
        super().__init__()
        self.rnn = nn.GRU(in_f, hidden, n_layers, dropout=dropout,
                          batch_first=True)
        self.out_dim = hidden

    def forward(self, x, return_sequence: bool = False):
        out, _ = self.rnn(x)
        return out if return_sequence else out[:, -1, :]


class BackboneLSTM(nn.Module):
    def __init__(self, in_f, hidden, dropout=0.1, n_layers=2):
        super().__init__()
        self.rnn = nn.LSTM(in_f, hidden, n_layers, dropout=dropout,
                           batch_first=True)
        self.out_dim = hidden

    def forward(self, x, return_sequence: bool = False):
        out, _ = self.rnn(x)
        return out if return_sequence else out[:, -1, :]


class BackboneTransformer(nn.Module):
    def __init__(self, in_f, hidden, dropout=0.1, n_heads=4, n_layers=2):
        super().__init__()
        self.proj = nn.Linear(in_f, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads,
            dim_feedforward=hidden * 4, dropout=dropout,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.out_dim = hidden
        self._init_pe(max_len=2048, d=hidden)

    def _init_pe(self, max_len, d):
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x, return_sequence: bool = False):
        z = self.proj(x) + self.pe[:, :x.shape[1], :]
        out = self.encoder(z)
        return out if return_sequence else out[:, -1, :]


class ProbSparseAttention(nn.Module):
    """Simplified ProbSparse self-attention from Informer (Zhou et al., 2021)."""

    def __init__(self, d_model, n_heads, factor=5, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_k
        Q = self.W_Q(x).view(B, L, H, D).transpose(1, 2)
        K = self.W_K(x).view(B, L, H, D).transpose(1, 2)
        V = self.W_V(x).view(B, L, H, D).transpose(1, 2)

        # ProbSparse: sample top-u queries by KL-divergence proxy
        u = max(1, int(self.factor * math.log(L + 1)))
        u = min(u, L)

        # Compute sparsity score: M = max(Q·K^T) - mean(Q·K^T) for sampled queries
        if L > u:
            sample_idx = torch.randint(0, L, (u,), device=x.device)
            K_sample = K[:, :, sample_idx, :]
            score = torch.matmul(Q, K_sample.transpose(-2, -1))
            M = score.max(dim=-1).values - score.mean(dim=-1)
            top_idx = M.topk(u, dim=-1).indices  # [B, H, u]

            # Gather top-u queries
            Q_sparse = torch.gather(
                Q, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, D))

            attn = torch.matmul(Q_sparse, K.transpose(-2, -1)) / math.sqrt(D)
            attn = self.dropout(F.softmax(attn, dim=-1))
            sparse_out = torch.matmul(attn, V)

            # Fill context: use cumulative mean of V for non-selected positions
            context = V.cumsum(dim=2) / torch.arange(
                1, L + 1, device=x.device).float().view(1, 1, -1, 1)
            context = context.scatter(
                2, top_idx.unsqueeze(-1).expand(-1, -1, -1, D), sparse_out)
        else:
            attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)
            attn = self.dropout(F.softmax(attn, dim=-1))
            context = torch.matmul(attn, V)

        out = context.transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_proj(out)


class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, factor=5, dropout=0.1):
        super().__init__()
        self.attn = ProbSparseAttention(d_model, n_heads, factor, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        x = self.norm2(x + self.ffn(x))
        return x


class BackboneInformer(nn.Module):
    """
    Simplified Informer encoder (Zhou et al., AAAI 2021).
    Uses ProbSparse self-attention for O(L log L) complexity.
    """

    def __init__(self, in_f, hidden, dropout=0.1, n_heads=4, n_layers=2,
                 factor=5):
        super().__init__()
        self.proj = nn.Linear(in_f, hidden)
        self.layers = nn.ModuleList([
            InformerEncoderLayer(hidden, n_heads, factor, dropout)
            for _ in range(n_layers)
        ])
        # Distilling: Conv1d to halve sequence length between layers
        self.distil_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True),
            ) for _ in range(n_layers - 1)
        ])
        self.out_dim = hidden
        self._init_pe(2048, hidden)

    def _init_pe(self, max_len, d):
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x, return_sequence: bool = False):
        z = self.proj(x) + self.pe[:, :x.shape[1], :]
        for i, layer in enumerate(self.layers):
            z = layer(z)
            if i < len(self.distil_convs):
                z = self.distil_convs[i](z.transpose(1, 2)).transpose(1, 2)
        return z if return_sequence else z[:, -1, :]


def build_backbone(name: str, in_f: int, hidden: int, dropout: float,
                   n_heads: int = 4, n_layers: int = 2) -> nn.Module:
    """Factory function for backbone construction."""
    if name == "gru":
        return BackboneGRU(in_f, hidden, dropout, n_layers)
    elif name == "lstm":
        return BackboneLSTM(in_f, hidden, dropout, n_layers)
    elif name == "transformer":
        return BackboneTransformer(in_f, hidden, dropout, n_heads, n_layers)
    elif name == "informer":
        return BackboneInformer(in_f, hidden, dropout, n_heads, n_layers)
    raise ValueError(f"Unknown backbone: {name}")


# ═══════════════════════════════════════════════════════════════════════
#  ESDP Model — Backbone-Agnostic Wrapper
# ═══════════════════════════════════════════════════════════════════════

class ESDPModel(nn.Module):
    """
    ESDP: backbone-agnostic precipitation prediction model.

    Structure:
      [Backbone Encoder] → h ∈ R^{hidden}
      (optional) [CrossAttentionFusion with context] → h'
      [Prediction Head] → ŷ ∈ R^{horizon}
    """

    def __init__(self, backbone_name: str, in_features: int, hidden_dim: int,
                 horizon: int, dropout: float = 0.1,
                 use_cross_attention: bool = False,
                 m3_gated_residual: bool = False,
                 n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.encoder = build_backbone(backbone_name, in_features, hidden_dim,
                                      dropout, n_heads, n_layers)
        enc_dim = self.encoder.out_dim

        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attn = CrossAttentionFusion(
                enc_dim, n_heads, dropout, gated_residual=m3_gated_residual
            )

        self.head = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

    def encode(self, x, return_sequence: bool = False):
        return self.encoder(x, return_sequence=return_sequence)

    def forward(self, x, context_h=None):
        h = self.encode(x)
        if self.use_cross_attention and context_h is not None:
            h = self.cross_attn(h.unsqueeze(1), context_h)
        return self.head(h)


# ═══════════════════════════════════════════════════════════════════════
#  EMA
# ═══════════════════════════════════════════════════════════════════════

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters()}
        self.backup = {}

    def update(self, model):
        for n, p in model.named_parameters():
            self.shadow[n].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply(self, model):
        self.backup = {n: p.data.clone() for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.data.copy_(self.shadow[n])

    def restore(self, model):
        for n, p in model.named_parameters():
            p.data.copy_(self.backup[n])


# ═══════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════

def csi_at(pred, true, th):
    pe, te = pred >= th, true >= th
    hits = (pe & te).sum()
    d = hits + (~pe & te).sum() + (pe & ~te).sum()
    return float(hits / d) if d > 0 else math.nan


def compute_metrics(pred, true, thresholds, main_key):
    pf, tf = pred.reshape(-1), true.reshape(-1)
    rmse = float(np.sqrt(np.mean((pf - tf) ** 2)))
    mae = float(np.mean(np.abs(pf - tf)))
    csi_dict = {k: csi_at(pf, tf, v) for k, v in thresholds.items()}
    mth = thresholds[main_key]
    mask = tf >= mth
    tail_rmse = float(np.sqrt(np.mean((pf[mask] - tf[mask]) ** 2))) if mask.any() else math.nan
    ta = tf - tf.mean()
    pa = pf - tf.mean()
    d = float(np.sqrt((ta ** 2).sum() * (pa ** 2).sum()))
    acc = float((ta * pa).sum() / d) if d > 0 else math.nan
    return {"rmse": rmse, "mae": mae, "tail_rmse": tail_rmse,
            "csi": csi_dict[main_key], "acc": acc,
            "csi_by_threshold": csi_dict}


@torch.no_grad()
def evaluate_model(model, loader, device, normalizer, thresholds, main_key,
                   tp_scale_mm, use_m3=False, retriever=None, k=0,
                   region_names=None):
    model.eval()
    ps, ts, rs = [], [], []
    for x, y, rid in loader:
        x = x.to(device)
        ctx = None
        if use_m3 and retriever and k > 0:
            cw = retriever.retrieve_topk(x, k)
            B, K, T, F = cw.shape
            ce = model.encode(cw.reshape(B * K, T, F)).reshape(B, K, -1)
            ctx = ce
        p = model(x, ctx)
        ps.append(p.cpu().numpy())
        ts.append(y.numpy())
        rs.append(rid.numpy())
    if not ps:
        return {"rmse": math.nan, "csi": math.nan, "per_region": {}}
    pa = normalizer.inverse_tp(np.concatenate(ps)) * tp_scale_mm
    ta = normalizer.inverse_tp(np.concatenate(ts)) * tp_scale_mm
    ra = np.concatenate(rs)
    overall = compute_metrics(pa, ta, thresholds, main_key)
    per_region = {}
    if region_names:
        for i, name in enumerate(region_names):
            m = ra == i
            if m.any():
                per_region[name] = compute_metrics(pa[m], ta[m], thresholds, main_key)
    return {**overall, "per_region": per_region}


@torch.no_grad()
def _build_context(model, x, use_m3=False, retriever=None, k=0):
    if not (use_m3 and retriever and k > 0):
        return None
    cw = retriever.retrieve_topk(x, k)
    B, K, T, F = cw.shape
    ce = model.encode(cw.reshape(B * K, T, F)).reshape(B, K, -1)
    return ce


@torch.no_grad()
def predict_mm_arrays(model, loader, device, normalizer, tp_scale_mm,
                      use_m3=False, retriever=None, k=0, max_batches: int | None = None):
    model.eval()
    ps, ts = [], []
    for bi, (x, y, _) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x = x.to(device)
        ctx = _build_context(model, x, use_m3, retriever, k)
        p = model(x, ctx)
        ps.append(p.cpu().numpy())
        ts.append(y.numpy())
    if not ps:
        return None, None
    pa = normalizer.inverse_tp(np.concatenate(ps)) * tp_scale_mm
    ta = normalizer.inverse_tp(np.concatenate(ts)) * tp_scale_mm
    return pa, ta


def tp_mm_to_norm(v_mm: float, normalizer: FeatureNormalizer, tp_scale_mm: float) -> float:
    raw = max(v_mm, 0.0) / max(tp_scale_mm, 1e-12)
    logv = math.log1p(raw)
    return float((logv - normalizer.mean[TP_INDEX]) / normalizer.std[TP_INDEX])


def masked_grad_norm(model, x, target, mask, ctx=None):
    if mask.sum().item() == 0:
        return math.nan
    pred = model(x, ctx)
    loss = ((pred - target) ** 2)[mask].mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    s = 0.0
    for p in model.parameters():
        if p.grad is not None:
            s += float(torch.sum(p.grad.detach() ** 2).item())
    model.zero_grad(set_to_none=True)
    return math.sqrt(max(s, 0.0))


def temporal_attention_entropy(seq_h: torch.Tensor) -> float:
    """Proxy attention entropy from final-state similarity over time."""
    if seq_h.ndim != 3 or seq_h.shape[1] < 2:
        return math.nan
    B, _, H = seq_h.shape
    q = seq_h[:, -1, :]
    score = torch.matmul(seq_h, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(max(H, 1))
    alpha = torch.softmax(score, dim=1)
    ent = -(alpha * torch.log(alpha + 1e-12)).sum(dim=1)
    return float(ent.mean().item())


def temporal_hidden_autocorr(seq_h: torch.Tensor, lags=(1, 3, 6, 12, 24)) -> float:
    if seq_h.ndim != 3 or seq_h.shape[1] < 2:
        return math.nan
    B, L, _ = seq_h.shape
    vals = []
    for lag in lags:
        if lag >= L:
            continue
        a = seq_h[:, :L - lag, :].reshape(-1)
        b = seq_h[:, lag:, :].reshape(-1)
        a = a - a.mean()
        b = b - b.mean()
        den = torch.sqrt((a * a).sum() * (b * b).sum())
        if float(den.item()) > 0:
            vals.append(float((a * b).sum().item() / den.item()))
    if not vals:
        return math.nan
    return float(np.mean(vals))


def compute_diagnostics_snapshot(
    model,
    backbone_name: str,
    dl_src_val,
    dl_tgt_val,
    dl_tgt_diag,
    device,
    normalizer,
    tp_scale_mm,
    thresholds,
    main_key,
    use_m3=False,
    retriever=None,
    k=0,
    max_batches: int | None = 20,
):
    was_training = model.training
    model.eval()
    out = {}

    # M1: loss separation (extreme vs near-zero precipitation).
    pred_t, true_t = predict_mm_arrays(
        model, dl_tgt_val, device, normalizer, tp_scale_mm,
        use_m3=use_m3, retriever=retriever, k=k, max_batches=max_batches
    )
    if pred_t is None:
        out["m1_loss_ratio"] = math.nan
        out["m2_domain_gap_csi"] = math.nan
    else:
        mth = thresholds[main_key]
        zero_th = 0.1
        ext_m = true_t >= mth
        zero_m = true_t <= zero_th
        ext_loss = float(np.mean((pred_t[ext_m] - true_t[ext_m]) ** 2)) if np.any(ext_m) else math.nan
        zero_loss = float(np.mean((pred_t[zero_m] - true_t[zero_m]) ** 2)) if np.any(zero_m) else math.nan
        out["m1_loss_ratio"] = (ext_loss / zero_loss) if (not math.isnan(ext_loss) and not math.isnan(zero_loss) and zero_loss > 0) else math.nan
        tgt_met = compute_metrics(pred_t, true_t, thresholds, main_key)

        pred_s, true_s = predict_mm_arrays(
            model, dl_src_val, device, normalizer, tp_scale_mm,
            use_m3=False, retriever=None, k=0, max_batches=max_batches
        )
        if pred_s is None:
            out["m2_domain_gap_csi"] = math.nan
        else:
            src_met = compute_metrics(pred_s, true_s, thresholds, main_key)
            out["m2_domain_gap_csi"] = float(src_met["csi"] - tgt_met["csi"])

    # M1: gradient norm gap between extreme and near-zero classes.
    try:
        x_t, y_t, _ = next(iter(dl_tgt_diag))
        x_t = x_t.to(device)
        y_t = y_t.to(device)
        ctx_t = _build_context(model, x_t, use_m3, retriever, k)
        event_norm = tp_mm_to_norm(thresholds[main_key], normalizer, tp_scale_mm)
        zero_norm = tp_mm_to_norm(0.0, normalizer, tp_scale_mm)
        g_ext = masked_grad_norm(model, x_t, y_t, y_t >= event_norm, ctx_t)
        g_zero = masked_grad_norm(model, x_t, y_t, y_t <= zero_norm, ctx_t)
        out["m1_grad_gap"] = (g_ext - g_zero) if (not math.isnan(g_ext) and not math.isnan(g_zero)) else math.nan
    except Exception:
        out["m1_grad_gap"] = math.nan

    # M2: representation-level MMD on source/target validation batches.
    try:
        x_sv, _, _ = next(iter(dl_src_val))
        x_tv, _, _ = next(iter(dl_tgt_val))
        x_sv = x_sv.to(device)
        x_tv = x_tv.to(device)
        h_s = model.encode(x_sv)
        h_t = model.encode(x_tv)
        out["m2_mmd"] = float(DomainAlignmentLoss()(h_s, h_t).item())
    except Exception:
        out["m2_mmd"] = math.nan

    # M3: architecture-specific context utilization diagnostics.
    try:
        x_d, _, _ = next(iter(dl_tgt_diag))
        x_d = x_d.to(device)
        seq_h = model.encode(x_d, return_sequence=True)
        if backbone_name in {"transformer", "informer"}:
            out["m3_attn_entropy"] = temporal_attention_entropy(seq_h)
            out["m3_hidden_autocorr"] = math.nan
        else:
            out["m3_attn_entropy"] = math.nan
            out["m3_hidden_autocorr"] = temporal_hidden_autocorr(seq_h)
    except Exception:
        out["m3_attn_entropy"] = math.nan
        out["m3_hidden_autocorr"] = math.nan

    if was_training:
        model.train()
    return out


# ═══════════════════════════════════════════════════════════════════════
#  LR Scheduler
# ═══════════════════════════════════════════════════════════════════════

def cosine_lr(optimizer, warmup, total):
    def f(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return max(0, 0.5 * (1 + math.cos(math.pi * p)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


# ═══════════════════════════════════════════════════════════════════════
#  Training Pipeline
# ═══════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, scheduler, loss_fn, device,
                max_grad_norm=1.0, ema=None,
                use_m3=False, retriever=None, k=0):
    model.train()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        ctx = None
        if use_m3 and retriever and k > 0:
            with torch.no_grad():
                cw = retriever.retrieve_topk(x, k)
                B, K, T, F = cw.shape
                ce = model.encode(cw.reshape(B * K, T, F)).reshape(B, K, -1)
                ctx = ce
        optimizer.zero_grad(set_to_none=True)
        pred = model(x, ctx)
        loss = loss_fn(pred, y)
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler:
            scheduler.step()
        if ema:
            ema.update(model)
        total += loss.item()
        n += 1
    return total / max(n, 1)


def train_epoch_with_alignment(model, src_loader, tgt_loader, optimizer,
                               scheduler, loss_fn, align_fn, device,
                               lambda_align=0.1, max_grad_norm=1.0, ema=None,
                               use_m3=False, retriever=None, k=0):
    """Training with M2 domain alignment (source batch for MMD)."""
    model.train()
    total, n = 0.0, 0
    src_iter = iter(src_loader)
    for x_t, y_t, _ in tgt_loader:
        x_t, y_t = x_t.to(device), y_t.to(device)
        # Get a source batch for alignment
        try:
            x_s, _, _ = next(src_iter)
        except StopIteration:
            src_iter = iter(src_loader)
            x_s, _, _ = next(src_iter)
        x_s = x_s.to(device)

        ctx = None
        if use_m3 and retriever and k > 0:
            with torch.no_grad():
                cw = retriever.retrieve_topk(x_t, k)
                B, K, T, F = cw.shape
                ce = model.encode(cw.reshape(B * K, T, F)).reshape(B, K, -1)
                ctx = ce

        optimizer.zero_grad(set_to_none=True)
        pred = model(x_t, ctx)
        task_loss = loss_fn(pred, y_t)

        # Domain alignment via MMD on encoder representations
        h_s = model.encode(x_s)
        h_t = model.encode(x_t)
        align_loss = align_fn(h_s, h_t)

        loss = task_loss + lambda_align * align_loss
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler:
            scheduler.step()
        if ema:
            ema.update(model)
        total += loss.item()
        n += 1
    return total / max(n, 1)


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="ESDP Framework")
    p.add_argument("--data-dir", default="./data/processed_data")
    p.add_argument("--source-region", default=DEFAULT_SOURCE_REGION)
    p.add_argument(
        "--target-regions",
        default=",".join(DEFAULT_TARGET_REGIONS),
        help="Comma-separated target regions, e.g. East_China,North_China",
    )
    p.add_argument("--backbone", default="gru", choices=BACKBONES)
    p.add_argument("--modules", default="",
                   help="Comma-separated modules to enable: m1,m2,m3")

    # Architecture
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)

    # Data
    p.add_argument("--input-len", type=int, default=168)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)

    # Training
    p.add_argument("--pretrain-epochs", type=int, default=10)
    p.add_argument("--finetune-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=15,
                   help="Early stopping patience (epochs without CSI improvement)")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)

    # M1 params
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--bmse-tau", type=float, default=1.0)
    p.add_argument("--event-percentile", type=float, default=90.0)
    p.add_argument("--event-oversample", type=int, default=3)

    # M2 params
    p.add_argument("--freeze-epochs", type=int, default=3)
    p.add_argument("--partial-epochs", type=int, default=5)
    p.add_argument("--lambda-align", type=float, default=0.1)
    p.add_argument("--few-shot-samples", type=int, default=50000)

    # M3 params
    p.add_argument("--context-k", type=int, default=4)
    p.add_argument("--context-bank-size", type=int, default=4096)
    p.add_argument("--m3-bank-region", choices=["source", "target"],
                   default="source")
    p.add_argument("--m3-gated-residual", action="store_true")
    p.add_argument("--diagnostics-enable", action="store_true")
    p.add_argument("--diagnostics-epochs", default="1,3,5,10,20")
    p.add_argument("--diagnostics-max-batches", type=int, default=20)

    # Metrics
    p.add_argument("--csi-main-key", default="p95_train")
    p.add_argument("--csi-rain-thresholds", default="0.1,1,5,10,20")

    p.add_argument("--quick", action="store_true")
    p.add_argument("--save-json", default="./res/esdp/result.json")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")
    source_region = args.source_region.strip()
    target_regions = parse_region_list(args.target_regions)
    if not source_region:
        raise ValueError("source-region must be non-empty")
    if not target_regions:
        raise ValueError("target-regions must contain at least one region")

    modules = set(m.strip().lower() for m in args.modules.split(",") if m.strip())
    use_m1 = "m1" in modules
    use_m2 = "m2" in modules
    use_m3 = "m3" in modules
    diag_epochs = {
        int(x.strip()) for x in args.diagnostics_epochs.split(",")
        if x.strip() and int(x.strip()) > 0
    }

    print(f"[ESDP] backbone={args.backbone} device={device} "
          f"modules={modules or '(none=baseline)'}")
    print(f"[Regions] source={source_region} targets={target_regions}")
    if args.diagnostics_enable:
        print(f"[Diag] enable=True epochs={sorted(diag_epochs)} "
              f"max_batches={args.diagnostics_max_batches}")

    # ── data ─────────────────────────────────────────────────────────
    dd = Path(args.data_dir)
    src_path = dd / f"{source_region}_2021_matrix.npy"
    if not src_path.exists():
        raise FileNotFoundError(f"Missing source file: {src_path}")
    src_raw = np.load(src_path).astype(np.float32)

    tgt_raw = []
    for r in target_regions:
        p = dd / f"{r}_2021_matrix.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing target file: {p}")
        tgt_raw.append(np.load(p).astype(np.float32))

    splits = get_split_ranges()
    norm = FeatureNormalizer()
    norm.fit(src_raw[:, splits.train[0]:splits.train[1], :])
    src = norm.transform(src_raw)
    tgts = [norm.transform(a) for a in tgt_raw]

    # tp scale & thresholds
    tgt_tp_raw = np.concatenate(
        [a[:, splits.train[0]:splits.train[1], TP_INDEX] for a in tgt_raw]
    ).reshape(-1)
    tp_mm = detect_tp_scale_to_mm(tgt_tp_raw)
    train_tp_mm = np.clip(tgt_tp_raw, 0, None) * tp_mm

    csi_th = OrderedDict()
    csi_th["p90_train"] = float(np.percentile(train_tp_mm, 90))
    csi_th["p95_train"] = float(np.percentile(train_tp_mm, 95))
    for v in [float(x) for x in args.csi_rain_thresholds.split(",") if x.strip()]:
        csi_th[threshold_key(v)] = v

    # ── quick mode ───────────────────────────────────────────────────
    if args.quick:
        mx_src, mx_tgt, mx_test = 2048, 1024, 1024
        ctx_bank = 256
        args.pretrain_epochs = min(args.pretrain_epochs, 2)
        args.finetune_epochs = min(args.finetune_epochs, 3)
        args.freeze_epochs = min(args.freeze_epochs, 1)
        args.partial_epochs = min(args.partial_epochs, 1)
        few_shot = min(args.few_shot_samples, 1024)
    else:
        mx_src, mx_tgt, mx_test = None, args.few_shot_samples, None
        ctx_bank = args.context_bank_size
        few_shot = args.few_shot_samples

    # ── datasets ─────────────────────────────────────────────────────
    src_ds = RegionWindowDataset(
        [src], splits.train, args.input_len, args.horizon,
        max_samples=mx_src, seed=args.seed)
    src_val_ds = RegionWindowDataset(
        [src], splits.val, args.input_len, args.horizon,
        max_samples=mx_test, seed=args.seed)
    tgt_ds = RegionWindowDataset(
        tgts, splits.train, args.input_len, args.horizon,
        max_samples=few_shot, seed=args.seed)
    val_ds = RegionWindowDataset(
        tgts, splits.val, args.input_len, args.horizon,
        max_samples=mx_test, seed=args.seed)
    test_ds = RegionWindowDataset(
        tgts, splits.test, args.input_len, args.horizon,
        max_samples=mx_test, seed=args.seed)

    print(f"[Data] src={len(src_ds)} src_val={len(src_val_ds)} "
          f"tgt={len(tgt_ds)} val={len(val_ds)} test={len(test_ds)} "
          f"tp_scale={tp_mm}")

    # ── M1 setup ─────────────────────────────────────────────────────
    if use_m1:
        src_labels = src_ds.get_all_labels(min(len(src_ds), 10000))
        event_cfg = EventConfig.from_labels(
            src_labels, norm, tp_mm, args.event_percentile)
        loss_fn = FocalBalancedMSE(gamma=args.focal_gamma, tau=args.bmse_tau)
        loss_fn.fit(src_labels)
        sampler = build_stratified_sampler(
            tgt_ds, event_cfg.event_threshold_norm, args.event_oversample)
        print(f"[M1] event_th={event_cfg.event_threshold_mm:.2f}mm "
              f"event_ratio={event_cfg.event_ratio:.3f} "
              f"focal_gamma={args.focal_gamma}")
    else:
        loss_fn = nn.MSELoss()
        sampler = None
        event_cfg = None

    # ── M3 setup ─────────────────────────────────────────────────────
    retriever = None
    if use_m3:
        bank_ds = src_ds if args.m3_bank_region == "source" else tgt_ds
        retriever = EventSignatureRetriever.from_dataset(
            bank_ds, ctx_bank, args.seed).to(device)
        print(f"[M3] bank={args.m3_bank_region} "
              f"context_bank={min(ctx_bank, len(bank_ds))} "
              f"k={args.context_k} gated={args.m3_gated_residual}")

    # ── model ────────────────────────────────────────────────────────
    model = ESDPModel(
        backbone_name=args.backbone,
        in_features=N_FEATURES,
        hidden_dim=args.hidden_dim,
        horizon=args.horizon,
        dropout=args.dropout,
        use_cross_attention=use_m3,
        m3_gated_residual=args.m3_gated_residual,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] {args.backbone} params={params:,}")

    # ── M2 setup ─────────────────────────────────────────────────────
    align_fn = DomainAlignmentLoss() if use_m2 else None
    unfreezer = CurriculumUnfreezer(
        model, args.freeze_epochs, args.partial_epochs) if use_m2 else None

    # ── history ──────────────────────────────────────────────────────
    history = {
        "config": vars(args),
        "device": str(device),
        "regions": {"source": source_region, "targets": target_regions},
        "modules": sorted(modules),
        "tp_scale_to_mm": tp_mm,
        "csi_thresholds": csi_th,
        "dataset_sizes": {"src": len(src_ds), "src_val": len(src_val_ds),
                         "tgt": len(tgt_ds),
                         "val": len(val_ds), "test": len(test_ds)},
        "stages": [],
    }
    if args.diagnostics_enable:
        history["diagnostics"] = []
    best_csi, best_log = -1.0, None

    # ── stage 1: source pretraining (if M2 enabled) ──────────────────
    use_pretrain = use_m2
    if use_pretrain:
        print(f"\n=== Stage 1: Source Pretraining ({args.pretrain_epochs} ep) ===")
        dl_src = DataLoader(src_ds, args.batch_size, shuffle=True,
                            num_workers=args.num_workers,
                            drop_last=len(src_ds) >= args.batch_size)
        dl_val = DataLoader(val_ds, args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        total_steps = len(dl_src) * args.pretrain_epochs
        sched = cosine_lr(opt, int(total_steps * args.warmup_ratio), total_steps)
        ema = EMA(model, args.ema_decay)

        for ep in range(1, args.pretrain_epochs + 1):
            avg = train_epoch(model, dl_src, opt, sched, loss_fn, device,
                              args.max_grad_norm, ema)
            ema.apply(model)
            met = evaluate_model(model, dl_val, device, norm, csi_th,
                                 args.csi_main_key, tp_mm,
                                 region_names=target_regions)
            ema.restore(model)
            log = {"stage": "pretrain", "epoch": ep, "loss": avg, **met}
            history["stages"].append(log)
            c = met.get("csi", 0) or 0
            if c > best_csi:
                best_csi, best_log = c, log
            print(f"  [PT {ep:02d}] loss={avg:.4f} rmse={met['rmse']:.4f} "
                  f"csi={c:.4f}")

    # ── stage 2: target finetuning ───────────────────────────────────
    n_ft = args.finetune_epochs
    print(f"\n=== Stage 2: Target Finetuning ({n_ft} ep) ===")

    use_sampler = use_m1 and sampler is not None
    dl_tgt = DataLoader(
        tgt_ds, args.batch_size,
        shuffle=(not use_sampler), sampler=sampler if use_sampler else None,
        num_workers=args.num_workers,
        drop_last=len(tgt_ds) >= args.batch_size)
    dl_tgt_diag = DataLoader(
        tgt_ds, args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        drop_last=len(tgt_ds) >= args.batch_size)
    dl_val = DataLoader(val_ds, args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    dl_src_val = DataLoader(src_val_ds, args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    dl_test = DataLoader(test_ds, args.batch_size, shuffle=False,
                         num_workers=args.num_workers)
    # Source loader for M2 alignment
    dl_src_align = None
    if use_m2 and align_fn:
        dl_src_align = DataLoader(
            src_ds, args.batch_size, shuffle=True,
            num_workers=args.num_workers,
            drop_last=len(src_ds) >= args.batch_size)

    ema = EMA(model, args.ema_decay)

    # ── Create optimizer ONCE; only rebuild on M2 phase transitions ──
    prev_phase = None
    opt = None
    patience_counter = 0
    best_ft_csi = -1.0
    best_state = None

    if not unfreezer:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for ep in range(1, n_ft + 1):
        # M2: curriculum unfreezing — only rebuild optimizer on phase change
        if unfreezer:
            pg, phase = unfreezer.apply(ep, args.lr)
            if phase != prev_phase:
                opt = torch.optim.AdamW(pg, weight_decay=1e-4)
                prev_phase = phase
        else:
            phase = "full"

        sched = cosine_lr(opt, int(len(dl_tgt) * args.warmup_ratio),
                          len(dl_tgt))

        if use_m2 and dl_src_align and phase != "head_only":
            avg = train_epoch_with_alignment(
                model, dl_src_align, dl_tgt, opt, sched, loss_fn,
                align_fn, device, args.lambda_align, args.max_grad_norm, ema,
                use_m3, retriever, args.context_k)
        else:
            avg = train_epoch(model, dl_tgt, opt, sched, loss_fn, device,
                              args.max_grad_norm, ema,
                              use_m3, retriever, args.context_k)

        ema.apply(model)
        met = evaluate_model(model, dl_val, device, norm, csi_th,
                             args.csi_main_key, tp_mm, use_m3, retriever,
                             args.context_k, target_regions)
        ema.restore(model)

        diag_log = None
        if args.diagnostics_enable and ep in diag_epochs:
            diag_log = compute_diagnostics_snapshot(
                model=model,
                backbone_name=args.backbone,
                dl_src_val=dl_src_val,
                dl_tgt_val=dl_val,
                dl_tgt_diag=dl_tgt_diag,
                device=device,
                normalizer=norm,
                tp_scale_mm=tp_mm,
                thresholds=csi_th,
                main_key=args.csi_main_key,
                use_m3=use_m3,
                retriever=retriever,
                k=args.context_k,
                max_batches=args.diagnostics_max_batches,
            )
            history["diagnostics"].append({"stage": "finetune", "epoch": ep, **diag_log})

        log = {"stage": "finetune", "epoch": ep, "loss": avg,
               "phase": phase, **met}
        history["stages"].append(log)
        c = met.get("csi", 0) or 0
        if c > best_csi:
            best_csi, best_log = c, log
        # Track finetune-specific best for early stopping
        if c > best_ft_csi:
            best_ft_csi = c
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
        tag = f" [{phase}]" if unfreezer else ""
        print(f"  [FT {ep:02d}{tag}] loss={avg:.4f} "
              f"rmse={met['rmse']:.4f} csi={c:.4f}")
        if diag_log is not None:
            print(f"    [Diag] m1_ratio={diag_log.get('m1_loss_ratio', math.nan):.4f} "
                  f"m2_gap={diag_log.get('m2_domain_gap_csi', math.nan):.4f} "
                  f"m2_mmd={diag_log.get('m2_mmd', math.nan):.4f}")
        # Early stopping
        if patience_counter >= args.patience and ep > args.freeze_epochs + args.partial_epochs:
            print(f"  [Early stop] No CSI improvement for {args.patience} epochs")
            break

    # Restore best finetune checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    # ── final test (single report, no model selection) ──────────────
    final_test = evaluate_model(
        model, dl_test, device, norm, csi_th, args.csi_main_key,
        tp_mm, use_m3, retriever, args.context_k, target_regions
    )
    history["final_test"] = final_test

    # ── summary ──────────────────────────────────────────────────────
    history["best"] = best_log
    if best_log:
        print(f"\n[Best] stage={best_log['stage']} ep={best_log['epoch']} "
              f"csi={best_log.get('csi', 0):.4f} rmse={best_log['rmse']:.4f}")
    print(f"[Final-Test] csi={final_test.get('csi', math.nan):.4f} "
          f"rmse={final_test.get('rmse', math.nan):.4f}")

    out = Path(args.save_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"[Done] → {out}")


if __name__ == "__main__":
    main()
