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
    ):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone}")
        if backbone == "transformer" and hidden_dim % transformer_heads != 0:
            raise ValueError("hidden_dim must be divisible by transformer_heads for transformer backbone.")

        self.backbone = backbone
        self.hidden_dim = hidden_dim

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

    pred_phys = normalizer.inverse_tp(pred_arr)
    true_phys = normalizer.inverse_tp(true_arr)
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
    parser = argparse.ArgumentParser(description="Train baseline/DA/Meta/ESDA on station-level ERA5 matrices.")
    parser.add_argument("--data-dir", type=str, default="./processed_data")
    parser.add_argument("--variant", type=str, default="esda", choices=["baseline", "da", "meta", "esda"])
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
    parser.add_argument("--csi-rain-thresholds", type=str, default="0.1,1,5,10")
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

    train_tp_norm = source[:, splits.train[0] : splits.train[1], TP_INDEX].reshape(-1)
    extreme_threshold = float(np.percentile(train_tp_norm, 95))

    train_tp_phys = np.clip(source_raw[:, splits.train[0] : splits.train[1], TP_INDEX].reshape(-1), 0.0, None)
    csi_thresholds = OrderedDict()
    csi_thresholds["p90_train"] = float(np.percentile(train_tp_phys, 90))
    csi_thresholds["p95_train"] = float(np.percentile(train_tp_phys, 95))
    for value in parse_rain_thresholds(args.csi_rain_thresholds):
        csi_thresholds[threshold_key(value)] = float(value)
    if args.csi_main_key not in csi_thresholds:
        raise ValueError(f"--csi-main-key={args.csi_main_key} not found in thresholds {list(csi_thresholds.keys())}")

    max_train = 4096 if args.quick else None
    max_meta = 1024 if args.quick else None
    max_target = 4096 if args.quick else None
    max_test = 2048 if args.quick else None

    src_train_ds = RegionWindowDataset(
        arrays=[source],
        time_range=splits.train,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=True,
        max_samples=max_train,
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
        extreme_threshold=extreme_threshold,
        max_samples=max_meta,
        seed=args.seed,
    )
    tgt_train_ds = RegionWindowDataset(
        arrays=targets,
        time_range=splits.train,
        input_len=args.input_len,
        horizon=args.horizon,
        target_index=TP_INDEX,
        stride=args.stride,
        with_labels=False,
        max_samples=max_target,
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

    if len(src_train_ds) == 0 or len(tgt_train_ds) == 0 or len(tgt_test_ds) == 0:
        raise RuntimeError("One or more datasets are empty. Check split windows and input/horizon settings.")
    if args.variant in {"meta", "esda"} and len(src_meta_ds) == 0:
        raise RuntimeError("Meta dataset is empty. Lower threshold or change split.")

    src_train_loader = DataLoader(src_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    src_meta_loader = DataLoader(src_meta_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=False)
    tgt_train_loader = DataLoader(tgt_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=False)
    tgt_test_loader = DataLoader(tgt_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = ESDARegressor(
        in_features=len(FEATURES),
        hidden_dim=args.hidden_dim,
        horizon=args.horizon,
        backbone=args.backbone,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history = {
        "config": vars(args),
        "device": str(device),
        "dataset_sizes": {
            "src_train": len(src_train_ds),
            "src_meta": len(src_meta_ds),
            "tgt_train": len(tgt_train_ds),
            "tgt_test": len(tgt_test_ds),
        },
        "csi_thresholds": csi_thresholds,
        "epochs": [],
    }

    print(
        f"[Data] src_train={len(src_train_ds)} src_meta={len(src_meta_ds)} "
        f"tgt_train={len(tgt_train_ds)} tgt_test={len(tgt_test_ds)} input_len={args.input_len}"
    )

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

            if args.variant == "baseline":
                total_loss = src_loss
            elif args.variant == "meta":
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
            else:
                _, dom_tgt = model(x_tgt, grl_lambda=1.0)
                adv_loss = domain_adv_loss(dom_src, dom_tgt)
                if args.variant == "da":
                    total_loss = src_loss + args.lambda_adv * adv_loss
                else:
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
            region_names=TARGET_REGIONS,
        )
        epoch_log = {"epoch": epoch, "train_loss": float(np.mean(step_losses)), **eval_metrics}
        history["epochs"].append(epoch_log)

        region_text = []
        for region_name, metrics in eval_metrics.get("per_region", {}).items():
            region_text.append(f"{region_name}:rmse={metrics['rmse']:.4f}/csi={metrics['csi']:.4f}")
        region_summary = " | ".join(region_text)
        print(
            f"[Epoch {epoch:02d}] "
            f"loss={epoch_log['train_loss']:.4f} "
            f"rmse={epoch_log['rmse']:.4f} "
            f"tail_rmse={epoch_log['tail_rmse']:.4f} "
            f"csi({args.csi_main_key})={epoch_log['csi']:.4f} "
            f"acc={epoch_log['acc']:.4f} "
            f"{region_summary}"
        )

    save_path = Path(args.save_json)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"[Done] metrics saved to {save_path}")


if __name__ == "__main__":
    main()
