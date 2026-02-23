import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


MODEL_VARIANTS = {
    "Model_A": "baseline",
    "Model_B": "da",
    "Model_C": "meta",
    "Ours": "esda",
}
BACKBONES = ["cnn", "lstm", "gru", "transformer"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run classic baselines + Model_A/B/C/Ours and aggregate metrics.")
    parser.add_argument("--train-script", type=str, default="./train_esda.py")
    parser.add_argument("--data-dir", type=str, default="./processed_data")
    parser.add_argument("--out-dir", type=str, default="./processed_data/experiments")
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--best-by", type=str, default="csi_p95_train")
    parser.add_argument("--csi-main-key", type=str, default="p95_train")
    parser.add_argument("--csi-rain-thresholds", type=str, default="0.1,1,5,10")
    parser.add_argument("--classic-backbones", type=str, default="lstm,gru,transformer")
    parser.add_argument("--backbone", type=str, default="auto", help="Backbone for Model_A/B/C/Ours. Use 'auto' to select best baseline backbone.")
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def parse_backbone_list(raw: str) -> list[str]:
    items = []
    for x in raw.split(","):
        x = x.strip().lower()
        if not x:
            continue
        if x not in BACKBONES:
            raise ValueError(f"Unsupported backbone in --classic-backbones: {x}")
        if x not in items:
            items.append(x)
    return items


def metric_higher_is_better(metric_name: str) -> bool:
    return metric_name == "acc" or metric_name.startswith("csi")


def read_metric_value(epoch_metrics: dict, metric_name: str):
    if metric_name in epoch_metrics:
        return epoch_metrics.get(metric_name)
    if metric_name.startswith("csi_"):
        key = metric_name.replace("csi_", "", 1)
        return epoch_metrics.get("csi_by_threshold", {}).get(key)
    return None


def run_one_model(args, model_name: str, variant: str, backbone: str, out_dir: Path) -> Path:
    out_json = out_dir / f"{model_name}_metrics.json"
    cmd = [
        sys.executable,
        str(Path(args.train_script).resolve()),
        "--data-dir",
        str(Path(args.data_dir).resolve()),
        "--variant",
        variant,
        "--backbone",
        backbone,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--input-len",
        str(args.input_len),
        "--horizon",
        str(args.horizon),
        "--stride",
        str(args.stride),
        "--hidden-dim",
        str(args.hidden_dim),
        "--transformer-heads",
        str(args.transformer_heads),
        "--transformer-layers",
        str(args.transformer_layers),
        "--dropout",
        str(args.dropout),
        "--lr",
        str(args.lr),
        "--lambda-adv",
        str(args.lambda_adv),
        "--meta-inner-lr",
        str(args.meta_inner_lr),
        "--seed",
        str(args.seed),
        "--csi-main-key",
        str(args.csi_main_key),
        "--csi-rain-thresholds",
        str(args.csi_rain_thresholds),
        "--save-json",
        str(out_json.resolve()),
    ]
    if args.quick:
        cmd.append("--quick")

    print(f"[Run] {model_name} ({variant}, backbone={backbone})")
    subprocess.run(cmd, check=True)
    return out_json


def load_best_epoch(metrics_path: Path, best_by: str) -> tuple[int, dict]:
    with open(metrics_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    epochs = obj.get("epochs", [])
    if not epochs:
        raise RuntimeError(f"No epoch metrics in {metrics_path}")

    higher_is_better = metric_higher_is_better(best_by)
    best_epoch_idx = None
    best_value = None
    for idx, epoch in enumerate(epochs):
        value = read_metric_value(epoch, best_by)
        if value is None:
            continue
        if best_value is None:
            best_value = value
            best_epoch_idx = idx
            continue
        if higher_is_better and value > best_value:
            best_value = value
            best_epoch_idx = idx
        if (not higher_is_better) and value < best_value:
            best_value = value
            best_epoch_idx = idx
    if best_epoch_idx is None:
        raise RuntimeError(f"Metric '{best_by}' not found in epochs of {metrics_path}")
    return best_epoch_idx + 1, epochs[best_epoch_idx]


def flatten_row(model_name: str, variant: str, backbone: str, best_epoch: int, best_by: str, epoch_metrics: dict) -> dict:
    row = {
        "model": model_name,
        "variant": variant,
        "backbone": backbone,
        "best_epoch": best_epoch,
        "best_by": best_by,
        "best_value": read_metric_value(epoch_metrics, best_by),
        "train_loss": epoch_metrics.get("train_loss"),
        "rmse": epoch_metrics.get("rmse"),
        "mae": epoch_metrics.get("mae"),
        "tail_rmse": epoch_metrics.get("tail_rmse"),
        "csi": epoch_metrics.get("csi"),
        "acc": epoch_metrics.get("acc"),
    }

    for key, value in epoch_metrics.get("csi_by_threshold", {}).items():
        row[f"csi_{key}"] = value

    per_region = epoch_metrics.get("per_region", {})
    for region in ["East_China", "North_China"]:
        metrics = per_region.get(region, {})
        row[f"{region}_rmse"] = metrics.get("rmse")
        row[f"{region}_tail_rmse"] = metrics.get("tail_rmse")
        row[f"{region}_csi"] = metrics.get("csi")
        row[f"{region}_acc"] = metrics.get("acc")
        for key, value in metrics.get("csi_by_threshold", {}).items():
            row[f"{region}_csi_{key}"] = value
    return row


def build_headers(rows: list[dict]) -> list[str]:
    headers = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                headers.append(key)
                seen.add(key)
    return headers


def write_outputs(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    headers = build_headers(rows)
    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            values = [row.get(h, "") for h in headers]
            f.write("| " + " | ".join(str(v) for v in values) + " |\n")

    print(f"[Done] summary written to {json_path}")
    print(f"[Done] summary written to {csv_path}")
    print(f"[Done] summary written to {md_path}")


def pick_best_baseline_backbone(rows: list[dict], best_by: str) -> str:
    baseline_rows = [row for row in rows if row.get("variant") == "baseline" and row.get("model", "").startswith("Baseline_")]
    if not baseline_rows:
        raise RuntimeError("No baseline rows available for auto backbone selection.")
    higher_is_better = metric_higher_is_better(best_by)
    best_row = None
    for row in baseline_rows:
        value = row.get("best_value")
        if value is None:
            continue
        if best_row is None:
            best_row = row
            continue
        if higher_is_better and value > best_row["best_value"]:
            best_row = row
        if (not higher_is_better) and value < best_row["best_value"]:
            best_row = row
    if best_row is None:
        raise RuntimeError("Failed to pick baseline backbone due to missing best_value.")
    return best_row["backbone"]


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backbone != "auto" and args.backbone not in BACKBONES:
        raise ValueError(f"Unsupported --backbone: {args.backbone}")

    classic_backbones = parse_backbone_list(args.classic_backbones)
    rows = []

    # 1) classic baselines
    for backbone in classic_backbones:
        model_name = f"Baseline_{backbone.upper()}"
        metrics_path = run_one_model(args, model_name=model_name, variant="baseline", backbone=backbone, out_dir=out_dir)
        best_epoch, epoch_metrics = load_best_epoch(metrics_path, args.best_by)
        rows.append(flatten_row(model_name, "baseline", backbone, best_epoch, args.best_by, epoch_metrics))

    # 2) A/B/C/Ours with selected backbone
    if args.backbone == "auto":
        selected_backbone = pick_best_baseline_backbone(rows, args.best_by)
        print(f"[Auto] selected backbone for A/B/C/Ours: {selected_backbone}")
    else:
        selected_backbone = args.backbone

    for model_name, variant in MODEL_VARIANTS.items():
        metrics_path = run_one_model(
            args,
            model_name=model_name,
            variant=variant,
            backbone=selected_backbone,
            out_dir=out_dir,
        )
        best_epoch, epoch_metrics = load_best_epoch(metrics_path, args.best_by)
        rows.append(flatten_row(model_name, variant, selected_backbone, best_epoch, args.best_by, epoch_metrics))

    write_outputs(rows, out_dir)


if __name__ == "__main__":
    main()
