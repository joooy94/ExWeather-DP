"""
ESDA-v2 Batch Experiment Runner
================================
Runs all ablation variants and produces a comparison table.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


V2_VARIANTS = {
    "v2_baseline":  "Baseline (MSE only)",
    "v2_focal":     "+ FocalBMSE Loss",
    "v2_pretrain":  "+ Source Pretrain",
    "v2_full":      "Full (Focal+Pretrain+MultiScale+Oversample)",
    "v2_incontext": "Full + CrossAttn Retrieval",
    "v2_evt":       "Full + Improved EVT",
}


def parse_args():
    p = argparse.ArgumentParser(description="Run all ESDA-v2 ablation experiments")
    p.add_argument("--data-dir", type=str, default="./processed_data")
    p.add_argument("--out-dir", type=str, default="./res/v2_ablation")
    p.add_argument("--pretrain-epochs", type=int, default=10)
    p.add_argument("--finetune-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--variants", type=str, default=None,
                   help="Comma-separated list of variants to run (default: all)")
    p.add_argument("--best-by", type=str, default="csi",
                   help="Metric to select best epoch by")
    return p.parse_args()


def run_one(args, variant: str, out_dir: Path) -> Path:
    json_path = out_dir / f"{variant}.json"
    cmd = [
        sys.executable, "train_esda_v2.py",
        "--data-dir", args.data_dir,
        "--variant", variant,
        "--pretrain-epochs", str(args.pretrain_epochs),
        "--finetune-epochs", str(args.finetune_epochs),
        "--batch-size", str(args.batch_size),
        "--hidden-dim", str(args.hidden_dim),
        "--save-json", str(json_path),
    ]
    if args.quick:
        cmd.append("--quick")

    print(f"\n{'='*60}")
    print(f"Running: {variant} ({V2_VARIANTS.get(variant, variant)})")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    if result.returncode != 0:
        print(f"[ERROR] {variant} failed with return code {result.returncode}")
    return json_path


def load_results(json_path: Path, best_by: str) -> dict | None:
    if not json_path.exists():
        return None
    with open(json_path) as f:
        data = json.load(f)

    stages = data.get("stages", [])
    if not stages:
        return None

    higher = best_by in {"csi", "acc"}
    best = None
    for s in stages:
        val = s.get(best_by, float("-inf") if higher else float("inf"))
        if val is None or (isinstance(val, float) and not (val == val)):  # nan check
            continue
        if best is None:
            best = s
        elif higher and val > best.get(best_by, float("-inf")):
            best = s
        elif not higher and val < best.get(best_by, float("inf")):
            best = s

    return best


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.variants:
        variants = [v.strip() for v in args.variants.split(",")]
    else:
        variants = list(V2_VARIANTS.keys())

    results = {}
    for variant in variants:
        json_path = run_one(args, variant, out_dir)
        best = load_results(json_path, args.best_by)
        if best:
            results[variant] = best
        else:
            print(f"[WARN] No valid results for {variant}")

    # Print comparison table
    print(f"\n{'='*80}")
    print(f"ABLATION RESULTS (best by {args.best_by})")
    print(f"{'='*80}")
    print(f"{'Variant':<25} {'Stage':<10} {'Epoch':<6} {'CSI':<10} {'RMSE':<10} "
          f"{'MAE':<10} {'Tail-RMSE':<12} {'ACC':<10}")
    print("-" * 93)
    for variant in variants:
        if variant in results:
            r = results[variant]
            print(f"{variant:<25} {r.get('stage','?'):<10} {r.get('epoch','?'):<6} "
                  f"{r.get('csi', 0):<10.4f} {r.get('rmse', 0):<10.4f} "
                  f"{r.get('mae', 0):<10.4f} {r.get('tail_rmse', 0):<12.4f} "
                  f"{r.get('acc', 0):<10.4f}")

            # Per-region
            for region, rm in r.get("per_region", {}).items():
                print(f"  └─ {region:<21} {'':10} {'':6} "
                      f"{rm.get('csi', 0):<10.4f} {rm.get('rmse', 0):<10.4f} "
                      f"{rm.get('mae', 0):<10.4f} {rm.get('tail_rmse', 0):<12.4f} "
                      f"{rm.get('acc', 0):<10.4f}")

    # Save summary
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
