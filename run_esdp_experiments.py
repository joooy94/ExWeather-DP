"""
ESDP Batch Experiment Runner
==============================
Runs the full backbone × module ablation matrix.

Usage:
  python run_esdp_experiments.py --quick                    # Mac smoke test
  python run_esdp_experiments.py --out-dir res/esdp_full    # Server full run
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Experiment matrix: (name, backbone, modules)
EXPERIMENTS = [
    # Row 1: Backbone-only baselines
    ("gru_base",          "gru",         ""),
    ("lstm_base",         "lstm",        ""),
    ("transformer_base",  "transformer", ""),
    ("informer_base",     "informer",    ""),

    # Row 2: + M1 (Event-Balanced Training)
    ("gru_m1",            "gru",         "m1"),
    ("lstm_m1",           "lstm",        "m1"),
    ("transformer_m1",    "transformer", "m1"),
    ("informer_m1",       "informer",    "m1"),

    # Row 3: + M1 + M2 (+ Progressive Domain Transfer)
    ("gru_m12",           "gru",         "m1,m2"),
    ("lstm_m12",          "lstm",        "m1,m2"),
    ("transformer_m12",   "transformer", "m1,m2"),
    ("informer_m12",      "informer",    "m1,m2"),

    # Row 4: + M1 + M2 + M3 = Full ESDP (Ours)
    ("gru_esdp",          "gru",         "m1,m2,m3"),
    ("lstm_esdp",         "lstm",        "m1,m2,m3"),
    ("transformer_esdp",  "transformer", "m1,m2,m3"),
    ("informer_esdp",     "informer",    "m1,m2,m3"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./processed_data")
    p.add_argument("--out-dir", default="./res/esdp_ablation")
    p.add_argument("--pretrain-epochs", type=int, default=10)
    p.add_argument("--finetune-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--freeze-epochs", type=int, default=3)
    p.add_argument("--partial-epochs", type=int, default=5)
    p.add_argument("--lambda-align", type=float, default=0.1)
    p.add_argument("--event-oversample", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--filter", default="",
                   help="Only run experiments containing this substring")
    return p.parse_args()


def run_one(args, name, backbone, modules, out_dir):
    json_path = out_dir / f"{name}.json"
    cmd = [
        sys.executable, "train_esdp.py",
        "--data-dir", args.data_dir,
        "--backbone", backbone,
        "--modules", modules,
        "--pretrain-epochs", str(args.pretrain_epochs),
        "--finetune-epochs", str(args.finetune_epochs),
        "--batch-size", str(args.batch_size),
        "--hidden-dim", str(args.hidden_dim),
        "--lr", str(args.lr),
        "--patience", str(args.patience),
        "--freeze-epochs", str(args.freeze_epochs),
        "--partial-epochs", str(args.partial_epochs),
        "--lambda-align", str(args.lambda_align),
        "--event-oversample", str(args.event_oversample),
        "--num-workers", str(args.num_workers),
        "--n-layers", str(args.n_layers),
        "--save-json", str(json_path),
    ]
    if args.quick:
        cmd.append("--quick")

    print(f"\n{'─'*60}")
    print(f"  {name} │ backbone={backbone} modules={modules or 'none'}")
    print(f"{'─'*60}")
    r = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    if r.returncode != 0:
        print(f"  ✗ FAILED (exit {r.returncode})")
    return json_path


def load_best(path, metric="csi"):
    if not path.exists():
        return None
    data = json.load(open(path))
    stages = data.get("stages", [])
    if not stages:
        return None
    best = max(stages, key=lambda s: s.get(metric, -1) or -1)
    return best


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exps = EXPERIMENTS
    if args.filter:
        exps = [(n, b, m) for n, b, m in exps if args.filter in n]

    results = {}
    for name, backbone, modules in exps:
        jp = run_one(args, name, backbone, modules, out_dir)
        best = load_best(jp)
        if best:
            results[name] = best

    # Print table
    print(f"\n{'═'*100}")
    print(f"  ESDP ABLATION RESULTS (best by CSI)")
    print(f"{'═'*100}")
    print(f"{'Name':<22} {'Backbone':<14} {'Modules':<10} {'Stage':<10} "
          f"{'Ep':<4} {'CSI':<8} {'RMSE':<8} {'Tail-RMSE':<10} {'ACC':<8}")
    print(f"{'─'*100}")

    for name, backbone, modules in exps:
        if name not in results:
            continue
        r = results[name]
        m_str = modules or "—"
        print(f"{name:<22} {backbone:<14} {m_str:<10} "
              f"{r.get('stage','?'):<10} {r.get('epoch','?'):<4} "
              f"{r.get('csi',0):<8.4f} {r.get('rmse',0):<8.4f} "
              f"{r.get('tail_rmse',0):<10.4f} {r.get('acc',0):<8.4f}")
        for region, rm in r.get("per_region", {}).items():
            print(f"  └─ {region:<17} {'':14} {'':10} {'':10} {'':4} "
                  f"{rm.get('csi',0):<8.4f} {rm.get('rmse',0):<8.4f} "
                  f"{rm.get('tail_rmse',0):<10.4f} {rm.get('acc',0):<8.4f}")

    summary = out_dir / "summary.json"
    json.dump(results, open(summary, "w"), indent=2, ensure_ascii=False)
    print(f"\n[Done] Summary → {summary}")


if __name__ == "__main__":
    main()
