"""
ESDP Batch Experiment Runner
============================
Profile-driven experiment orchestration for local smoke tests and server runs.

Examples:
  # Local pipeline smoke (fast)
  conda run -n weather python run_esdp_experiments.py --profile local_smoke

  # Server full run (paper matrix)
  conda run -n weather python run_esdp_experiments.py --profile server_full \
    --data-dir /path/to/processed_data --out-dir /path/to/res/esdp_full --seeds 42,43,44
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

BACKBONES = ["gru", "lstm", "transformer", "informer"]
DEFAULT_BACKBONES = ",".join(BACKBONES)
DEFAULT_OUT_DIR = "./res/esdp_ablation"

MODULE_ORDER = [
    "",
    "m1",
    "m2",
    "m3",
    "m1,m2",
    "m1,m3",
    "m2,m3",
    "m1,m2,m3",
]

LEGACY_MODULE_ORDER = ["", "m1", "m1,m2", "m1,m2,m3"]
SMOKE_MODULE_ORDER = ["", "m1", "m1,m2,m3"]

MODULE_TAG = {
    "": "base",
    "m1": "m1",
    "m2": "m2",
    "m3": "m3",
    "m1,m2": "m12",
    "m1,m3": "m13",
    "m2,m3": "m23",
    "m1,m2,m3": "esdp",
}


def parse_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_backbones(s: str) -> list[str]:
    vals = parse_csv(s)
    if not vals:
        raise ValueError("At least one backbone is required")
    bad = [b for b in vals if b not in BACKBONES]
    if bad:
        raise ValueError(f"Unknown backbones: {bad}; allowed={BACKBONES}")
    # Preserve order, drop duplicates.
    out = []
    seen = set()
    for b in vals:
        if b not in seen:
            out.append(b)
            seen.add(b)
    return out


def parse_seeds(s: str) -> list[int]:
    vals = parse_csv(s)
    if not vals:
        raise ValueError("At least one seed is required")
    out = []
    seen = set()
    for v in vals:
        i = int(v)
        if i not in seen:
            out.append(i)
            seen.add(i)
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["custom", "local_smoke", "server_full"],
                   default="custom")
    p.add_argument("--matrix", choices=["legacy16", "paper8", "smoke3"],
                   default="legacy16")

    p.add_argument("--data-dir", default="./data/processed_data")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--source-region", default="South_China")
    p.add_argument("--target-regions", default="East_China,North_China")
    p.add_argument("--per-target", action="store_true",
                   help="Run each target region separately (recommended for paper)")
    p.add_argument("--backbones", default=DEFAULT_BACKBONES,
                   help=f"Comma-separated backbone list (default: {DEFAULT_BACKBONES})")
    p.add_argument("--seeds", default="42",
                   help="Comma-separated random seeds, e.g. 42,43,44")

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
    p.add_argument("--few-shot-samples", type=int, default=50000)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--n-layers", type=int, default=2)

    p.add_argument("--quick", action="store_true")
    p.add_argument("--filter", default="",
                   help="Only run experiments containing this substring")
    p.add_argument("--max-experiments", type=int, default=0,
                   help="Cap number of experiments (after filtering), 0=all")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def apply_profile(args):
    if args.profile == "local_smoke":
        if args.matrix == "legacy16":
            args.matrix = "smoke3"
        if args.backbones == DEFAULT_BACKBONES:
            args.backbones = "gru"
        if args.out_dir == DEFAULT_OUT_DIR:
            args.out_dir = "./res/esdp_local_smoke"
        args.quick = True
        args.pretrain_epochs = min(args.pretrain_epochs, 2)
        args.finetune_epochs = min(args.finetune_epochs, 3)
        args.freeze_epochs = min(args.freeze_epochs, 1)
        args.partial_epochs = min(args.partial_epochs, 1)
        args.few_shot_samples = min(args.few_shot_samples, 1024)
        args.num_workers = 0

    if args.profile == "server_full":
        if args.matrix == "legacy16":
            args.matrix = "paper8"
        if args.out_dir == DEFAULT_OUT_DIR:
            args.out_dir = "./res/esdp_full"
        args.per_target = True


def module_list_for_matrix(name: str) -> list[str]:
    if name == "legacy16":
        return LEGACY_MODULE_ORDER
    if name == "paper8":
        return MODULE_ORDER
    if name == "smoke3":
        return SMOKE_MODULE_ORDER
    raise ValueError(f"Unknown matrix: {name}")


def build_experiments(matrix: str, backbones: list[str]):
    modules = module_list_for_matrix(matrix)
    out = []
    for backbone in backbones:
        for m in modules:
            tag = MODULE_TAG[m]
            name = f"{backbone}_{tag}"
            out.append((name, backbone, m))
    return out


def slug_region(region: str) -> str:
    return (region.lower()
            .replace("_china", "")
            .replace("_", "-")
            .replace(",", "+"))


def run_one(args, name, backbone, modules, seed: int,
            target_regions: str, out_dir: Path):
    region_slug = slug_region(target_regions)
    run_name = f"{name}_{region_slug}_s{seed}"
    json_path = out_dir / f"{run_name}.json"
    cmd = [
        sys.executable, "train_esdp.py",
        "--data-dir", args.data_dir,
        "--source-region", args.source_region,
        "--target-regions", target_regions,
        "--backbone", backbone,
        "--modules", modules,
        "--seed", str(seed),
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
        "--few-shot-samples", str(args.few_shot_samples),
        "--num-workers", str(args.num_workers),
        "--n-layers", str(args.n_layers),
        "--save-json", str(json_path),
    ]
    if args.quick:
        cmd.append("--quick")

    print(f"\n{'─'*76}")
    print(f"  {run_name} │ backbone={backbone} modules={modules or 'none'} "
          f"targets={target_regions}")
    print(f"{'─'*76}")
    r = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    if r.returncode != 0:
        print(f"  ✗ FAILED (exit {r.returncode})")
    return run_name, json_path


def load_best(path: Path, metric="csi"):
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    final_test = data.get("final_test")
    if isinstance(final_test, dict):
        return {"stage": "final_test", "epoch": "-", **final_test}
    stages = data.get("stages", [])
    if not stages:
        return None
    return max(stages, key=lambda s: s.get(metric, -1) or -1)


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    args = parse_args()
    apply_profile(args)

    backbones = parse_backbones(args.backbones)
    seeds = parse_seeds(args.seeds)
    target_regions = parse_csv(args.target_regions)
    if not target_regions:
        raise ValueError("At least one target region is required")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exps = build_experiments(args.matrix, backbones)
    if args.filter:
        exps = [(n, b, m) for n, b, m in exps if args.filter in n]
    if args.max_experiments > 0:
        exps = exps[:args.max_experiments]

    if not exps:
        print("[Skip] No experiments matched filters")
        return

    print("[Config]")
    print(f"  profile={args.profile} matrix={args.matrix}")
    print(f"  source={args.source_region} targets={target_regions} per_target={args.per_target}")
    print(f"  backbones={backbones} seeds={seeds}")
    print(f"  quick={args.quick} out_dir={out_dir}")
    n_target_runs = len(target_regions) if args.per_target else 1
    print(f"  total_runs={len(exps) * len(seeds) * n_target_runs}")

    if args.dry_run:
        for seed in seeds:
            for target in (target_regions if args.per_target else [",".join(target_regions)]):
                for name, backbone, modules in exps:
                    run_name = f"{name}_{slug_region(target)}_s{seed}"
                    print(f"  [dry-run] {run_name} backbone={backbone} modules={modules or 'none'} targets={target}")
        return

    runs = {}
    by_exp = {}
    exp_meta = {}

    for seed in seeds:
        targets_for_seed = target_regions if args.per_target else [",".join(target_regions)]
        for target in targets_for_seed:
            target_key = target if args.per_target else "combined_targets"
            for name, backbone, modules in exps:
                exp_key = f"{name}@{target_key}"
                if exp_key not in by_exp:
                    by_exp[exp_key] = []
                    exp_meta[exp_key] = {
                        "name": name,
                        "backbone": backbone,
                        "modules": modules,
                        "target": target_key,
                    }
                run_name, json_path = run_one(
                    args, name, backbone, modules, seed, target, out_dir
                )
                best = load_best(json_path)
                if best is None:
                    continue
                best = {"seed": seed, "target": target_key, **best}
                runs[run_name] = best
                by_exp[exp_key].append(best)

    print(f"\n{'═'*110}")
    print("  ESDP RESULTS (best by CSI)")
    print(f"{'═'*110}")

    if len(seeds) == 1:
        print(f"{'Name':<24} {'Backbone':<14} {'Modules':<10} {'CSI':<10} {'RMSE':<10} {'Tail-RMSE':<12} {'ACC':<10}")
        print(f"{'─'*110}")
        for exp_key in sorted(by_exp):
            rows = by_exp.get(exp_key, [])
            if not rows:
                continue
            r = rows[0]
            meta = exp_meta[exp_key]
            m_str = meta["modules"] or "—"
            display_name = f"{meta['name']}[{meta['target']}]"
            print(f"{display_name:<24} {meta['backbone']:<14} {m_str:<10} {r.get('csi', 0):<10.4f} "
                  f"{r.get('rmse', 0):<10.4f} {r.get('tail_rmse', 0):<12.4f} {r.get('acc', 0):<10.4f}")
    else:
        print(f"{'Name':<24} {'Backbone':<14} {'Modules':<10} {'CSI mean±std':<18} {'RMSE mean±std':<18} {'ACC mean±std':<18}")
        print(f"{'─'*110}")
        for exp_key in sorted(by_exp):
            rows = by_exp.get(exp_key, [])
            if not rows:
                continue
            meta = exp_meta[exp_key]
            m_str = meta["modules"] or "—"
            csi_mu, csi_sd = mean_std([r.get("csi", 0.0) for r in rows])
            rmse_mu, rmse_sd = mean_std([r.get("rmse", 0.0) for r in rows])
            acc_mu, acc_sd = mean_std([r.get("acc", 0.0) for r in rows])
            display_name = f"{meta['name']}[{meta['target']}]"
            print(f"{display_name:<24} {meta['backbone']:<14} {m_str:<10} "
                  f"{csi_mu:.4f}±{csi_sd:.4f}     {rmse_mu:.4f}±{rmse_sd:.4f}     {acc_mu:.4f}±{acc_sd:.4f}")

    summary = {
        "profile": args.profile,
        "matrix": args.matrix,
        "source_region": args.source_region,
        "target_regions": target_regions,
        "per_target": args.per_target,
        "backbones": backbones,
        "seeds": seeds,
        "runs": runs,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    aggregate = {}
    for exp_key, rows in by_exp.items():
        if not rows:
            continue
        aggregate[exp_key] = {
            "name": exp_meta[exp_key]["name"],
            "target": exp_meta[exp_key]["target"],
            "backbone": exp_meta[exp_key]["backbone"],
            "modules": exp_meta[exp_key]["modules"],
            "n_runs": len(rows),
            "csi_mean": mean_std([r.get("csi", 0.0) for r in rows])[0],
            "csi_std": mean_std([r.get("csi", 0.0) for r in rows])[1],
            "rmse_mean": mean_std([r.get("rmse", 0.0) for r in rows])[0],
            "rmse_std": mean_std([r.get("rmse", 0.0) for r in rows])[1],
            "acc_mean": mean_std([r.get("acc", 0.0) for r in rows])[0],
            "acc_std": mean_std([r.get("acc", 0.0) for r in rows])[1],
        }
    aggregate_path = out_dir / "aggregate.json"
    with open(aggregate_path, "w") as f:
        json.dump(aggregate, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] Summary → {summary_path}")
    print(f"[Done] Aggregate → {aggregate_path}")


if __name__ == "__main__":
    main()
