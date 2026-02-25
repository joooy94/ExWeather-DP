"""
ESDP paper-oriented experiment suite runner.

Runs three suites under a unified protocol:
  1) ablation   : paper8 module matrix per backbone/target/seed
  2) m2_chain   : target-only vs transfer vs source-only-zero-shot
  3) m3_compare : source/target bank × plain/gated M3

Example:
  conda run -n weather python run_esdp_paper_suite.py \
    --profile local_smoke --suites ablation,m2_chain,m3_compare
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

BACKBONES = ["gru", "lstm", "transformer", "informer"]
PAPER8 = ["", "m1", "m2", "m3", "m1,m2", "m1,m3", "m2,m3", "m1,m2,m3"]


def parse_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def dedup_keep_order(values):
    out, seen = [], set()
    for v in values:
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out


def parse_modules(s: str) -> str:
    vals = dedup_keep_order([x.strip().lower() for x in s.split(",") if x.strip()])
    return ",".join(vals)


def remove_module(modules: str, remove: str) -> str:
    vals = [x for x in parse_csv(modules) if x != remove]
    return ",".join(vals)


def ensure_module(modules: str, add: str) -> str:
    vals = dedup_keep_order(parse_csv(modules) + [add])
    return ",".join(vals)


def slug(s: str) -> str:
    return (s.lower()
            .replace("_china", "")
            .replace("_", "-")
            .replace(",", "+")
            .replace(" ", ""))


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["custom", "local_smoke", "server_full"],
                   default="custom")
    p.add_argument("--suites", default="ablation,m2_chain,m3_compare",
                   help="Comma-separated suites from: ablation,m2_chain,m3_compare")

    p.add_argument("--data-dir", default="./data/processed_data")
    p.add_argument("--out-dir", default="./res/esdp_paper_suite")
    p.add_argument("--source-region", default="South_China")
    p.add_argument("--target-regions",
                   default="East_China,North_China,Southwest_China,Northwest_China")
    p.add_argument("--backbones", default=",".join(BACKBONES))
    p.add_argument("--seeds", default="42")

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

    p.add_argument("--m2-chain-modules", default="m1,m2",
                   help="Base module set for m2_chain transfer/zero-shot")
    p.add_argument("--m3-compare-modules", default="m1,m2,m3",
                   help="Module set for m3_compare")
    p.add_argument("--diagnostics-epochs", default="1,3,5,10,20")
    p.add_argument("--diagnostics-max-batches", type=int, default=20)
    p.add_argument("--baseline-diagnostics", action="store_true",
                   help="Enable diagnostics logging for baseline runs in ablation suite")

    p.add_argument("--quick", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def apply_profile(args):
    if args.profile == "local_smoke":
        args.quick = True
        args.backbones = "gru"
        args.seeds = "42"
        args.pretrain_epochs = min(args.pretrain_epochs, 2)
        args.finetune_epochs = min(args.finetune_epochs, 3)
        args.freeze_epochs = min(args.freeze_epochs, 1)
        args.partial_epochs = min(args.partial_epochs, 1)
        args.few_shot_samples = min(args.few_shot_samples, 1024)
        args.num_workers = 0
        if args.out_dir == "./res/esdp_paper_suite":
            args.out_dir = "./res/esdp_paper_suite_smoke"
        args.baseline_diagnostics = True

    if args.profile == "server_full":
        if args.out_dir == "./res/esdp_paper_suite":
            args.out_dir = "./res/esdp_paper_suite_full"
        args.baseline_diagnostics = True


def build_base_cmd(args, backbone: str, modules: str, seed: int,
                   target_region: str, save_json: Path):
    cmd = [
        sys.executable, "train_esdp.py",
        "--data-dir", args.data_dir,
        "--source-region", args.source_region,
        "--target-regions", target_region,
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
        "--save-json", str(save_json),
    ]
    if args.quick:
        cmd.append("--quick")
    return cmd


def append_overrides(cmd: list[str], overrides: dict):
    out = list(cmd)
    for k, v in overrides.items():
        if isinstance(v, bool):
            if v:
                out.append(k)
        elif v is not None:
            out.extend([k, str(v)])
    return out


def load_final(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    final_test = data.get("final_test")
    if isinstance(final_test, dict):
        return {"stage": "final_test", "epoch": "-", **final_test}
    best = data.get("best")
    if isinstance(best, dict):
        return best
    stages = data.get("stages", [])
    if not stages:
        return None
    return max(stages, key=lambda s: s.get("csi", -1) or -1)


def run_and_collect(args, suite_name: str, run_specs: list[dict], out_dir: Path):
    suite_dir = out_dir / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    runs = {}
    grouped = {}

    for spec in run_specs:
        run_name = spec["run_name"]
        json_path = suite_dir / f"{run_name}.json"
        base_cmd = build_base_cmd(
            args,
            backbone=spec["backbone"],
            modules=spec["modules"],
            seed=spec["seed"],
            target_region=spec["target"],
            save_json=json_path,
        )
        cmd = append_overrides(base_cmd, spec.get("overrides", {}))

        print(f"\n{'─'*90}")
        print(f"[{suite_name}] {run_name}")
        print(f"  backbone={spec['backbone']} target={spec['target']} modules={spec['modules'] or 'none'}")
        if spec.get("overrides"):
            print(f"  overrides={spec['overrides']}")
        print(f"{'─'*90}")

        if args.dry_run:
            print("  [dry-run]", " ".join(cmd))
            continue

        r = subprocess.run(cmd, cwd=str(Path(__file__).parent))
        if r.returncode != 0:
            print(f"  ✗ FAILED (exit {r.returncode})")
            continue

        res = load_final(json_path)
        if res is None:
            continue

        runs[run_name] = {"seed": spec["seed"], **res}
        gkey = spec["group_key"]
        grouped.setdefault(gkey, []).append(res)

    summary = {
        "suite": suite_name,
        "source_region": args.source_region,
        "target_regions": parse_csv(args.target_regions),
        "backbones": parse_csv(args.backbones),
        "seeds": [int(x) for x in parse_csv(args.seeds)],
        "runs": runs,
    }
    summary_path = suite_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    aggregate = {}
    for gkey, rows in grouped.items():
        csi_mu, csi_sd = mean_std([r.get("csi", 0.0) for r in rows])
        rmse_mu, rmse_sd = mean_std([r.get("rmse", 0.0) for r in rows])
        acc_mu, acc_sd = mean_std([r.get("acc", 0.0) for r in rows])
        aggregate[gkey] = {
            "n_runs": len(rows),
            "csi_mean": csi_mu,
            "csi_std": csi_sd,
            "rmse_mean": rmse_mu,
            "rmse_std": rmse_sd,
            "acc_mean": acc_mu,
            "acc_std": acc_sd,
        }
    aggregate_path = suite_dir / "aggregate.json"
    with open(aggregate_path, "w") as f:
        json.dump(aggregate, f, indent=2, ensure_ascii=False)

    print(f"\n[Done:{suite_name}] {summary_path}")
    print(f"[Done:{suite_name}] {aggregate_path}")


def build_ablation_specs(args, targets, backbones, seeds):
    specs = []
    for seed in seeds:
        for target in targets:
            for backbone in backbones:
                for modules in PAPER8:
                    tag = modules.replace(",", "") if modules else "base"
                    if tag == "m1m2m3":
                        tag = "esdp"
                    run_name = f"abl_{backbone}_{slug(target)}_{tag}_s{seed}"
                    group_key = f"{backbone}@{target}@{modules or 'base'}"
                    overrides = {}
                    if args.baseline_diagnostics and modules == "":
                        overrides = {
                            "--diagnostics-enable": True,
                            "--diagnostics-epochs": args.diagnostics_epochs,
                            "--diagnostics-max-batches": args.diagnostics_max_batches,
                        }
                    specs.append({
                        "run_name": run_name,
                        "group_key": group_key,
                        "backbone": backbone,
                        "target": target,
                        "modules": modules,
                        "seed": seed,
                        "overrides": overrides,
                    })
    return specs


def build_m2_chain_specs(args, targets, backbones, seeds):
    transfer_modules = ensure_module(parse_modules(args.m2_chain_modules), "m2")
    target_only_modules = remove_module(transfer_modules, "m2")

    specs = []
    for seed in seeds:
        for target in targets:
            for backbone in backbones:
                cfgs = [
                    ("target_only", target_only_modules,
                     {"--pretrain-epochs": 0, "--finetune-epochs": args.finetune_epochs}),
                    ("transfer", transfer_modules,
                     {"--pretrain-epochs": args.pretrain_epochs, "--finetune-epochs": args.finetune_epochs}),
                    ("source_only", transfer_modules,
                     {"--pretrain-epochs": args.pretrain_epochs, "--finetune-epochs": 0}),
                ]
                for tag, modules, overrides in cfgs:
                    run_name = f"m2_{backbone}_{slug(target)}_{tag}_s{seed}"
                    group_key = f"{backbone}@{target}@{tag}"
                    specs.append({
                        "run_name": run_name,
                        "group_key": group_key,
                        "backbone": backbone,
                        "target": target,
                        "modules": modules,
                        "seed": seed,
                        "overrides": overrides,
                    })
    return specs


def build_m3_compare_specs(args, targets, backbones, seeds):
    modules = ensure_module(parse_modules(args.m3_compare_modules), "m3")
    cfgs = [
        ("src_plain", "source", False),
        ("tgt_plain", "target", False),
        ("src_gated", "source", True),
        ("tgt_gated", "target", True),
    ]

    specs = []
    for seed in seeds:
        for target in targets:
            for backbone in backbones:
                for tag, bank, gated in cfgs:
                    run_name = f"m3_{backbone}_{slug(target)}_{tag}_s{seed}"
                    group_key = f"{backbone}@{target}@{tag}"
                    specs.append({
                        "run_name": run_name,
                        "group_key": group_key,
                        "backbone": backbone,
                        "target": target,
                        "modules": modules,
                        "seed": seed,
                        "overrides": {
                            "--m3-bank-region": bank,
                            "--m3-gated-residual": gated,
                        },
                    })
    return specs


def main():
    args = parse_args()
    apply_profile(args)

    suites = dedup_keep_order(parse_csv(args.suites))
    allowed = {"ablation", "m2_chain", "m3_compare"}
    unknown = [s for s in suites if s not in allowed]
    if unknown:
        raise ValueError(f"Unknown suites: {unknown}; allowed={sorted(allowed)}")

    targets = dedup_keep_order(parse_csv(args.target_regions))
    backbones = dedup_keep_order(parse_csv(args.backbones))
    bad_backbones = [b for b in backbones if b not in BACKBONES]
    if bad_backbones:
        raise ValueError(f"Unknown backbones: {bad_backbones}; allowed={BACKBONES}")
    seeds = [int(x) for x in dedup_keep_order(parse_csv(args.seeds))]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Suite Config]")
    print(f"  profile={args.profile} suites={suites}")
    print(f"  source={args.source_region} targets={targets}")
    print(f"  backbones={backbones} seeds={seeds}")
    print(f"  quick={args.quick} out_dir={out_dir}")

    if "ablation" in suites:
        run_and_collect(args, "ablation",
                        build_ablation_specs(args, targets, backbones, seeds), out_dir)
    if "m2_chain" in suites:
        run_and_collect(args, "m2_chain",
                        build_m2_chain_specs(args, targets, backbones, seeds), out_dir)
    if "m3_compare" in suites:
        run_and_collect(args, "m3_compare",
                        build_m3_compare_specs(args, targets, backbones, seeds), out_dir)


if __name__ == "__main__":
    main()
