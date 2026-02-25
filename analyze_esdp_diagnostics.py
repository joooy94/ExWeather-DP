"""
Analyze baseline diagnostic signals vs module gains from ablation runs.

Expected input: ablation run json files produced by run_esdp_paper_suite.py,
with baseline runs using --diagnostics-enable.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

RUN_RE = re.compile(
    r"^abl_(?P<backbone>gru|lstm|transformer|informer)_(?P<target>.+)_(?P<tag>base|m1|m2|m3|m12|m13|m23|esdp)_s(?P<seed>\d+)\.json$"
)

METRIC_TO_GAIN = {
    "m1_loss_ratio": "gain_m1",
    "m1_grad_gap": "gain_m1",
    "m2_domain_gap_csi": "gain_m2",
    "m2_mmd": "gain_m2",
    "m3_attn_entropy": "gain_m3",
    "m3_hidden_autocorr": "gain_m3",
}


def parse_csv(s: str):
    return [x.strip() for x in s.split(",") if x.strip()]


def rankdata_avg_ties(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        vi = values[order[i]]
        while j + 1 < len(order) and values[order[j + 1]] == vi:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def pearson(x, y):
    if len(x) < 2:
        return math.nan
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xm = xa - xa.mean()
    ym = ya - ya.mean()
    den = np.sqrt((xm * xm).sum() * (ym * ym).sum())
    if den <= 0:
        return math.nan
    return float((xm * ym).sum() / den)


def spearman_fallback(x, y):
    rx = rankdata_avg_ties(x)
    ry = rankdata_avg_ties(y)
    return pearson(rx, ry), math.nan


def kendall_fallback(x, y):
    n = len(x)
    if n < 2:
        return math.nan, math.nan
    con = dis = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                con += 1
            else:
                dis += 1
    den = con + dis
    if den == 0:
        return math.nan, math.nan
    return float((con - dis) / den), math.nan


def compute_corr(x, y):
    try:
        from scipy.stats import kendalltau, spearmanr

        sp = spearmanr(x, y)
        kd = kendalltau(x, y)
        return {
            "spearman": float(sp.statistic) if sp.statistic is not None else math.nan,
            "spearman_p": float(sp.pvalue) if sp.pvalue is not None else math.nan,
            "kendall": float(kd.statistic) if kd.statistic is not None else math.nan,
            "kendall_p": float(kd.pvalue) if kd.pvalue is not None else math.nan,
        }
    except Exception:
        sp, sp_p = spearman_fallback(x, y)
        kd, kd_p = kendall_fallback(x, y)
        return {
            "spearman": sp,
            "spearman_p": sp_p,
            "kendall": kd,
            "kendall_p": kd_p,
        }


def extract_csi(data):
    if isinstance(data.get("final_test"), dict):
        return data["final_test"].get("csi", math.nan)
    if isinstance(data.get("best"), dict):
        return data["best"].get("csi", math.nan)
    stages = data.get("stages", [])
    if not stages:
        return math.nan
    return max((s.get("csi", math.nan) for s in stages), default=math.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ablation-dir", default="./res/esdp_paper_suite_full/ablation")
    p.add_argument("--epochs", default="1,3,5,10,20")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    ablation_dir = Path(args.ablation_dir)
    epochs = [int(x) for x in parse_csv(args.epochs)]
    out_json = Path(args.out_json) if args.out_json else (ablation_dir / "diagnostics_correlation.json")

    units = {}
    files = sorted(ablation_dir.glob("abl_*.json"))
    for fp in files:
        m = RUN_RE.match(fp.name)
        if not m:
            continue
        backbone = m.group("backbone")
        target = m.group("target")
        tag = m.group("tag")
        seed = int(m.group("seed"))
        key = (backbone, target, seed)
        if key not in units:
            units[key] = {"csi": {}, "diag": {}}

        with open(fp) as f:
            data = json.load(f)
        units[key]["csi"][tag] = extract_csi(data)

        if tag == "base":
            diag_rows = data.get("diagnostics", [])
            for row in diag_rows:
                ep = int(row.get("epoch", -1))
                if ep > 0:
                    units[key]["diag"][ep] = row

    samples = []
    for (backbone, target, seed), u in units.items():
        csi = u["csi"]
        if not all(k in csi for k in ["base", "m1", "m2", "m3"]):
            continue
        gains = {
            "gain_m1": float(csi["m1"] - csi["base"]),
            "gain_m2": float(csi["m2"] - csi["base"]),
            "gain_m3": float(csi["m3"] - csi["base"]),
        }
        samples.append({
            "id": f"{backbone}@{target}@s{seed}",
            "backbone": backbone,
            "target": target,
            "seed": seed,
            "gains": gains,
            "diag": u["diag"],
        })

    out = {
        "meta": {
            "ablation_dir": str(ablation_dir),
            "n_files": len(files),
            "n_units": len(units),
            "n_samples": len(samples),
            "epochs": epochs,
        },
        "by_epoch": {},
    }

    for ep in epochs:
        out["by_epoch"][str(ep)] = {}
        for metric, gain_key in METRIC_TO_GAIN.items():
            xs, ys = [], []
            for s in samples:
                row = s["diag"].get(ep)
                if not row:
                    continue
                xv = row.get(metric, math.nan)
                yv = s["gains"].get(gain_key, math.nan)
                if xv is None or yv is None:
                    continue
                if math.isnan(float(xv)) or math.isnan(float(yv)):
                    continue
                xs.append(float(xv))
                ys.append(float(yv))

            rec = {"n": len(xs)}
            if len(xs) >= 4:
                rec.update(compute_corr(xs, ys))
            else:
                rec.update({
                    "spearman": math.nan,
                    "spearman_p": math.nan,
                    "kendall": math.nan,
                    "kendall_p": math.nan,
                })
            rec["gain"] = gain_key
            out["by_epoch"][str(ep)][metric] = rec

    # Best epoch per metric by |spearman|.
    best = {}
    for metric in METRIC_TO_GAIN:
        best_ep = None
        best_abs = -1.0
        best_rec = None
        for ep in epochs:
            rec = out["by_epoch"][str(ep)][metric]
            rho = rec.get("spearman", math.nan)
            if math.isnan(rho):
                continue
            if abs(rho) > best_abs:
                best_abs = abs(rho)
                best_ep = ep
                best_rec = rec
        best[metric] = {
            "best_epoch": best_ep,
            "record": best_rec,
        }
    out["best_epoch_by_metric"] = best

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"[Done] {out_json}")
    print(f"[Samples] n={len(samples)}")
    for metric, b in best.items():
        ep = b["best_epoch"]
        if ep is None:
            print(f"  {metric:<22} no-valid-correlation")
            continue
        r = b["record"]
        print(f"  {metric:<22} ep={ep:<2d} spearman={r['spearman']:.4f} kendall={r['kendall']:.4f} n={r['n']}")


if __name__ == "__main__":
    main()
