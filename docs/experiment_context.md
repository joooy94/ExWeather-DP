# ESDP Experiment Context (Compressed)

## 1) Paper Narrative (Confirmed)
- Contribution A: Systematically reveal backbone-module mismatch via complete ablation + mechanism analysis.
- Contribution B: Build and validate a diagnostic framework that predicts module gains early and reduces trial-and-error.
- Contribution C: Improve adaptability and cross-domain generalization via M3 gated residual + target-domain retrieval bank, validated on Southwest/Northwest.

## 2) Unified Protocol
- Fixed `train/val/test` split.
- `val` is used for early stopping and model selection.
- `test` is only for final report (`final_test` in JSON).

## 3) Main Experiment Suites
- `ablation`: paper8 matrix
  - `base, m1, m2, m3, m1+m2, m1+m3, m2+m3, m1+m2+m3`
- `m2_chain`:
  - `source-only zero-shot`
  - `target-only`
  - `source->target finetune`
- `m3_compare`:
  - `source bank` vs `target bank`
  - `plain` vs `gated` M3

## 4) Key Scripts
- Training core: `train_esdp.py`
- Legacy runner: `run_esdp_experiments.py`
- Paper suite runner: `run_esdp_paper_suite.py`
- Diagnostics correlation analysis: `analyze_esdp_diagnostics.py`

## 5) Implemented Methods
- M3 gated residual: `--m3-gated-residual`
- M3 bank region switch: `--m3-bank-region source|target`
- Diagnostics logging:
  - `--diagnostics-enable`
  - `--diagnostics-epochs 1,3,5,10,20`
  - `--diagnostics-max-batches`

## 6) Diagnostics Metrics (Current)
- M1 diagnostics:
  - `m1_loss_ratio`
  - `m1_grad_gap`
- M2 diagnostics:
  - `m2_domain_gap_csi`
  - `m2_mmd`
- M3 diagnostics:
  - `m3_attn_entropy` (Transformer/Informer proxy)
  - `m3_hidden_autocorr` (GRU/LSTM)

## 7) Run Count Formula
For each `(backbone, target, seed)`:
- `8 (ablation) + 3 (m2_chain) + 4 (m3_compare) = 15` runs

Totals:
- per seed: `4 backbones * 4 targets * 15 = 240`
- two seeds (42,43): `480`

## 8) Clarifications
- `240` is for all three suites combined (not only `ablation`).
- Current suite runner does not skip existing outputs; reruns can overwrite same-named JSON files.
- Execution order is suite-based; within each suite, seeds iterate in order.

## 9) If only seed 42 is needed
- Use `--seeds 42` only.

## 10) Progress Check (no ripgrep)
Use `find + wc -l` on `*_s42.json` under:
- `res/esdp_paper_suite_full/ablation`
- `res/esdp_paper_suite_full/m2_chain`
- `res/esdp_paper_suite_full/m3_compare`

## 11) Typical Command (seed 42)
```bash
nohup python run_esdp_paper_suite.py \
  --profile server_full \
  --data-dir processed_data \
  --out-dir res/esdp_paper_suite_full \
  --target-regions East_China,North_China,Southwest_China,Northwest_China \
  --seeds 42 \
  --num-workers 8 \
  --suites ablation,m2_chain,m3_compare \
  > paper_suite.log 2>&1 &
```
