运行
```python
nohup python run_esdp_paper_suite.py \
  --profile server_full \
  --data-dir processed_data \
  --out-dir res/esdp_paper_suite_full \
  --target-regions East_China,North_China,Southwest_China,Northwest_China \
  --seeds 43 \
  --num-workers 8 \
  --suites ablation,m2_chain,m3_compare \
  > paper_suite.log 2>&1 &
```

相关诊断
```python
conda run -n weather python /Users/wangzhuoyang/ExWeather-DP/analyze_esdp_diagnostics.py \
  --ablation-dir /path/to/res/esdp_paper_suite_full/ablation \
  --epochs 1,3,5,10,20
```