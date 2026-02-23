# ESDA-ML Experiment Spec (V3.1, Code-Aligned)

## 1. 目标
在跨区域气象站点数据上验证以下问题：

1. 经典确定性回归在极端降水上是否存在明显漏报。
2. 上下文检索（in-context）是否能提升跨区域泛化。
3. 零膨胀两阶段概率建模（EVT范式）是否能更好处理降水长尾与稀疏性。
4. 组合方法（EVT + in-context）是否优于单一机制。

本规范仅描述当前代码已实现且可复现实验设置，不包含未落地模块。

## 2. 数据与切分

### 2.1 区域
- 源域：`South_China`
- 目标域：`East_China`、`North_China`

### 2.2 文件格式
每个区域一个矩阵文件：`<Region>_2021_matrix.npy`，形状为：
- `[N_station, T_hour, F]`
- `F=8`，特征顺序：`t2m,d2m,tcwv,msl,u10,v10,tp,ssrd`

### 2.3 时间切分（2021）
- Train：1-8月
- Meta：9-10月（仅 legacy `meta/esda` 使用）
- Test：11-12月

### 2.4 样本构造
以“台站-时刻”作为样本索引，滑窗生成：
- 输入：`x ∈ R[input_len, 8]`
- 标签：`y ∈ R[horizon]`（仅预测 `tp`）

批量输入形状：
- 常规：`[B, input_len, 8]`
- in-context：`[B, k*(input_len+horizon)+input_len, 8]`

说明：当前框架已覆盖“每个区域的多台站”，但不显式建模站间图结构。

## 3. 预处理

1. 对 `tp`、`ssrd` 做 `log1p`。
2. 用源域训练段统计量做标准化（mean/std）。
3. 自动检测 `tp` 单位是否为米，统一换算到毫米用于阈值与 CSI 评估。

## 4. 训练范式

## 4.1 Baseline (`variant=baseline`)
- 输出：确定性降水序列 `ŷ ∈ R[horizon]`
- 损失：`MSE(ŷ, y)`

## 4.2 In-Context (`variant=incontext`)
- 机制：从源域样本库检索 top-k 相似上下文，拼接 `Context_X/Context_Y` 与当前目标输入。
- 输出：确定性降水序列
- 损失：`MSE`

## 4.3 EVT (Zero-Inflated Two-Stage, `variant=evt`)
- 输出头（每个预测步）：
  - `rain_logit`：是否降水事件概率的 logit
  - `pos_mu, pos_sigma`：在“已降水”条件下的强度分布参数
- 两阶段损失：
  1. 事件阶段：`BCEWithLogits(rain_logit, I[y>rain_threshold])`
  2. 强度阶段：仅在 rainy mask 上计算 Gaussian NLL
- 总损失：`L = w1 * BCE + w2 * NLL_pos`

## 4.4 EVT + In-Context (`variant=evt_incontext`)
- 输入机制同 in-context
- 输出与损失同 EVT 两阶段

## 5. 推理与评估

### 5.1 EVT推理
对每个时间步：
- `p_rain = sigmoid(rain_logit)`
- `amount_pos = inverse_norm(pos_mu)`（转回物理量）
- 最终预测：`pred = p_rain * amount_pos`

### 5.2 指标
- 全局：`RMSE`、`MAE`、`ACC`
- 极端：`Tail-RMSE`（基于主阈值）
- 事件：`CSI`（主键通常为 `p95_train`）
- 降雨阈值 CSI：`0.1, 1, 5, 10, 20 mm`（可配置）
- 分区域评估：分别报告 `East_China`、`North_China`

## 6. 模型选择规则
- 每个模型保存逐 epoch 指标。
- 使用 `best_by` 指标选最优 epoch（推荐 `csi_p95_train`）。
- 汇总表同时展示整体与分区域指标，避免只看单一 RMSE。

## 7. 已知限制（当前版本）
- 未引入显式物理约束项（PGDL/PINN loss）。
- 未引入站点空间关系建模（如 GNN/邻接图）。
- EVT 当前用的是零膨胀两阶段高斯条件强度，不是完整 GEV 参数化尾部分布。

## 8. 复现实验最小命令（示例）
```bash
python train_esda.py \
  --data-dir processed_data \
  --variant evt_incontext \
  --backbone gru \
  --epochs 20 \
  --batch-size 256 \
  --input-len 168 \
  --horizon 24 \
  --few-shot-samples 50000 \
  --context-bank-size 4096 \
  --context-k 4 \
  --csi-main-key p95_train \
  --csi-rain-thresholds 0.1,1,5,10,20 \
  --rain-event-mm 0.1 \
  --zi-bce-weight 1.0 \
  --zi-pos-weight 1.0 \
  --save-json res/v3_zi_server/evt_incontext.json
```
