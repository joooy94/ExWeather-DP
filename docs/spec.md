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
