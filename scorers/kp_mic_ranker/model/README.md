# 交付评分接口

`model.py::score_many(pooled_blocks, residues, phys)` 返回三个等长浮点数组（`rank_score`、`threshold_score`、`p16`），另附未封顶的 `raw_rank_score`、`raw_threshold_score` 和标记超出训练参照范围的 `beyond_reference`（输入含 NaN 或无穷值时抛 ValueError）。输入每行代表一个 10–20 aa 的实体，C 端取 free 或 AMD。调用使用包内冻结权重，不常驻或下载语言模型。独立的新肽 CLI 是 `../code/predict_new_peptides.py`。

| 字段 | 方向与含义 | 严格原五折 |
|---|---|---|
| rank_score | 越高表示预期活性越强。残基头基础分先转换至其训练分布，再加入八个训练家族的收缩残差。该分数可略超出 [0,1]。 | Spearman 0.4896，AUROC 0.6937，28 / 44 命中 |
| threshold_score | 残基头原分相对原基础教师训练参照的百分位，与二元岭回归阈值头的训练参照百分位等权。 | AUROC 0.7190，33 / 47 命中 |
| p16 | 将上一列经固定单调校准转换成开发域 MIC ≤16 µM 的估计概率。 | 独立外折各自拟合校准时，原五折合并 AUROC 0.6758；四套平均 Brier 0.21136 |

## 输入约定

- pooled_blocks 按 ESM-C 600M、PepBERT、ProtT5-XL 顺序提供 [N,1152]、[N,320]、[N,1024] 数组。
- residues 是长度 N 的逐实体列表。每个矩阵形状为 [肽长,1152]，逐残基顺序与整肽一致，使用 ESM-C 末层的真实状态，去掉起止标记与 padding。接口检查残基均值与对应 ESM-C 池化向量的一致性。
- 各块按行位置配对，接口只把 ESM-C 池化向量与残基均值做一致性对照；其余块的行错位无法由数值发现。可选参数 `row_keys`（字典，键为 esmc、pepbert、prott5、phys、residues，每个值是 N 个行标识，如各块所用的序列）用于让这种配对可核对：五组标识必须逐行相同，否则抛 ValueError。不传时行为与旧版相同。
- phys 为 [N,28]。顺序为长度、ln 长度、ACDEFGHIKLMNPQRSTVWY 各自占比、pH7 净电荷、电荷/长度、平均亲水性、100° 疏水矩、疏水残基比例、酰胺化标记（free=0，AMD=1）。端基也参与电荷计算，具体使用随包的 synth_qc.py。
- `cache/residues.npz` 以序列作为主键，只含原已缓存的 482 条 A 组不同序列。用第 i 与 i+1 个 offsets 索引切片 states 可取出该序列真实 [L,1152] 的矩阵。删除零填充前后 490 行序列及不同端基实体的逐残基含义一致。整肽缓存按全部 1,633 行开发实体顺序组织。
- 获得固定的完整 A 组头之后，给历史开发实体重算也会得到全 A 拟合分。另见 `replay/` 及指标复算入口，那里存放的是对应划分中家族隔离得到的折外预测。

## 复核

在解压根目录下执行以下只读命令，会从包内 TSV、三模型缓存和真实残基重新计算 314 个窗内 A 实体的三列部署分数，与原接口导出的完整 A 模型参考逐行对照。原始验收时三列最大误差均为 0。此命令与全 A 训练后的接口一致性有关；科研性能证据来自折外预测。

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -I -B model/verify_deployment.py
```

## 资产对应关系

`mean_scorer.npz` 保留连续基础教师、PCA 与两次初始化的残基头权重；`family_correction.npz` 保留家族修正所需的 89 个训练家族原型、残差及训练参照；`threshold_addon.npz` 保留阈值权重及两项融合参照。三个 NPZ 均为原始导出字节副本，无 pickle。模型读取时核验三个权重、校准参数以及 `mean_ranker.py`、`family_corrector.py`、`calibration.py` 三个模块的哈希。

`equal_logistic.json` 为原已核验的历史开发域校准。系数由原严格家族五折的 305 个阈值可判折外实体拟合，其中 110 个命中。令 s 为 threshold_score，p16 = sigmoid(−0.5135573738742825 + 2.758322400859492 × (s − 0.5))。同一校准映射单调递增。实际新菌株、实验室、培养基上的命中率需要前瞻验证。

`legacy/scoring.py::MICScorer` 保留此前单独验收的整肽缓存评分接口及三组原权重。历史接口提供自己的连续分、化学探索分、阈值百分位和浓度估计等，可供追溯。它的分支名称与所验收的严五折版本不同，面向本次选择的两个最终模型应调用 `model.py`。历史接口评分运算沿用原代码，依赖已裁剪到推理所需函数，默认路径已改成随包相对位置。490 个 A 实体的全部返回值已与旧实现逐项核对。原始来源哈希保存在 `legacy/original_manifest.json`，移植后哈希另存于 `legacy/bundle_manifest.json`。
