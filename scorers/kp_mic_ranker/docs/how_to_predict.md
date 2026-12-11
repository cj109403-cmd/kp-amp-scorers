# 新肽预测入口

2026-12-04。输入为 10–20 aa 的标准大写氨基酸序列与明确的 C 端形式 `free` 或 `AMD`。端基参与电荷、残基头和家族校准。合成标记使用随包原版 synth_qc.py，对线性、游离 N 端、还原型 Cys 的 L 肽适用。标记供人工复核，无法代替合成收率、溶血或细胞毒测定。

| 模式 | 输入范围 | 模型与输出 |
|---|---|---|
| cache | 包内有 ESM-C 真实逐残基表示及全部三模型池化表示的序列。A 共 482 条不同序列，其中 307 条在部署窗口内。 | 使用全 A 拟合的三模型排序器、阈值筛选器和既有固定单调概率校准。改变 free / AMD 会重算理化特征。 |
| full | 有本地快照时可计算此前未缓存且满足窗口的新肽。 | 在 CPU 上逐个加载三个冻结模型。去除特殊标记与填充，保留 ESM-C 末层的真实残基矩阵及三个残基均值，调用与 cache 完全相同的评分接口。 |
| light | 任意满足序列、端基与窗口条件的新肽。 | 两个独立的 28 维线性模型给出相对排名和过线概率，无需大模型、开发 TSV 或特征缓存。 |

数据表头为 `seq`、`form`，可加 `id`。表头中的 `id`、`seq`、`form` 列名不得重复（其他无关的列即使重名，如空表头或重复的备注列，不影响解析，照旧接受）；`id` 的取值不得重复，留空的 `id` 会补成 `query_<行号>`，与手写的 `id` 重名同样报错（输出表要按 id 与别的打分器合并，所以必须唯一）。输出保留输入顺序，`relative_rank_score` 越高对应预测活性越强；`threshold_score` 为筛选原分；`prob_mic_le_16uM` 为历史开发域 16 µM 阈值估计概率。完整/缓存模式的排序分可略超出 [0,1]，分数及概率各有独立含义。轻量模式的筛选原分是 logistic logit，两种模型的分数量纲不同。每行均附 `synth_review` 与 JSON 格式的 `synth_flags`。其后追加三列（新版新增，原 11 列不变）：`raw_rank_score`、`raw_threshold_score` 是未封顶的原始分；`beyond_reference` 为 1 表示至少有一个训练参照被超出，对应的百分位在上下界处被封顶：完整/缓存模式下它是三个参照的并集（排名参照对应 `relative_rank_score`，另两个对应 `threshold_score`，所以其中一列可能仍未封顶）；轻量模式下只涉及 `relative_rank_score`，`threshold_score` 是未封顶的 logit。被封顶的候选，其基础百分位相同（超出上界为 1，低于下界为 0）：轻量模式下 `relative_rank_score` 就是这个封顶值，超出排名参照的候选在该列上严格并列；完整/缓存模式下 `relative_rank_score` 是封顶后的基础百分位再加上逐行的家族校正项，所以超出排名参照的候选在该列上并不严格并列，彼此的差别只来自家族校正，并不反映各自原始分的强弱。要比较这些候选之间的强弱，请改用 `raw_rank_score`（以及 `raw_threshold_score`）。轻量模式运行时会在标准错误输出提示：不同模式的分数量纲不同，不要混排。要还原严格五折指标应使用折外回放入口；预测 CLI 使用全 A 上训练的部署权重，即使输入来自开发副本也是如此。

## 命令

在解压目录运行，下列命令默认向终端输出。需要持久文件时可加 `--output /path/to/new.tsv`，入口只创建新文件。

```bash
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -I -B code/predict_new_peptides.py --mode cache --input checks/example_peptides.tsv
python -I -B code/predict_new_peptides.py --mode light --sequence AVTNSQEYRL --form free
python -I -B code/predict_new_peptides.py --mode full --input checks/example_peptides.tsv --batch-size 2
python -I -B checks/verify_predictor.py
python -I -B code/fit_light_model.py
```

每次运行前，入口先按 `SHA256SUMS.txt` 核对本次要用到的代码文件（light 模式还有 `light_model.npz`，cache 模式还有 `cache/residues.npz`），评分模型的 Python 模块和权重由 `model/model.py` 按内置哈希核对；任一不符就在输出前报错并提示运行 `code/verify_package.py`。改过包内文件后，需要重新生成清单，或回到未改动的解压副本运行。

若模型另存，可分别传 `--esmc-snapshot`、`--pepbert-snapshot`、`--prott5-snapshot` 及本地目录。默认从 Hugging Face 缓存目录（用户主目录下的 `.cache/huggingface/hub`）读取固定版本的快照，版本哈希见 `model_snapshots.json`。ESM-C 和 ProtT5 构造器固定使用 local_files_only；PepBERT 直接读取本地 tokenizer.json、config.py、model.py 和 tmodel_16.pt，通过 weights_only 加载词表、结构与系数。后两种 Python 源应来自经过审核的指定快照。环境需要原冻结提取器所用的 esm、torch、transformers、tokenizers 和 T5 分词依赖。CPU 以 float32 依次加载各模型，批量大小可调。

开发方实际跑通了 cache 和 light、双端基、合成告警、未缓存输入报错、缓存外输入轻量推理与轻量权重复算。三模型历史提取记录已核对。整理本包时没有加载大型权重。自备三个模型快照后，可执行 `python -I -B checks/verify_predictor.py --with-snapshots` ，对示例在 full 与 cache 间逐行对照排名与概率，也支持上述三个路径参数。

## 轻量模型的开发域表现

本包还提供一个可复算的回退模型。训练限定于 A 组 10–20 aa，各分支在各自训练部分拟合 StandardScaler。排名分支从 186 个精确标签用固定 Ridge α=20 拟合 −log₁₀(MIC/µM)，将预测转为相对于精确训练样本的中秩百分位。分类分支在 305 个 lab16 已知实体上以无类权重的 logistic regression、C=0.1 拟合过线概率，包含阈值可判的删失样本。包内 light_model.npz 使用全 A 窗内标签拟合，用纯 NumPy 推理；固定超参数未经此轮调优。

| 原严格家族五折的折外指标 | 轻量版 |
|---|---:|
| Spearman（186 个精确 MIC） | 0.2710 |
| AUROC（305 个可判实体） | 0.6166 |
| Brier 分数（越低越好） | 0.23750 |
| 同折训练阳性率作为常数预测的 Brier | 0.23494 |

轻量模型的概率误差略高于该简单常数参照。用它做三模型缺失时的预估，应保留 mode 和 model 字段，避免把不同模型的结果混排或引用三模型成绩。代码按原严格五折重算上述数字，并逐项对比随包的已保存权重。完整模型的概率模型及其独立外折校准结果见[评分接口说明](../model/README.md)。
