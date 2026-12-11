# #1（E1）外部考卷 v2：评估脚本、分数表与复核

*English in three lines:* evaluation scripts, small result tables and audits for the **E1 general antimicrobial-peptide classifier head ("#1")**, tested on Klebsiella-pneumoniae literature peptides against two kinds of negatives and compared with six public models. `selfcheck/` re-derives the published numbers from the shipped score files in about one minute (no GPU, no model run). Model weights, training tables, raw databases and third-party code are **not** included; `docs/HOW_TO_GET_DATA.md` says where to get them.

> 状态：整理稿（2026-12-11）。许可证尚未选定，仓库里暂时没有 LICENSE 文件，即没有授予任何使用许可（见第 9 节）。写、跑、读这批评估的是同一个 Claude，没有第三方独立复核（预登记里也写了）。

## 1. 这是什么

项目里有三个打分器；这个包的评估对象是第一个，三个打分包的代码另放在 `scorers/`（只读参考，见第 3 节）：

- **#1 = E1**：通用抗菌肽分类头，给一条 8–50 aa 的肽打一个"像不像抗菌肽"的相对分（不是概率）。
- #2 = 肺炎克雷伯菌（Kp）MIC 排序器、#3 = 溶血打分器：**没有在这次考卷里评估**；只有它们的代码和说明在 `scorers/`。

这个包回答一个问题：**E1 在"文献里测过 Kp 的肽"上，能不能把"有活性"和"没活性/不是抗菌肽"分开，和现有公开模型比怎么样？** 做法（细节在 `docs/PREREG_indepval_v2.md`，打分前就冻结了）：

| 角色 | 是什么 | 条数 |
|---|---|---|
| 阳性 | 文献提取的 Kp MIC 记录里，至少一条"等于"记录 MIC ≤ 32 µM 的序列，且与 E1 训练表不同源（完全相同 / 编辑距离 ≤ 3 / 一致度 ≥ 0.8 都剔除） | 126 条，38 篇论文 |
| 难阴性 H1 | 同批文献里在 Kp 上测过、MIC > 32 µM 的序列（同样隔离） | 71 条 |
| 难阴性 H2 | 公开 MIC 汇总库 GRAMPA 里 ≥2 条记录且**所有**记录 > 32 µM 的序列（同样隔离） | 217 条 |
| 易阴性 | Swiss-Prot 中无抗菌/毒素/分泌/信号肽注释的蛋白上随机截的 8–25 aa 片段，每个阳性配 10 条同长度 | 1,260 条 |
| 电荷配对片段（只作诊断） | 按净电荷等四个特征最近邻配对的片段 | 1,260 条 |
| 校准窗口（只用来定判定线） | 同易阴性的随机片段，每个阳性 15 条 | 1,890 条 |

对比对象：amPEPpy、Macrel、AMPlify、AMP Scanner v2、ampir，加 APEX（Kp 头；它是 MIC 预测器不是分类器，只作参照）和"净电荷"基线。长度一律 8–25 aa。

## 2. 结果一眼看（完整表在 `out/analysis/REPORT_TABLES_v2.md`；方括号是 95% 区间，按论文整篇重抽样 2,000 次）

AUROC（越高越好，0.5 = 随机）：

| | E1 | ampir | 净电荷 | APEX | Macrel | AMPlify | amPEPpy | AMP Scanner v2 |
|---|---|---|---|---|---|---|---|---|
| 难阴性 H1+H2（126 阳 / 288 阴） | **0.89** [0.83, 0.94] | 0.76 | 0.79 | 0.72 | 0.69 | 0.63 | 0.62 | 0.62 |
| 易阴性（126 / 1,260） | **0.98** [0.96, 1.00] | 0.97 | 0.92 | 0.88 | 0.96 | 0.96 | 0.88 | 0.93 |
| 只用 H1（Kp 上测过的 71 条阴性） | **0.77** [0.66, 0.86] | 0.67 | 0.60 | 0.61 | 0.69 | 0.57 | 0.63 | 0.60 |

- 难阴性上，E1 与 7 个对比对象的 AUROC 差，区间都不含 0。易阴性上只胜 amPEPpy、APEX、净电荷，对 Macrel、AMPlify、AMP Scanner v2、ampir 分不出。
- **只用 H1 时 E1 降到 0.77，只明确好于净电荷，对其余模型分不出**：难阴性上的优势有一部分来自 H2（公开库序列，AUROC 0.93），而公开模型可能见过 H2 的类似序列。这是推断，没单独验证。
- **E1 的默认判定线 t\* = −0.955 太松**：难阴性上召回 97%、假阳性率 56%（`REPORT_TABLES_v2.md` "固定判定线 · main_hard（D）"）。这条线是在训练分折上定的，没在冻结尺子上验证过。
- 同源泄露复查（`leak_audit_20261211/`，用全局比对和 3-mer 两种与冻结隔离不同的方法）：留下的阳性里 54% 仍有一致度 ≥ 0.6 的训练近亲（≥ 0.8 的只有 2%）。把这些近亲剔掉后（剩 58 阳 / 22 篇），难阴性 AUROC 是 0.93 [0.88, 0.97]，没有掉；样本变小，区间变宽。**没有发现近亲解释了优势，但不能说"没有泄露"**：Macrel、ampir、APEX 的训练数据拿不到，没查。
- 多模型投票（`ensemble_vote_20261211/`，预登记了 4 条规则）：在难阴性上没有任何一条规则的 F1（阴:阳 = 10:1）比 E1 单独更高；"E1 且 ampir"在 5% 线下精确率高于 E1（区间不含 0），但 F1 分不出；五模型多数反而更差。

## 3. 包里有什么 / 没有什么

**有**：全部脚本（`scripts/`、`leak_audit_20261211/scripts/`、`ensemble_vote_20261211/scripts/`）、三个打分包的代码和说明（`scorers/`：#1 是 12-11 的 R2 包，#2、#3 是 12-09 的 R1 包；都与项目里的包逐字节相同，权重和数据没放）、我们自己生成的小表（阳性/阴性表、七个模型在 4,967 条序列上的分数、全部统计结果）、预登记和偏离记录、自检脚本、扫描器。

目录结构：

```
.
├─ README.md  PROVENANCE.md  REFACTOR_REPORT.md  SHA256SUMS.txt  requirements*.txt  .gitignore  .gitattributes
├─ docs/                    预登记、偏离记录、环境说明、取数说明；original_hashes/ 原运行的哈希清单；e1_env/ E1 环境版本
├─ scripts/                 考卷主流程（建表 → 隔离 → 阴性窗口 → 组装 → 打分 → 统计 → 出表）和各公开模型的运行包装
├─ out/                     我们生成的小表：pos/ 阳性　iso/ 隔离　neg/ 阴性集　scores/ 七个模型的分数　analysis/ 全部统计结果
├─ leak_audit_20261211/     同源泄露复查：scripts/、out/、说明
├─ ensemble_vote_20261211/  多模型投票：预登记、scripts/、out/
├─ scorers/                 三个打分包（#1 E1、#2 Kp MIC、#3 溶血）的代码、说明、单元测试；没有权重和数据
├─ selfcheck/               一键复核（16 项）
└─ tools/                   个人信息/路径/凭据扫描器
```

**没有**（原因 → 去哪取见 `docs/HOW_TO_GET_DATA.md`）：

- E1 的权重（LoRA 快照、BMF）、E1 训练表（7,508 条）和它的测试序列文件：是否公开由项目负责人定；
- ESM-C 600M 权重（2.3 GB）；
- 原始公共数据库（DBAASP、DRAMP、APD、dbAMP、CAMPR4、GRAMPA、SATPdb、Hemolytik2、HemoPI、StarPepDB、Peptipedia、AMPSphere、UniProt）：太大、许可各异；
- 第三方模型的代码和权重（APEX、amPEPpy、Macrel、AMPlify、AMP Scanner v2、ampir）；
- 项目内部的文献提取表、内部参考序列表 TD_ref；
- 运行日志（里面有本机路径和主机名）；
- 任何封存或留出的测试材料。

两处为避免间接暴露 E1 训练序列而做的处理：`leak_audit_20261211/out/sim_*.tsv` 去掉了"最像的那条参考序列"两列；GRAMPA 候选表（含被 E1 训练表命中而剔除的序列）没放，只放保留下来的 217 条。`LEAK_TABLES.md`、`top20_pairs_E1.tsv`、`substring_relations_E1.tsv` 里仍各有几十条示例序列。

## 4. 怎么复现

### A. 只复核统计（推荐；不要 GPU，不要外部数据；约 1 分钟）

```bash
pip install -r requirements.txt            # numpy + pandas
python3 selfcheck/selfcheck.py             # 完整模式：2,000 次自助法，区间也要逐位对上；加 --quick 只比点估计
```

它在系统临时目录里建一份干净副本，**不碰本文件夹**，然后：重建阳性状态表和总表（`eval_master.tsv`、FASTA）、重算校准线、重算主表（AUROC 点估计和 95% 区间）、重做格式化表、重做投票分析、重做三项泄露复查的 AUROC，与随包的结果逐项比，最后打印 `SUMMARY: 16/16 checks passed`。全部是在**已有分数文件**上算统计，没有重跑任何模型。

我们在 numpy 2.2.6 / pandas 2.3.3 / python 3.10 的 Linux 环境里跑过，结果与原机器（numpy 2.5.5 / pandas 3.1.1）逐位相同。

### B. 从头跑（只在原机器上跑通过；别处需要自己适配）

需要：四个 conda 环境（`docs/ENVIRONMENTS.md`）、一块 12 GiB 以上显存的 NVIDIA 显卡（E1 打分）、`docs/HOW_TO_GET_DATA.md` 里的外部数据。顺序是 `scripts/s1…s4`（建表）→ `scripts/run_stage_v2.sh 0/2/3/4`（预检、生成阴性窗口、组装输入、打分）→ `s5_analysis_v2.py`（统计）→ `s6_tables_v2.py`（表）。环境变量见 `scripts/env.example.sh`。**这一条路径在整理后没有重新跑过**（只改了路径变量，改动逐条在 `PROVENANCE.md`）；预检第 0 步还要求有一份更早一次评估（indep_val_v1）的 runner 副本，包里没有。这条路径用的是 E1 旧版包的目录布局（`code/score_e1.py`），不是 `scorers/amp_classifier/` 的 R2 布局；R2 对 R1 在有效输入下输出逐字节一致。

## 5. 每个脚本干什么

每个脚本顶部都有用途、输入、输出、能不能只靠本包运行（多数是 `PACK HEADER` 注释块；`s5_analysis_v2.py` 是整理后的文档字符串）。

| 阶段 | 脚本 | 一句话 | 只靠本包能跑？ |
|---|---|---|---|
| 1 | `scripts/s1_build_units.py` | 合并两批文献 Kp MIC 记录，换算 µM，剔审计出错/可疑记录 | 否（内部表）；输出 `out/pos/records_merged.tsv` 已附 |
| 2 | `scripts/s2_classify.py` | 每条序列判阳性 / 已测无活性 / 不确定（T = 32 与 16 µM） | **是** |
| 3 | `scripts/s3_isolation_v2.py` | 对 E1 训练表、公共库、同行训练文件做同源隔离 | 否 |
| 3b | `scripts/s3b_make_pos_table.py` | 把状态表和隔离表合成 `pos_table.tsv`（新补的脚本，见第 7 节） | **是** |
| 4 | `scripts/s4_hard_public.py` | 从 GRAMPA 取公开难阴性 H2 | 否 |
| 4 | `scripts/s2_negatives_v2.py` | 生成易阴性/电荷配对/校准窗口，逐条对所有库查同源 | 否 |
| 4 | `scripts/s3_inputs_v2.py` | 组装总表 `eval_master.tsv` 与打分用 FASTA，做数量核对 | **是** |
| 打分 | `scripts/run_stage_v2.sh`、`s4_score_v2.sh` | 预检、分阶段运行、七个模型逐一打分 | 否 |
| 打分 | `scripts/run_apex.py`、`run_ampeppy.py`、`run_macrel.py`、`onnx_tree_eval.py`、`run_amplify.py`、`run_ampscanner.py`、`run_ampir.R`、`ampir_validate.py` | 各公开模型的运行包装 | 否（要第三方仓库） |
| 5 | `scripts/s5_analysis_v2.py` | 全部统计：校准线、AUROC/AUPRC、固定假阳性率下的召回、精确率/F1、按论文自助法、E1 对各模型的配对差 | **是**（`anchor` 子命令除外） |
| 6 | `scripts/s6_tables_v2.py` | 把统计结果排成 markdown 表 | **是** |
| 复查 | `leak_audit_20261211/scripts/l1…l4` | 同源泄露复查：l1 全局比对 + 3-mer 相似度、l2 汇总、l2b/l3b/l4 剔近亲后重算 AUROC、l3 论文层面 | l2b、l3b、l4 **是**；其余否 |
| 投票 | `ensemble_vote_20261211/scripts/e1_vote.py` | 预登记的 4 条多模型投票规则 | **是** |
| 入口 | `scorers/amp_classifier/`（`python -m amp_classifier`） | E1 命令行打分（R2 包，原样拷贝；需权重和 GPU） | 否 |
| 参考 | `scorers/` | #1/#2/#3 打分包的代码、说明、单元测试；说明见 `scorers/README.md` | 否（权重没放） |
| 工具 | `tools/scan_pack.py`、`selfcheck/selfcheck.py` | 个人信息/路径/凭据扫描器；复现自检 | **是** |

## 6. 依赖

- 复核统计：python ≥ 3.9、numpy、pandas（`requirements.txt`）。
- 建阴性窗口与隔离：另需 edlib、scipy（`requirements-dataprep.txt`）。
- 全流程的四个环境（E1 + amPEPpy + Macrel；APEX；AMPlify + AMP Scanner v2；ampir）：`docs/ENVIRONMENTS.md`，其中 E1 环境的版本在 `docs/e1_env/`，其余三个只有部分版本记录。

## 7. 已知问题和限度（写在前面，不要等别人发现）

1. **不是干净考卷**。阳性里 96 条的分数在更早一次评估里已看过；预登记之后的探索（投票里的 E1 C1 对比）都标了"事后"；同一个 Claude 写、跑、读。
2. **阳性只有 126 条 / 38 篇**，最大一篇占 18 条；文献数值由程序提取，抽查约 5%（第一批）到 13%（第二批）有错，已剔除审计出的 11 条，另有 88 条记录未审计。`out/pos/records_merged.tsv` 里是提取值，**不要当作核对过的真值**。
3. **难阴性只有 288 条**（达不到预登记想要的 5–10 倍）：H1 是"Kp 上测过 > 32 µM"，不等于对所有菌都没活性；H2 是公开库成员，公开模型可能见过；32–100 µM 的弱活性肽也算难阴性。
4. 易阴性是蛋白片段，不是肽；池里可能混有未发现的抗菌片段（会让所有模型的假阳性偏多）。
5. 隔离只对 E1 训练表（主）和公开库并集（敏感性 S8）；Macrel、APEX、ampir 的训练数据拿不到，标"未隔离"。
6. E1 分数是冻结尺子上的相对读数，**不是概率**；判定线 t\* 没在这把尺子上验证；这批序列评估后不能再当干净考卷。
7. 整理时发现的小问题，**没有改代码**，只在这里记录：`s2_negatives_v2.py` 文件头开头写着 "indep_val_v1"（是 v2 拷贝时留下的）；`pos_table.tsv` 原来是一次性命令生成、没存脚本，`s3b_make_pos_table.py` 是事后补的，输出与原表**逐字节相同**；`l2_tables.py` 需要被我们删掉的两列，本包里不能重跑。
8. 整理改了什么：脚本里的本机路径改成变量/相对路径、每个文件顶部加了说明、两份预登记里共 5 处文字被替换（去掉个人姓名、本机路径、封存材料的名称与编号）；逻辑没动。**只有 `s5_analysis_v2.py` 做了可读性整理**（去掉死代码、拆开过密的一行写法、起名、写清为什么）：全部 64 个结果表加校准表、锚点表共 66 个文件与原版逐字节相同；其余考卷脚本没有重写（它们是一次性运行的分析脚本，且大半在这台机器上跑不了，没法证明改后输出不变）。三个打分包的可读性整理是 12-09 做的，见 `scorers/README.md`。原件哈希与新哈希对照见 `PROVENANCE.md`，整理记录见 `REFACTOR_REPORT.md`。

## 8. 数据来源与致谢

序列和记录来自文献和公开数据库；用到 DBAASP 的数据，须在公开材料里署名（其使用条款，2026-12-01 页面："可自由获取、复制、修改、再分发，但须注明来源为 DBAASP"）。UniProt（CC BY 4.0）、AMPSphere（CC BY 4.0）。GRAMPA（zswitten/Antimicrobial-Peptides）我们手里的快照没有许可文本，随包只有其中 217 条序列的一个子集。其余数据库的条款我们**没有核对**。清单与哈希：`out/neg/library_sources.tsv`、`docs/HOW_TO_GET_DATA.md`。

## 9. 还没定的事（公开前需要项目负责人决定）

公开还是私有（目前仓库是私有的）；许可证（现在没有 LICENSE 文件；注意：`run_*.py` 在运行时会导入 GPL 的第三方代码，选许可证前先看一眼）；是否放出 E1 权重和训练表；对课题组的署名写法；`out/pos/records_merged.tsv`（文献提取值，含已知错误）要不要放。
