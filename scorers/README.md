# scorers/ —— 三个打分器的代码、说明和单元测试（只读参考）

**一句话**：#1 E1 分类器放的是 12-11 的 R2 包（`amp_classifier/`，整个包原样放入）；#2 Kp MIC 排序器（`kp_mic_ranker/`）和 #3 溶血打分器（`hemolysis_scorer/`）放的是 12-09 的 R1 包的代码和说明。三个包里的代码（`.py`）与项目里的包逐字节相同（#2、#3 只改了文件夹名；单元测试里有 3 个文件为去掉本机路径改过，见下）。权重、训练表、缓存、留出测试序列表**没放**，所以这里**不能直接跑出分数**；要跑，用完整包，或等项目决定公开权重（见上一级 README 第 9 节）。

## 三个包是什么

| 文件夹 | 打分器 | 版本 | 形式 | 测过的环境 | 没放 |
|---|---|---|---|---|---|
| `amp_classifier/` | #1 E1：通用抗菌肽分类头 | 2.0.0（R2；暂定版本号） | 可安装的 Python 包（`pyproject.toml`，`python -m amp_classifier`）+ 自带 `tests/` | 见其 `docs/ENVIRONMENT.md` | 9 个模型文件（约 46 MB：6 个 LoRA 快照、`bmf_v1.npz`、两个小 JSON；见 `model/README.md`）；ESM-C 600M 权重 |
| `kp_mic_ranker/` | #2 肺炎克雷伯菌 MIC 排序器 | R1（2026-12-09，在 12-04 的开发阶段包上整理） | 脚本文件夹，**不是**可安装的包（没有 `pyproject.toml`） | Linux，Python 3.12.16，NumPy 2.5.5，SciPy 1.18.1，scikit-learn 1.9.1，PyTorch 2.11.0，Transformers 4.57.6，esm 3.4.1.post1（其 README） | 全部 `.npz`（模型参数、参考分布）、`cache/`（54 MB）、`data/`、`docs/strong_*`、`replay/` 的数据表 |
| `hemolysis_scorer/` | #3 溶血打分器（ESM-C 头 + HemoPI2） | v1，R1（2026-12-09） | 脚本文件夹，**不是**可安装的包；要两个 Python 环境 | ESM-C 环境：Python 3.12.16，torch 2.11.0+cu130，esm 3.4.1.post1，numpy 2.5.5；HemoPI2 环境：Python 3.12.3，scikit-learn 1.3.1，numpy 1.26.4，pandas 2.1.4（`docs/ENV.json`） | `model/*.npz`（ESM-C 头、指纹）；HemoPI2 作者的代码和权重（GPL-3.0，不在本仓库） |
| `tests_reference/` | #2、#3 的单元测试（13 个 py） | — | 见下 | — | — |

许可证：三个包都还没选；仓库里暂时没有 LICENSE 文件。#1 的 R2 包自己的 `README.md` 里有它的许可说明待办。

## 文件夹改名对照

#2、#3 的原包带着交付轮次的名字，进仓库时改了：`mic_predictor_r1` → `kp_mic_ranker`，`h3_hemolysis_scorer_v1_r1` → `hemolysis_scorer`；单元测试文件夹 `tests_reference/mic` → `tests_reference/kp_mic_ranker`，`tests_reference/h3pack` → `tests_reference/hemolysis_scorer`；两个包里的 `R1_NOTE.md` → `CHANGELOG.md`。**只改文件夹名和文件名，没有动任何 `.py`**（`.py` 里按名字读的 `docs/ENV.json`、`docs/HEMOPI2.md`、`docs/ESMC_SOURCE.md`、示例文件和 `model/` 等都没改名，改名会让它们的报错信息和 `check_install.py` 对不上）。

## 校验

- `amp_classifier/SHA256SUMS.txt` 列了示例文件和 9 个模型文件；模型文件不在仓库里，所以用 `sha256sum -c --ignore-missing SHA256SUMS.txt`。
- #2、#3 包里的 `SHA256SUMS.txt` 在这里改名为 `SHA256SUMS.full_package.txt`（列的是完整包）。其中放进来的文件的行已更新成本仓库里的版本（共 2 行 #2、3 行 #3 的哈希有变化，都是改过的文本文件；`R1_NOTE.md` 的一行改成 `CHANGELOG.md`），没放进来的文件（权重、缓存）的行还是原件的哈希。用 `sha256sum -c --ignore-missing SHA256SUMS.full_package.txt` 应全部 OK。
- 放进来的 117 个文件里，107 个与项目原件逐字节相同（`.py` 共 66 个，其中 3 个改过）；改过的 10 个文件是 `kp_mic_ranker/CHANGELOG.md`、`kp_mic_ranker/README.md`、`kp_mic_ranker/SHA256SUMS.full_package.txt`、`hemolysis_scorer/CHANGELOG.md`、`hemolysis_scorer/README.md`、`hemolysis_scorer/SHA256SUMS.full_package.txt`、`hemolysis_scorer/docs/VALIDATION_SUMMARY.md`、`tests_reference/kp_mic_ranker/_support.py`、`tests_reference/hemolysis_scorer/test_f303_read_input.py`、`tests_reference/hemolysis_scorer/test_f305_head.py`。改了什么逐条在 `../PROVENANCE.md`；三类替换：去掉个人称呼和本机路径、与留出测试集有关的具体名称、交付轮次相关的内部称呼。

## 整理和等价性验证不是这次做的

- **#1（R2）**：R2 对 R1 在有效输入下输出逐字节一致，没有无法解释的差异（项目内部记录，在补丁 P1–P5 前后都测过的部分以其 `CHANGELOG.md` 为准；**本包没有重跑**）；改了什么见 `amp_classifier/CHANGELOG.md`。只在一台机器、一块 GPU、一套库上测过，别的机器没测，bf16 的结果换机器可能在小数点后第二位有差别。
- **#2、#3（R1，12-09）**：下表取自项目里的定稿记录（**本包没有重跑**）。

| 包 | 对旧版的等价性（原环境里，旧版 / 修 bug 版 / 新版三棵树喂同样输入） | 单元测试 | 变异检验（故意改坏，测试台报不报警） |
|---|---|---|---|
| #2 | 327 个用例，输出逐字节相同 | 84 条通过 | 17 个里 16 个报警，另 1 个由单元测试单独盯住 |
| #3 | 509 个用例 + 约 1.8 万个函数层输入逐项相同 | 78 条通过（Windows） | 5 / 5 |

限度：#2、#3 的逐位相同只在原环境成立（WSL Ubuntu、Python 3.12、numpy 2.5.5、torch 2.11、一块 RTX 5090 笔记本 GPU），换机器、版本、线程数没核对；#3 的 HemoPI2 随机森林没有真跑，测试里用的是替身；#2 的 `--refit` 和 `--mode full` 没验。等价性测试台本身（三棵树的构建与比较脚本）依赖项目内部目录，没有放进来。会改变输出的几项待办按项目决定保持原样。

## tests_reference/ 怎么用

#1 的测试在 `amp_classifier/tests/`（pytest），见该包 README。这里的是 #2、#3 的单元测试：它们按项目审查工作区的目录布局找被测代码（`_baseline/` 与 `*_next/` 两棵树），在 GitHub 克隆里**不能直接运行**；放进来是为了让人看到每个包测了什么。文件名里的 `f203`、`f301` 之类是项目内部的发现编号，和两个包的 `CHANGELOG.md` 里的 F-编号对应；测试文件开头的运行命令（`tests/mic/…`）是审查工作区里的路径，没改。三个文件有改动：`kp_mic_ranker/_support.py` 和 `hemolysis_scorer/test_f305_head.py` 里写死的本机路径改成环境变量 `MIC_REVIEW_PACK`、`H3_REVIEW_MODEL`（不设就跳过依赖它们的用例）；`hemolysis_scorer/test_f303_read_input.py` 只改了两处注释里的称呼。
