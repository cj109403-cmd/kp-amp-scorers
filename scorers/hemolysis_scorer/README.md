# 溶血风险打分器 #3（ESM-C 线性头 + HemoPI2）

版本 v1，2026-12-07。给一批 10–20 aa 的肽各打两个溶血风险分数，两个分数都是越低越好。

> **仓库里的这份副本**：只含代码、说明和示例，不含模型文件、缓存和数据表，所以下文需要它们的步骤在这里跑不起来；文中的 `SHA256SUMS.txt` 在仓库里叫 `SHA256SUMS.full_package.txt`（列的是完整包，用 `sha256sum -c --ignore-missing` 核对）；文中的文件夹名以仓库里的 `scorers/hemolysis_scorer/` 为准。

## 1 内容

- **分数 1 `esmc_head_score`**：冻结的 ESM-C 600M 表示 + 一个线性头。头的权重和打分代码在本包里；ESM-C 权重不在包里（见 `docs/ESMC_SOURCE.md`）。
- **分数 2 `hemopi2_score`**：HemoPI2 随机森林，别人发布的模型，代码许可 GPL-3.0。本包只有调用封装和使用说明，没有它的代码和权重（见 `docs/HEMOPI2.md`）。
- 两个都是**排序分数，不是概率，不是安全保证**；没有过关线，两个分数也没有合成一个。最终留出测试（项目里留着做最终一次性检验的测试集）没有做。要用湿实验验证。
- 口径：10–20 aa，人红细胞，溶血 = HC50 ≤ 100 µM。HemoPI2 的研究排除了短于 6 aa 的肽，作者脚本只用前 40 aa；本包输入允许 6–40 aa，10–20 aa 以外会在 `note` 列里标出。文中"安全"= 在记录的最高测试浓度下没有达到溶血阈值，是简称，不是无毒。

## 2 目录

```
README.md                          本文件
SHA256SUMS.txt                     包内每个文件的 SHA-256
example_input.tsv / .fasta         示例输入（12 条为演示格式生成的合成肽，只与项目的开发序列比对过，没有与公开肽库比对；.tsv 带 c_term 列，.fasta 没有）
example_expected_output.tsv        example_input.tsv 的预期输出（两个分数都有），用来对账
example_expected_output_fasta.tsv  example_input.fasta 的预期输出（FASTA 里所有肽的 C 端按 unknown 处理，所以头的分数与上一个文件不同）
model/                             h3_esmc_head_v1.npz（头的权重）、MODEL_INFO.json、esmc_fingerprint.npz
code/                              score_both.py（一条命令两个分数）、score_esmc_head.py、score_hemopi2.py、check_install.py、h3_common.py
docs/                              ESMC_SOURCE.md、HEMOPI2.md、VALIDATION_SUMMARY.md、ENV.json、两个环境的版本清单、verify_log.txt
```

## 3 在新机器上从零用起来

只在 Linux（WSL2 上的 Ubuntu）上测过。Windows、macOS 的命令按平台习惯写在下面，**完全没有跑过**。

- 需要两个 Python 环境（HemoPI2 要 scikit-learn 1.3.1 和 numpy 1.x，ESM-C 这边是 numpy 2.x），都用 Python 3.12。按 PyPI 上的文件清单，上面的版本在 Linux x86_64、Windows x64、macOS Apple Silicon 上有对应的轮子（macOS Intel 上没有 torch 2.11.0 的轮子）；只查了清单，没有实际安装。
- ESM-C 这边有 NVIDIA 显卡更快；没有显卡可以用 CPU（在有 GPU 的机器上用 `--device cpu` 测过，12 条肽约 5 秒；没有 NVIDIA 驱动的机器没测过）。内存至少 8 GB：CPU 运行的实测峰值见 `docs/verify_log.txt`，批大小越大内存越大（默认 16）；磁盘要放 2.3 GB 的权重和 torch 等依赖（几个 GB）。
- 下面的命令都直接调用环境里的 python，不需要激活环境。Windows PowerShell 5.1 不支持 `&&`，这里一条一行写。

**第 1 步 进入文件夹并核对**

```bash
cd scorers/hemolysis_scorer               # 本仓库里的位置；完整包（含模型文件）解压后也是这一层
sha256sum -c SHA256SUMS.txt               # 完整包：应全部 OK；仓库里用 sha256sum -c --ignore-missing SHA256SUMS.full_package.txt（macOS：shasum -a 256 -c SHA256SUMS.txt；Windows 可跳过，第 6 步的检查脚本会再核对一遍）
```

**第 2 步 环境 A（ESM-C）**

```bash
python3.12 -m venv esmcenv                # Windows：py -3.12 -m venv esmcenv
esmcenv/bin/python -m pip install torch==2.11.0 esm==3.4.1.post1 tokenizers==0.22.2 safetensors==0.8.0 numpy==2.5.5
                                          # Windows：esmcenv\Scripts\python.exe -m pip install ...（同样的包）
```

测试时的版本：torch 2.11.0+cu130、esm 3.4.1.post1、tokenizers 0.22.2、safetensors 0.8.0、numpy 2.5.5、transformers 4.57.6。torch 的 CUDA 版本请按你的显卡到 pytorch.org 选安装命令；只有 CPU 的机器可以先装 CPU 版（`--index-url https://download.pytorch.org/whl/cpu`），再装其余的包（没有测过）。`docs/pip_freeze_esmc_env.txt` 是测试环境的完整记录，**不能用来 `pip install -r`**（里面有本地版本号的 torch 和只有 Linux 的轮子）。**这一行 pip 命令没有在干净环境里重跑过。**

**第 3 步 下载 ESM-C 权重**：出处、固定版本、5 个文件的哈希和下载命令在 `docs/ESMC_SOURCE.md`。得到一个文件夹，下文记为 `ESMC-600M`。

**第 4 步 环境 B（HemoPI2）**

```bash
python3.12 -m venv hemopi2env             # Windows：py -3.12 -m venv hemopi2env
hemopi2env/bin/python -m pip install -r docs/requirements_hemopi2_env.txt        # Windows：hemopi2env\Scripts\python.exe -m pip install -r docs\requirements_hemopi2_env.txt
```

这一步同样没有在干净环境里重跑过。

**第 5 步 下载 HemoPI2 文件**：地址、9 个文件的哈希、GPL-3.0 说明在 `docs/HEMOPI2.md`。

```bash
curl -L -o Model.zip https://webs.iiitd.edu.in/raghava/hemopi2/download/Model.zip      # Windows PowerShell：curl.exe -L -o Model.zip <同一地址>
mkdir hemopi2_files
unzip Model.zip -d hemopi2_files          # Windows：tar -xf Model.zip -C hemopi2_files
```

压缩包里的路径以 `Model/` 开头（项目取文件时记录的），所以解压后应有 `hemopi2_files/Model/hemopi2_ml_clf.sav`。下文的 `hemopi2_files` 就是 `Model/` 的**上一级**文件夹。这几条命令本身没有运行过。

**第 6 步 检查脚本（核对环境和示例输出）**，用环境 A 的 python 运行：

```bash
esmcenv/bin/python code/check_install.py --esmc-dir ESMC-600M --hemopi2-dir hemopi2_files --hemopi2-python hemopi2env/bin/python
                                          # Windows：esmcenv\Scripts\python.exe code\check_install.py ... --hemopi2-python hemopi2env\Scripts\python.exe
```

它依次核对：包文件哈希、库版本（与 `docs/ENV.json` 不同只警告）、ESM-C 文件哈希、HemoPI2 文件哈希和 scikit-learn 版本，然后给示例打两个分数并与 `example_expected_output.tsv` 对账（`length`、`c_term_used`、`note` 和四个数值列，见下）。最后一行是 `ALL CHECKS PASSED` 才算通过；任何一项 FAIL 会退出码 1。

**第 7 步 给自己的肽打分（一条命令）**

```bash
esmcenv/bin/python code/score_both.py --input my_peptides.tsv --esmc-dir ESMC-600M --hemopi2-dir hemopi2_files \
       --hemopi2-python hemopi2env/bin/python --out my_scores.tsv
```

（Windows 写成一行，把两个 python 换成 `...\Scripts\python.exe`。）

- 输入：FASTA，或 TSV/CSV（列 `id`、`sequence`，可选列 `c_term`，也可写成 `cterm`、`c-term`；值 `amide` / `free` / `unknown` 或留空；UTF-8）。表里用不到的列会在屏幕上提示。**每个数据行的单元格数必须与表头相同**（少于表头的行会被拒绝，哪怕缺的是用不到的列；`c_term` 为空时写一个空单元格，不要把行尾的分隔符删掉）。引号字段可以用（引号里可以含逗号/制表符），但引号**必须在同一行内闭合**，不能跨行；单元格以 `"` 开头却没在同一行闭合（例如备注写成 `"oops`），现在会被报错；旧版把它当普通文字接受。**FASTA 里没有 C 端信息，每条肽都按 `unknown` 处理**；要给 C 端请用 TSV/CSV。序列必须是大写、只含 20 种标准氨基酸、6–40 aa，不能含空格（小写字母常用来表示 D-氨基酸，不接受），`id` 不重复。相同的序列只算一次，所以相同序列（C 端设置相同）的分数完全相同。
- 输出文件和 `my_scores.tsv.meta.json`（库版本、设备、输入哈希）都不能已经存在；换文件名重跑。
- 顺序：检查输入，先跑 HemoPI2（很快，环境不对时先报错），再核对 ESM-C 文件夹并跑 ESM-C。两个环境是同一个时可以不写 `--hemopi2-python`。`--skip-esmc` / `--skip-hemopi2` 只跑一个分数；`--device cpu` 强制用 CPU；`--no-hash-check` 跳过对 2.3 GB 权重文件的哈希（仍核对它的字节数和 4 个小文件）；`--hemopi2-scores 文件` 直接使用 `code/score_hemopi2.py` 的输出（检查 id 集合、`sequence` 列与这份输入的序列逐条相同、0–1 的数值；没有 `sequence` 列的旧输出文件会被拒绝，请用本版本的 `score_hemopi2.py` 重新生成）。`--allow-other-sklearn` 只在单独运行 `score_hemopi2.py` 时有，一条命令的路线不提供。
- ESM-C 每次运行会打印几行以 `ESMC:` 开头的库提示（没有装 Transformer Engine、flash-attn 等），这是正常的；真正的检查是随后的 `fingerprint: ... (ok)` 一行。每次运行（以及 `check_install.py`）还会先核对 `model/` 里三个小文件（头、指纹向量、`MODEL_INFO.json`）的 SHA-256 与脚本里登记的值一致，并核对头的数组名、长度、C 端酰胺标记的训练均值与 `MODEL_INFO.json` 的记载一致；不一致就退出并列出哪个文件。`head_scores` 遇到 `amide` / `free` / `unknown` 之外的 C 端值会报错（命令行路径本来就只会给出这三个值）。

**示例对账**：在命令后加 `--compare example_expected_output.tsv`（输入用 `example_input.tsv`；输入用 `example_input.fasta` 时对 `example_expected_output_fasta.tsv`），会先检查这个预期文件的格式，再逐列对比 `sequence`、`length`、`c_term_used`、`note`（要完全相同）和 `esmc_head_score`、`hemopi2_score`、两个名次列（容差见下），打印 `COMPARE OK` 或 `COMPARE FAILED`；某一列在输出里（或预期文件里）整列都是 NA（例如加了 `--skip-hemopi2`）时只比其余列，并标 `(partial)`；只有部分行是 NA（单边 NA），或任何一行出现 NaN/Inf 时，一律判 `COMPARE FAILED`。容差：`esmc_head_score` 1e-3（同一台机器 GPU 上实测相差 0；同一台机器改用 CPU 实测最大相差 9e-6），`hemopi2_score` 0.0051（分数在 0.005 的格子上，允许差一票），名次列 0.1（一票之差可能让并列组里的肽移动几个名次）。

## 4 输出列

| 列 | 含义 |
|---|---|
| `id`、`sequence`、`length` | 输入 |
| `c_term_used` | `amide` / `free` / `unknown`。头里有一个 C 端酰胺标记；`unknown` 取训练集均值（对分数没有贡献）。HemoPI2 不用这一列 |
| `esmc_head_score` | 线性头的 logit，越高越像溶血肽。不是概率，数值范围随输入而定 |
| `hemopi2_score` | HemoPI2 随机森林判为溶血类的概率，0–1，格点 0.005 |
| `esmc_rank_pct`、`hemopi2_rank_pct` | 该分数在**这份输入文件内**的名次百分位（平均名次 / n）：最小可能值是 1/n（本批里风险最低），1 = 最高。随批次变化；少于 10 条时是 `NA` |
| `note` | 长度在 10–20 aa 之外时的提示；少于 10 条肽时还会写 `rank columns need at least 10 peptides` |

## 5 怎么看这两个分数

- 每个分数单独看排名；不要直接套阈值。包里没有过关线，也没有把两个分数合成一个分数。HemoPI2 作者的默认判定（≥0.45）只做过描述性评估：在 135 条外部肽里，95 条安全肽有 36 条被它判为溶血；本项目没有把它当过关线用。
- 想把"两个都判高风险"的肽先剔除，可以用两个 `*_rank_pct`：两列都靠近 1 的先剔除；剔除线由使用者定，本包不设。**这个做法本身没有评估过**（评估过的是两个名次的平均，没有可辨别的增益）；名次只在这份输入文件内有意义，换一批会变，少于 10 条时没有。
- 两个分数在 135 条外部肽上的秩相关是 0.77，多数肽的排序相近；两者哪个更好，现有数据分不出来（`docs/VALIDATION_SUMMARY.md`）。
- 分数是在候选肽之外的数据上定的，候选肽的来源分布与训练数据越不同，读数越要小心。

## 6 数据口径（ESM-C 线性头）

- 标签：溶血 = HC50 ≤ 100 µM（人红细胞）；安全 = 明确高于；标签含糊或没有标签的肽不用。标签规则是项目内部的定义，来自项目整理的文献溶血记录（DBAASP 与 Hemolytik2，2026-12-01 的快照）。**这两个库的再分发和使用条款没有核对。**
- 训练：开发实体 3,279 个（唯一序列 3,084 条），有明确标签的 1,137 个（溶血 413 / 安全 724）。头 = 标准化的 1,152 维 ESM-C 向量加一个 C 端酰胺标记 → L2 逻辑回归，C = 0.01（在不含最大家族的有标签实体上按家族整块的内层交叉验证从 1e-4…1 里选）。
- 最大的一个家族块占有标签实体的 49.5%（563 个）。
- **训练表和标签表不在包里**（来源数据库的再分发条款没有核对，按规则也不外放）。头的权重文件里有：训练均值、尺度、系数各 1,153 个数，一个截距，一个 C 端酰胺标记的训练均值（`model/h3_esmc_head_v1.npz`）。

## 7 验证（全部细节在 `docs/VALIDATION_SUMMARY.md`；区间 = 家族整块自助法的 1.5%–98.5% 分位，不是 95% 置信区间）

- **开发集交叉验证**（574 个可评估肽，家族整块分折）：ESM-C 头 AUROC 0.819（区间 0.755–0.884）；保留最安全的一半，漏进的确定溶血 7.2%（随机保留 26.3%）；5 特征基线 0.731，只看长度 0.688。**这个 0.819 偏乐观，不能当作性能数字引用**：它是在同一批折上比较多个方案之后的读数，每个肽的分数还是 5 次重复的平均。这个头是探索性方案（只用 ESM-C 表示，不是预先登记的完整方案），阶梯对照是报告性的。
- **外部测试**（公开文献，最终用于评估的 135 条，40 溶血 / 95 安全，10 篇论文；描述性）：同一篇论文内部的 AUROC：ESM-C 头 0.80，HemoPI2 0.76；汇总数 0.84 / 0.82 偏高，因为包含跨论文配对和少数与开发集较相似的肽。两者的差别在这批数据上分不出。这 135 条的来源：新找的一批候选 135 条里有 58 条已经在项目自己的库里，已剔除，剩 77 条（18 溶血）；再加上更早一次外部测试里用过的 58 条（22 溶血），共 135 条。所以只有 77 条是新的，18 条溶血低于事先定的 20 条底线；在这 77 条上 ESM-C 头 0.815，HemoPI2 0.849。
- **没做**：最终留出测试（序列和标签没有读过；项目早期只读过匿名的组成计数）；前瞻的、别的实验室口径上的验证。

## 8 限度

1. 两个分数都是筛选用的排序分数，不是安全保证；低分不等于不溶血，要靠湿实验确认。
2. 开发集数字偏乐观：标签只有一套来源；方案比较和重复平均见上；本包的头用了全部有标签实体训练（C 值是在这份开发数据上选的），没有单独的留出评估。
3. 外部测试只有 10 篇论文，其中只有 3 篇同时含溶血和安全肽（只有 2 篇每类不少于 3 条），"安全"标签是外推的，各论文的实验口径不同；只作描述。
4. HemoPI2 的训练数据来自 DBAASP 与 Hemolytik，与本项目的标签来源大体相同；在项目的开发集上有 135/574 的序列与其训练序列相同或近乎相同，所以它在开发集上的数字偏高。
5. ESM-C 头只看序列字母和一个 C 端酰胺标记，看不到其他修饰；HemoPI2 看不到 C 端的化学状态（酰胺或游离）。
6. 只评估过 10–20 aa 的肽。
7. 同一条肽在不同批、不同设备上的分数有很小的数值差：ESM-C 头在 10–20 aa 上最大约 1e-5，6–40 aa 的随机肽上观察到最大约 1e-4（比对账容差 1e-3 小得多）；HemoPI2 观察到过一次一棵树的票差 0.005，原因没有查清。相同的序列在同一次运行里只算一次，分数完全相同。
8. 只在 `docs/ENV.json` 的环境里测过（Linux）。没有在别的机器上跑过。
9. 许可：ESM-C 权重的许可没有核对，由它派生的头和指纹向量是否受同样条款约束也没有核对；DBAASP、Hemolytik2 的条款没有核对；HemoPI2 见 `docs/HEMOPI2.md`。对外使用或商用之前请先核对。本包自己的代码和头没有附许可声明。

## 9 这个包测过什么

测过（记录在 `docs/verify_log.txt`，以及 zip 旁边的 `fresh_check_h3_hemolysis_scorer_v1.txt`）：
- 头的导出与研究流程里的打分逐位相同。
- 解压到新目录后，用本文件第 7 步的命令跑 ESM-C 那一路（`--skip-hemopi2`）：GPU 上与预期输出相差 0，CPU 上最大相差 9e-6；FASTA 输入与对应的预期文件一致；输入和选项检查（小写、非 ASCII、序列里的空格、重复 id、长度、缺列、空表、控制字符、错误的 python 路径、不存在的输出或临时文件夹、已存在的输出文件、错误的预期文件、不可写的输出文件夹等，共 30 多种）会给出一行错误信息而不是堆栈；这个说法只对测过的这些情况成立。
- HemoPI2 那一路（封装、示例、FASTA、`score_both.py --skip-esmc`、拒绝错误目录和已存在的输出）在项目的隔离沙箱里测过，与项目登记的批量打分脚本在 12 条示例肽上分数逐位相同。
- 合并步骤：用沙箱里得到的 HemoPI2 分数和 ESM-C 分数合并，输出文件与预期输出文件逐字节相同。
- `check_install.py` 在故意配错环境（用环境 A 的 python 当 HemoPI2 的 python）时，ESM-C 一侧全部 PASS，只在 scikit-learn 版本和示例两项报 FAIL，退出码 1。

**没测过**：
- 把两个模型放在同一次 `score_both.py` 调用里连续运行（项目规定 HemoPI2 只在隔离沙箱里运行，沙箱里没有 ESM-C，所以两条腿和合并步骤是分别测的）；因此 `check_install.py` 打印 `ALL CHECKS PASSED` 的成功路径也没有被看到过。第一次在新机器上用，请先运行它。
- 第 2、4 步的 pip 命令（在干净环境里）、第 3、5 步的下载命令；README 里的步骤不是从头到尾在新环境里照着跑过的，测试用的是项目自己的环境。
- Windows、macOS；ESM-C 在 RTX 5090 Laptop GPU 以外的显卡；超过 12 条肽的输入（ESM-C 每批 16 条以上、HemoPI2 每 200 条分块）、少于 10 条肽（名次列为 NA）、长度在 10–20 aa 之外（`note` 列）；`--hemopi2-tmp-dir`、`--fingerprint-threshold`、`--allow-other-sklearn`，以及 `--no-hash-check` 和 `--batch-size` 的大部分组合；没有 NVIDIA 驱动的机器。
- 把 HemoPI2 的封装直接在沙箱外运行。注意 HemoPI2 的模型文件是 pickle 格式，反序列化等于执行文件里的代码；封装只在 SHA-256 与登记值一致之后才加载，哈希只能证明文件与登记的一致，不能证明文件安全。

## 10 版本

- v1（2026-12-07）：首次打包。
