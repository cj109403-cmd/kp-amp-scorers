# E1：抗菌肽打分器（amp-classifier）

[English](README.md) | 简体中文

本文是 `README.md`（英文，为准）的中文翻译，结构和内容一致；两者不一致时以英文版为准。

E1 给一条 8–50 个氨基酸的肽打一个分：它多像 DBAASP 里至少有一条 MIC ≤32 µM 记录的抗菌肽。用途是对一批候选序列做粗排，把明显不像的排到后面。

本仓库只有打分代码。训练好的模型文件、ESM-C 600M 权重和训练数据都不在里面（见[环境要求](#环境要求)）。模型是冻结的，这里没有训练代码。

本 README 和 `docs/` 里用的证据标签：**实测**＝作者在实际运行或对实际文件计数时观察到的；**项目记录**＝来自项目文档、没有为本仓库重新计算；**[未测]**、**[未做]**、**[未确认]**、**[推断]** 按字面理解。

## E1 是什么，不是什么

- E1 是一个相对读数。新肽是在一把固定的参考尺子（1,754 条参考序列的分数分布）上读出来的，E1 越高，表示越像 DBAASP 里有活性记录的肽。它**不是概率**，用本代码也不能换算成概率。
- 它**不是**对肺炎克雷伯菌或任何其他菌种的 **MIC 预测**。训练用的标签来自 DBAASP，不区分菌种、菌株和培养条件：阳性标签的意思是"任意菌种上至少有一条 ≤32 µM 的记录"。
- 它**不涉及溶血或毒性**，也不保证湿实验里有活性。
- 它没有和现有的抗菌肽预测工具比过，所以这里没有任何依据说它比它们好。E1 没有在留出测试集上评估过，所以也没有留出测试的成绩（见 `docs/VALIDATION.md`）。

## 环境要求

- Python 3.12 或更新，以及带 CUDA 的 NVIDIA 显卡。打分只在 GPU 上跑；没有 CUDA 设备时程序会打印一条信息并以状态 2 退出。
- **ESM-C 600M 权重**，需要你自己获取：Hugging Face `biohub/ESMC-600M`。程序会核对 `model.safetensors` 的 SHA-256 是 `526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce`。这份权重的许可没有核实（`docs/ENVIRONMENT.md`）。
- **模型包**（9 个文件：6 个 LoRA 检查点、BMF 参数、参考尺子和 LoRA 设置），和代码分开发放。放进 `model/`，见 `model/README.md`。
- 显存：空闲显存低于 6 GiB 时程序会警告。真正的最低需求没有测过 [未测]。项目里更早的一个打分工具要求约 12 GiB 空闲（项目记录）。

代码只在一个环境里跑过（`docs/ENVIRONMENT.md`）。它要的 ESM-C 实现是 `esm` 包 3.4.1.post1 版里的 `EsmcForMaskedLM`；别的 ESM-C 实现没有试过 [未测]。

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install .                  # 开发用：pip install -e ".[dev]"
```

`pip` 会按 `pyproject.toml` 的声明装 `numpy`、`biopython`、`torch`（2.11.x）、`esm`（3.4.1 或 3.4.2）、`transformers`（4.57.6 或更新的 4.x，`esm` 的要求）和 `peft`。如果想要和测试时完全一样的版本，先用 `pip install -r requirements-tested.txt` 装好（文件里已指向 PyTorch 的包索引，torch 的 CUDA 版从那里取）。

装好之后，命令 `score-e1` 和 `python -m amp_classifier` 作用相同。

## 快速上手

把模型包放进仓库根目录的 `model/`，和 `SHA256SUMS.txt` 并排：

```
SHA256SUMS.txt
model/LORA_CONFIG.json
model/reference_stats.json
model/bmf/bmf_v1.npz
model/lora/lora_s{101,102}_e{3,4,5}.pt
examples/example_input.fasta
examples/example_expected_output.tsv
```

然后在仓库根目录：

```bash
sha256sum -c SHA256SUMS.txt        # 11 行，应全部 OK

ESMC=/path/to/ESMC-600M            # Hugging Face 的文件夹，里面有 config.json 和 model.safetensors
score-e1 --input examples/example_input.fasta --model-dir model --esmc-dir "$ESMC" \
         --out my_output.tsv --compare examples/example_expected_output.tsv
```

程序会依次打印：模型文件和 `SHA256SUMS.txt` 对得上、ESM-C 权重哈希对得上（2.3 GB 的文件算哈希要一会儿，`--skip-esmc-hash` 可跳过）、找到的 GPU、打分的序列条数，以及一行比较结果。最后一行应该是 `COMPARE OK (max difference <= 0.05)`；否则退出状态是 3，先查环境。

打自己的肽：把 `--input` 换成你的 FASTA 或 TSV/CSV 文件，`--out` 换一个新文件名；已有的输出文件不会被覆盖。

**关于样例。** `examples/example_input.fasta` 里的 12 条序列：9 条是常见的文献肽（magainin 2、pexiganan、melittin、LL-37、cecropin A、indolicidin、buforin II、temporin A、aurein 1.2），3 条是人工序列（GS 重复、DE 重复、poly-Ala），只用来演示格式。文献肽的序列是凭记忆写的，没有逐条对原文核对：不要当作参考序列引用。`examples/example_expected_output.tsv` 里的分数只是演示用的读数，不说明这些肽有没有活性。

## 输入和输出

**输入。** FASTA 文件，或 TSV/CSV 表。FASTA 里 id 取 `>` 行的第一个词，折行的序列行会接起来。表需要一列 `id`（或 `row_id`）和一列 `sequence`；第一行里有制表符就按制表符分隔，否则按逗号。每一行都要满足：

- 最多 20,000 行；id 非空、不重复，不含制表符和换行；
- 序列 8–50 个残基，大写，只含 20 种标准氨基酸（`ACDEFGHIKLMNPQRSTVWY`）。小写会被拒绝，不会自动转换。

只要有一行不合格就整批不打分：程序打印 `input error: ...` 并以状态 2 退出。表头有重复列名、或数据行比表头宽，也会被拒绝。

**输出。** 一个新的制表符分隔文件（UTF-8），每个输入行一行，顺序与输入相同：

| 列 | 含义 |
|---|---|
| `id`、`sequence`、`length` | 读入的内容 |
| `E1` | 分数；越高越像有活性记录的 DBAASP 肽 |
| `LoRA_snapshot` | 6 个 LoRA 检查点 logit 的平均（原始 logit，还没过尺子） |
| `BMF` | BMF 逻辑回归头的决策值（原始值，还没过尺子） |
| `note` | `ok`，或对超过 25 个残基的序列的提示：评估指标只在 8–25 aa 上算过 |

数值按完整浮点精度写出。程序还会在旁边写一个 `<out>.meta.json`，里面有序列条数、顺序、批大小、耗时、输入文件的 SHA-256、GPU 名称、Python 和各包版本，以及你传给 `--esmc-dir` 和 `--model-dir` 的**文件夹路径**；转给别人之前请先看一下。

**选项。**

| 选项 | 默认 | 含义 |
|---|---|---|
| `--input` | 必填 | FASTA 或 TSV/CSV |
| `--out` | 必填 | 输出 TSV；它或 `<out>.meta.json` 已存在、或它所在的文件夹不存在时，程序拒绝运行 |
| `--model-dir` | 必填 | 模型文件夹；它的上一级要有 `SHA256SUMS.txt` |
| `--esmc-dir` | 必填 | 放 ESM-C 600M 文件的文件夹 |
| `--order` | `sorted` | `sorted`：按（长度，序列）组批，与行顺序无关；`given`：按文件顺序 |
| `--batch` | 32 | 每个 GPU 批的序列条数；必须是不小于 1 的整数，否则在读命令行时就被拒绝（退出状态 2） |
| `--skip-esmc-hash` | 关 | 不对 `model.safetensors` 算哈希；`SHA256SUMS.txt` 缺失时也允许继续（带警告） |
| `--compare` | 无 | 预期输出的 TSV（列 `id`、`E1`；有 `sequence` 列时也会比对序列）；文件不存在时在打分之前就被拒绝 |
| `--tol` | 0.05 | `--compare` 时 E1 的最大绝对差，不超过它算一致 |

9 个模型文件的哈希每次运行都会核对，只有在清单缺失并且给了 `--skip-esmc-hash` 时才不核对。程序默认设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1` 和 `TOKENIZERS_PARALLELISM=false`（你自己设过的不会被改），所以 Hugging Face 的库不会联网。

**退出状态。**

| 状态 | 含义 |
|---|---|
| 0 | 打分完成；用了 `--compare` 时比较也通过 |
| 1 | 未捕获的异常（Python 回溯） |
| 2 | 输入或环境用不了，信息打印在标准输出：输入无效、输出文件已存在、`--out` 所在文件夹不存在、`--compare` 的文件不存在、模型文件夹不全、模型文件被改或没列进清单、缺少 `SHA256SUMS.txt`（信息以 `model check failed:` 开头）、没有 `model.safetensors`、ESM-C 哈希不符、没有 CUDA 设备。命令行参数解析器的用法错误（`--batch` 小于 1 就是一例）也以 2 退出，它的用法行和 `error:` 行打印在标准错误 |
| 3 | `--compare` 没通过，预期表里有重复 id 也算（一行 `COMPARE FAILED: ...`） |

## E1 怎么算

E1 = (z(LoRA) + z(BMF)) / 2，其中 z(v) = (v − 均值) / (标准差 + 1e-12)，均值和总体标准差冻结在 `model/reference_stats.json` 里。LoRA 分量是 ESM-C 600M 加低秩适配器（加在全部 36 个块的注意力上）和一个作用在残基平均池化状态上的线性头所给出的 logit，对 6 个检查点取平均（2 个种子 × 第 3、4、5 个 epoch）。BMF 分量是对 ESM-C 第 3 块输出（块号从 0 数起的 3 号，即第四个 transformer 块）的残基平均池化（1,152 个数）加 428 个手工序列特征做逻辑回归（C = 0.001）。尺子是这两个分量在 1,754 条留出测试序列（只用序列）上的分布，所以新肽是对着它们来读的。细节、训练设置和尺子的数值见 `docs/MODEL.md`；数据见 `docs/DATA.md`。

## 可复现性

- **E1 会随同一 GPU 批里还有哪些序列而略有变化。** 编码器用 bf16，批内较短的序列要补齐。同一条序列放进不同的批，E1 最多差约 0.03（作者实测）；参考批上 E1 的标准差约 0.95。**两条序列的分差小于约 0.03 时不要解读。**
- 默认的 `--order sorted` 按（长度，序列）组批，所以结果与文件的行顺序无关。但它取决于文件里有哪些序列（增减行批次就变）；这是上面批次效应的推论 [推断]。要逐位复现，请保持同一个文件、同样的 `--batch` 和 `--order`。
- 在用过的那一台机器上，输入和选项相同的重复运行得到相同的输出（项目记录，没有重算）。换 GPU、驱动、库版本或操作系统后是否相同没有测过 [未测]。测试环境里的库提示信息（没有安装 Transformer Engine、xformers、flash-attn）见 `docs/ENVIRONMENT.md`。
- `--compare` 的默认容差（E1 差 0.05）比"默认顺序在 1,754 条参考序列上的打分与项目里锁定分数之间的最大差"（0.029；项目记录，见 `docs/VALIDATION.md`）大。如果在你的机器上比较没通过，先查环境，别先放宽容差。

## 已知限度

- E1 回答的是"像不像 DBAASP 里在任意菌种上有活性记录的肽"。它是粗过滤。要看某个菌种或溶血，请用别的工具。
- 标签只来自 DBAASP，不分菌种和条件。约一半标签的证据只来自酰胺化或乙酰化肽的记录（项目记录），而模型只看字母，看不到端基。
- 只接受 8–50 aa 和 20 种标准氨基酸。评估指标只在 8–25 aa 上算过；超过 25 aa 的读数要更谨慎（`note` 列会标出）。
- 请用**排名**，别套阈值。项目里定的阈值 t* = −0.9551 是在选型阶段的折内 z 尺度上定的；搬到冻结的尺子上没有验证。
- 候选列表的组成越接近参考批（其中 86.8% 是 8–25 aa），读数越可靠；差得很远的序列读数更不可靠。
- 数据全部来自同一个库，所以交叉验证的读数可能偏乐观 [推断]。按切分的设计，留出测试集里有一部分序列在开发数据里有近亲，所以这个集合上的任何数字都要带着这一点去读（`docs/DATA.md`）；这里不报告留出测试的成绩。
- 能说明 E1 实际有没有用的两件事，即与其他工具比较、在留出测试集上评估，都还没有做。

## 开发

```bash
pip install -e ".[dev]"
pytest                    # 标有 "gpu" 的测试需要 CUDA GPU、ESM-C 权重和模型文件夹
ruff check
ruff format --check
```

标有 `gpu` 的测试通过环境变量 `AMP_ESMC_DIR` 和 `AMP_MODEL_DIR` 找权重和模型文件夹；`pytest -m "not gpu"` 运行其余的。分数取决于数值代码的每个细节（`src/amp_classifier/` 里的 `esmc.py`、`features.py`、`scoring.py` 和 `batching.py`：bf16 自动混合精度、float32 适配器、池化、检查点键名、批顺序）：没有重新和参考输出比对之前，不要"整理"它。

## 已知问题

下面这些在测试环境里就是这样；都不会改变有效输入的分数。

1. **错误信息打印在标准输出**，和结果在同一个出口。例外是参数解析器的用法错误：用法行和 `error:` 行打印在标准错误（退出状态 2）。
2. **`--compare` 的预期表必须有 `id` 和 `E1` 两列；** 没有时程序以一个裸的 `KeyError` 停下 [读代码得知]。
3. **ESM-C 文件夹里只核对了 `model.safetensors` 的哈希，** `config.json` 和分词器文件没有核对 [读代码得知]。

## 文档

- `docs/MODEL.md`：模型卡（结构、训练设置、参考尺子）。
- `docs/DATA.md`：标签规则，以及对留出测试集的提醒。
- `docs/VALIDATION.md`：做过哪些检查、怎么做的，带证据标签。
- `docs/ENVIRONMENT.md`：测试环境、ESM-C 权重、依赖的许可。
- `CHANGELOG.md`。

## 许可

目前还没有选定许可。在加入许可之前，没有授予任何使用、复制或修改代码的许可。依赖库各有自己的许可，ESM-C 权重的许可没有核实（`docs/ENVIRONMENT.md`）。训练标签来源 DBAASP 的使用条款也没有核对 [未核实]。

## 引用

之后会加入引用条目。在此之前，请引用本仓库和 `pyproject.toml` 里的版本号。
