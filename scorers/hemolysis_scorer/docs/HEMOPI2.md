# HemoPI2：使用说明（包里没有它的代码和权重）

HemoPI2 是别人发布的溶血预测工具。上游仓库里的代码许可是 **GPL-3.0**（`LICENSE.txt`，项目登记时核对过）；权重文件、数据文件和下载页的许可条款**没有核对**。本包不分发它的任何代码或权重，只写怎么取、怎么核对、怎么调用。`code/score_hemopi2.py` 是本项目自己写的调用封装：核对哈希，运行作者自己的特征脚本，加载作者的随机森林，输出概率。以上不是法律意见；要再分发或改动 HemoPI2 的任何文件，请先自行核对相关条款。

- 工具：HemoPI2，随机森林分类器（作者发布的 RF 模型 1），论文 DOI `10.1038/s42003-025-07615-w`（PMID 39905233）。
- 代码仓库：`https://github.com/raghavagps/hemopi2`，固定提交 `2b67a5c85422b25ae847100ebaa81ad586950928`。
- 权重和特征脚本所在的压缩包（作者服务器）：`https://webs.iiitd.edu.in/raghava/hemopi2/download/Model.zip`（约 86 MB）。项目在 2026-12-06 从这个地址取过文件；这次打包没有重新下载。审查时对该地址发过一次 HEAD 请求，返回 200，大小 85,633,005 字节，没有下载内容；下载命令见 README 第 5 步。
- 取到之后解压，得到一个 `Model/` 文件夹。`--hemopi2-dir` 要写的是 **`Model/` 的上一级**文件夹。

## 需要核对的 9 个文件

脚本在运行前逐个核对 SHA-256（`check_install.py` 同样核对）；权重文件在哈希对上之后才会被反序列化。

| 文件（相对 `--hemopi2-dir`） | 字节数 | SHA-256 |
|---|---|---|
| `Model/composition_calculate.py` | 44,507 | `c75b4b079264cbf2ec89d95e3a0fe1633a8611be84d7ea373d02c2a148902562` |
| `Model/hemopi2_ml_clf.sav` | 5,853,684 | `63973510af1b883c505e0c475297b4f9edf07b5c7bcd91546ffcb4fdec62dac5` |
| `Model/Data/atom.csv` | 466 | `16de8b333ff6dbc7539ea9d1d77a114ff6db09a6c53ddfb9ce7153aa08abaaa5` |
| `Model/Data/bonds.csv` | 317 | `9ded52e577d0f44d2a1d9cc5d932c89d312a973cf47aa538743b3b44c770f915` |
| `Model/Data/PhysicoChemical.csv` | 1,563 | `f8e94cf9464539ddd0e9e97a20da2fe0ffbdcb8a48c1a632d7117153bea11c04` |
| `Model/Data/data` | 331 | `ee61f3c40c87ccacd1b2070faad781ad0ce2e923a52b74d2a9836e2a5884061d` |
| `Model/Data/Schneider-Wrede.csv` | 2,315 | `5ae5c4e83e41490464ac0fc120e209de2e87a2b37b8ed3350b028b7760b89a56` |
| `Model/Data/Grantham.csv` | 1,460 | `87baa46a74c6510d466011358973d340d943844aeb8ce5fb46541db97aaa883c` |
| `Model/Data/aa_attr_group.csv` | 416 | `8cfa34e00a569810ab9af6c2562e27bb3dc2064eac0f24ca2920faa7ea90b4d9` |

## 环境（环境 B）

权重是用 scikit-learn **1.3.1** 保存的，换版本不保证能读、结果也不保证一样；封装在版本不是 1.3.1 时默认拒绝运行（`--allow-other-sklearn` 可以强制运行，没有测过，结果可能不同）。测试用的环境：Python 3.12.3、scikit-learn 1.3.1、numpy 1.26.4、pandas 2.1.4（完整清单 `requirements_hemopi2_env.txt`）。它与 ESM-C 的环境（numpy 2.x）不兼容，所以用两个环境，`score_both.py` 用 `--hemopi2-python` 指向环境 B 的 Python。

```bash
python3.12 -m venv hemopi2env
hemopi2env/bin/pip install -r docs/requirements_hemopi2_env.txt        # Windows: hemopi2env\Scripts\pip
```

## 单独使用

```bash
hemopi2env/bin/python -I code/score_hemopi2.py --input my_peptides.tsv --output hemopi2_out.tsv --hemopi2-dir /path/to/folder-containing-Model
```

- 输入：FASTA 或 TSV/CSV（列 `id`、`sequence`）；20 种标准氨基酸，6–40 aa。输出文件已存在时拒绝覆盖。
- 输出列：`raw_score`（随机森林判为溶血类的概率，未取整）、`score_round3`（作者脚本自己报告的三位小数）、`pred_label`（作者的默认判定：三位小数后 ≥0.45 为 Hemolytic）、`sequence`（被打分的序列，放在最后一列，供 `score_both.py --hemopi2-scores` 核对这个文件属于哪份输入）。
- **0.45 是作者的默认值，本项目没有把它当过关线用，只做过描述性评估（见下）。**作者的命令行帮助里写的阈值是 0.46，固定版代码用的是 0.45（项目登记时记录了这处不一致）。
- 分数落在 0.005 的格子上（200 棵树的投票比例），所以会有并列。
- HemoPI2 不输入 C 端信息，无法表示酰胺化；同一序列的游离端和酰胺端得到同一个分数。

## 使用上要知道的

- 它的训练数据是 DBAASP 和 Hemolytik 的 1,926 条 HC50 序列（作者论文；项目没有逐项核实），与本项目的标签来源相同。在项目的开发集上，574 个可评估肽里有 135 个与它的训练序列相同或近乎相同，所以它在开发集上的 AUROC（0.873）偏高，不能与 ESM-C 头的 0.819 直接比较。对这些来源里已有的肽，它的分数大概率偏高。
- 在 135 条外部肽上（40 溶血 / 95 安全，10 篇论文，描述性）：汇总 AUROC 0.821；同一篇论文内部 0.760；它自己的 0.45 判定：判为不溶血 66 条（其中真溶血 7 条），判为溶血 69 条（其中安全 36 条）。详见 `VALIDATION_SUMMARY.md`。
- 重复运行同一批肽，分数应当相同；项目里观察到一次例外：58 条肽在两次独立运行（批大小不同）里，有 1 条差了 0.005（一棵树的票）。原因**没有查清**。
- **模型文件是 pickle 格式**，反序列化等于执行文件里的代码。封装只在 SHA-256 与上表一致之后才加载它；哈希只能证明文件与登记的一致，不能证明文件本身安全。只在你信任的来源、核对过哈希的文件上运行。
