# REFACTOR_REPORT —— 可读性整理记录

## 1. 结论（数字在前）

- **打分包 #1 / #2 / #3**：可读性整理 12-09 已经做完（去重复、拆长函数、魔法数起名、查重复 ID 提速等），旧版对新版的输出逐字节一致已在原环境里验证；#1 在 12-11 又做了第二轮（R2：`src/` 布局、测试、文档），有效输入下 R2 与 R1 输出逐字节一致。**本包没有重做任何一轮**；`scorers/` 里的 `.py` 全部与项目里的包逐字节相同（#1 是 R2，#2、#3 是 R1）。数字和限度见 `scorers/README.md`。
- **考卷脚本（27 个）**：整理了 **1 个**（`scripts/s5_analysis_v2.py`），**66 个输出文件与整理前逐字节相同**（0 个不同）。其余 26 个**没有动**，原因在第 3 节。

## 2. s5_analysis_v2.py（统计主脚本）

| | 整理前 | 整理后 |
|---|---|---|
| 总行数 | 246 | 402 |
| 非空、非注释行 | 224 | 348 |
| 最长一行（字符） | 427 | 137 |
| 超过 120 字符的行 | 38 | 9 |
| 分号（一行多条语句） | 75 | 9 |

行数变多了：原来很多行是 `a; b; c` 的写法，一行 200–400 字符，拆开后行数增加，不是新加了逻辑。

改了什么：

1. 删死代码：`SEED + abs(hash(name)) % 100000 if False else SEED + sum(map(ord, name))` 里 `if False` 的那半句永远不会执行，只留实际生效的 `SEED + sum(map(ord, name))`；去掉没用的 `import json`、`add()` 里没用的参数 `thr_default`、重复的 `if "E1" in models` 判断。
2. 一行多条语句拆开，一条一行；长函数 `evaluate` 里的注释说明了重抽样单位（阳性按论文、易阴性跟着自己的阳性、难阴性公开库逐条）。
3. 变量改名：`sp/sn/dp/dn` → `rank_p/rank_n/dec_p/dec_n`，`R/f` → `recall/fpr`，`ranks_avg` 的 `flag/gid` → `new_value/group`，`add` → `add_model`，`build_configs()` 里的列表 `C` 改成 `cfgs`（不再和校准表 `C` 同名）。**公共名字没有改**：`cfg`、`evaluate`、`calibration`、`M`、`SC`、`RANK`、`MODELS`、`P0`、`H1`、`H2`、`OUT` 被 `l2b`、`l3b`、`l4`、`e1_vote` 当模块导入使用。我一度把 `cfg` 改了名，随包自检立刻报出 4 项失败（`AttributeError`），已改回，现在自检全过。
4. 同一个 F1 公式写了两遍 → 抽成 `f1()`；`anchor()` 里每个模型都重算一遍的集合挪到循环外。
5. 文档字符串重写：去掉不存在的 `tables` 子命令和不存在的 `IVV_SYNTH` 环境变量说明；"为什么"写在注释里（为什么平局占 2% 以上算退化、为什么比较 E1 与对方时只用对方能打分的行）。
6. 配置表按组（sens_a…sens_d）分段并说明每组查的是什么。

没动：阈值（0.95 / 0.99 分位、2% 平局线、`E1_TSTAR`、固定的 0.30 / 0.79 两条线）、随机种子、抽样顺序和次数、指标公式、"阳性或阴性少于 10 条就跳过"的检查、停点 T8（锚点超差就停）的逻辑。

**等价检查**（在本机的 Linux 虚拟机里，numpy 2.2.6 / pandas 2.3.3，对原机器的 numpy 2.5.5 / pandas 3.1.1 逐位一致，已在自检里验证）：用已有的分数文件和总表，整理后的脚本依次运行 `calib`、`run main`、`run sens_a`、`run sens_b`、`run sens_c`、`run sens_d`、`anchor`，把输出与原版脚本产出的结果逐文件 `cmp`：64 个 `metrics_*` / `diffs_*`、`calibration_thresholds.tsv`、`anchor_insitu.tsv`，共 **66 个文件，0 个不同**。随包的 `selfcheck/selfcheck.py`（16 项，含用整理后的 s5 当模块的 `l2b`、`l3b`、`l4`、`e1_vote`）也重新跑过，结果见第 4 节。

## 3. 没有整理的 26 个脚本，为什么

按协调者的更正（打分包的整理已做过）和你催速度，我没有继续逐个重写考卷脚本。它们是一次性跑完的分析脚本，不是交付给别人长期用的代码。下表是"现在能不能证明改完输出不变"：

| 类别 | 脚本 | 现状 |
|---|---|---|
| 本机能复现输出，**可以整理，没做** | `config.py`、`s2_classify.py`、`s3b_make_pos_table.py`、`s3_inputs_v2.py`、`s6_tables_v2.py`、`ensemble_vote_20261211/scripts/e1_vote.py`、`leak_audit_20261211/scripts/l2b_auroc.py`、`l3b_extra.py`、`l4_substring.py`、`edtools.py` | 其中前 9 个的输出已被 `selfcheck`（C1–C8）逐字节核对过，整理后可以直接用它做等价检查；`edtools.py` 是纯 Python，可对拍 |
| 需要内部数据或很重的计算，本机验证不了 | `s1_build_units.py`、`s3_isolation_v2.py`、`libload.py`、`s4_hard_public.py`、`s2_negatives_v2.py`（要 edlib，多进程 10–40 分钟）、`leak_audit_20261211/scripts/l1_sim.py`、`l2_tables.py`（被删的两列，本包不能重跑）、`l3_paper.py` | 没法在改前改后喂同一输入比对，按规则不动 |
| 各公开模型的运行包装（要别的环境和第三方仓库） | `run_apex.py`、`run_ampeppy.py`、`run_macrel.py`、`onnx_tree_eval.py`、`run_amplify.py`、`run_ampscanner.py`、`run_ampir.R`、`ampir_validate.py`、`run_stage_v2.sh`、`s4_score_v2.sh`、`env.example.sh` | 同上；其中 `onnx_tree_eval.py`、`run_*.py` 里夹着第三方代码的接口，不适合只凭读代码改 |

顺带看到、没改的重复（如果要继续整理，从这里开始）：

- `s3_isolation_v2.py` 里的编辑距离函数、3-mer 索引和"同家族"判定，与 `edtools.py` 逐字相同（`edtools.py` 自己注明是从它拷出来的），可以改成导入；
- 同行训练文件的收集清单在 `s3_isolation_v2.py`、`s4_hard_public.py`、`s2_negatives_v2.py`、`leak_audit_20261211/scripts/l1_sim.py` 里各写了一遍；
- `s2_negatives_v2.py` 文件头开头写着 "indep_val_v1"（v2 拷贝时留下的）。
