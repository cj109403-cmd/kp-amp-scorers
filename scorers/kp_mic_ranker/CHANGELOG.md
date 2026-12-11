# kp_mic_ranker · 变更说明（R1，2026-12-09）

**这是什么。** 已发布的 `mic_predictor`（`mic_predictor.zip`，sha256 `93d012b8…`）加上 21 个改过的文件和本说明；`.npz` 权重、`cache/`、`data/`、`light_model.npz` 以及未列出的文件都与已发布包**逐字节相同**〔实测：逐文件比对〕。
已发布的旧包本身没有被替换，它的旧哈希继续有效。证据标签：〔实测〕在原环境（WSL，线程数 2）里跑过；〔读码〕只读了代码；〔推断〕我的判断，没有直接实测；〔未核对〕没验证。

**文件夹名。** 仓库里这个包放在 `scorers/kp_mic_ranker/`（原交付包解压出来叫 `mic_predictor_r1`，已发布的旧包叫 `mic_predictor`）。`README.md` 里没有写死文件夹名，自检命令都在包的根目录（有 `SHA256SUMS.txt` 的那一层）下运行。

## 1 重要：这个包会拒绝"被改过的自己"
自 S7 的 F-207 起，预测入口出分前会按 `SHA256SUMS.txt` 核对它要用的文件（入口、`peptide_features.py`、`synth_qc.py`、`offline_encoders.py`、`model/model.py`、`light_model.npz`、`cache/residues.npz`，以及 `model.py` 里 `MODEL_SHA256` 列出的文件）。**以后改这些文件中的任何一个，必须同步更新 `SHA256SUMS.txt` 与 `model.py` 的 `MODEL_SHA256`**，否则入口会拒绝运行。`code/verify_package.py` 要求包里的文件与 `SHA256SUMS.txt` 一一对应（不多不少），所以本说明 `R1_NOTE.md` 也登记在清单里。

## 2 与已发布包有差别的文件（21 个 + `SHA256SUMS.txt`）
"S7"= 先前只修 bug 的一轮（F-ID，见第 3 节）；"R1"= 本轮整理（第 4 节）。
| 文件 | S7 | R1 |
|---|---|---|
| `code/peptide_features.py` | F-203 | R1-10（仅 docstring） |
| `code/predict_new_peptides.py` | F-203、F-206、F-207 | R1-01、R1-03 |
| `code/offline_encoders.py` | — | R1-08 |
| `code/replay_check.py` | F-210 | R1-04、R1-05、R1-10 |
| `code/replay_math.py` | F-210 | R1-10 |
| `code/refit_fivefold.py` | F-210 | R1-05 |
| `code/fit_light_model.py`、`code/verify_package.py`、`checks/verify_predictor.py`、`model/verify_deployment.py` | — | R1-10（仅 docstring） |
| `code/training/export.py` | — | R1-09、R1-10 |
| `code/training/family_bias.py`、`code/training/kernels.py` | F-210 | R1-10 |
| `code/training/mean_layers.py`、`code/training/mean_training.py` | — | R1-10 |
| `model/model.py` | F-203、F-204、F-207 | R1-06、R1-07（`MODEL_SHA256` 三个值） |
| `model/mean_ranker.py`、`model/family_corrector.py`、`model/calibration.py` | — | R1-07 |
| `docs/how_to_predict.md` | F-203、F-206、F-207 | — |
| `model/README.md` | F-203、F-204、F-207 | — |
| `SHA256SUMS.txt` | 上面各文件的条目已更新 | 同左，另加 `CHANGELOG.md`（原名 `R1_NOTE.md`）一行 |
| `CHANGELOG.md`（新，原名 `R1_NOTE.md`） | — | 本说明 |

## 3 S7（与已发布包比，行为上有什么不同）
- F-203：命令行输出表**末尾追加 3 列** `raw_rank_score`、`raw_threshold_score`、`beyond_reference`（原有各列的数值不变）；返回字典多 3 个键；非有限数输入报错；light 模式向 stderr 提示。
- F-204：`score_many(..., row_keys=None)` 可选的逐块行标识核对。
- F-206：输入表有重复表头 / 重复 ID 时报错。
- F-207：出分前核对运行路径文件（见第 1 节）。
- F-210：重放 / 重拟合路径上共 8 处 `assert` 改成显式 `raise`（`python -O` 下不再被跳过）。
- 〔实测〕有效输入下，原有列的分数与已发布包逐字节相同（等价性测试台，见第 5 节）。读你自己的下游脚本时注意：输出表比以前多 3 列。

## 4 R1 整理做了什么（不改任何数字）
R1-01 重复 id 检查改为 O(n)（报错文字与顺序不变）；R1-03 `main()` 拆成 `featurize / score_rows / check_scores / write_table`，输出列与 `.12g` 起常量名；R1-04 `replay_check.py` 用 `hashlib.file_digest`、别名 `math` 改 `replay_math`；R1-05 预算并列键合成 `budget_ties`、删无用 import；R1-06 `model.py` 窗口 / 维度 / 参考集大小 / 并列容差起常量名；R1-07 三个模型文件魔数起常量名、补 docstring；R1-08 `offline_encoders._unpad` 合并两处重复、`EMBEDDING_DIMS`；R1-09 `export.py` 两个布尔掩码只算一次；R1-10 12 个文件只补 docstring（语法树除 docstring 外不变）。
**R1-02 已撤回**：`code/synth_qc.py` 的旧哈希登记在 `model/legacy/bundle_manifest.json`，旧评分器会核对；改它就得改记录文件，收益只是常量起名。所以 `synth_qc.py` 与已发布包逐字节相同。

## 5 怎么知道没改数字
- 〔实测〕等价性测试台（原环境，线程 2）：327 个用例，S7 结束时的版本（REF）对 R1 之后的版本（NEW）逐字节相同（stdout、写出的文件、退出码；个别报错用例的 Traceback 里"第几行"因代码移动而不同，异常类型和文字相同）。原有测试 68 条 + 新增 16 条全过。
- 〔实测〕哈希记录检查：被改文件的旧哈希在整个包里搜一遍，没有残留（旧评分器 / 复现记录核对的文件都没有被改）。
- 〔实测〕本包组装之后，另有一次验收运行（`code/verify_package.py` 与包自带示例，原环境）；记录不在包内。

## 6 没做的、已知的限制
- **会改数字的一项**：TD-1——light 模式算 `rank_score`（"这个分数在 186 个参考点里排第几"）时，打平按精确相等判断；cache / full 模式是"差在 1e-10 以内算打平"。只有分数离某个参考点不到 1e-10 才不同，一旦不同变 0.0027；5000 个虚构肽里离参考点最近的是 2e-07，所以 0 行变〔实测〕。未应用，待项目决定。
- **线程数**：运算库（BLAS）线程数不固定时，加法顺序不同。verify / refit 脚本打印的"最大差"在小数点后第 16 位变，训练拟合那个小探针的 float32 权重差到千分之几；预测命令行输出在已测用例里没变〔实测〕。所以"逐位相同"只对"原环境 + 线程数 2"成立。
- **只影响错误用法的几项**（TD-2、3、5、7）和 **TD-4**（`refit_fivefold.py` 里一份与 `describe` 重复的特征构造，因为 `np.log` 与 `math.log` 是否逐位相同取决于平台，决定不合并）：未应用。
- 技术版清单与证据在项目内部的审查记录里，不在本仓库内。
- 包里 `README.md`、`docs/` 里写的"测过什么"，记录的是已发布版本（`mic_predictor`）当时的核对；本版没有改这些文字（`docs/how_to_predict.md`、`model/README.md` 除外，见第 2 节）。本版的验收记录不在包内。
