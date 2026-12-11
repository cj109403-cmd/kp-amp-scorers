# hemolysis_scorer · 变更说明（R1，2026-12-09）

**这是什么。** 已发布的 `h3_hemolysis_scorer_v1`（`h3_hemolysis_scorer_v1.zip`，sha256 `e460e899…`）加上 7 个改过的文件（5 个代码文件、`README.md`、`docs/HEMOPI2.md`）、重新生成的 `SHA256SUMS.txt`、2 个新文件（本说明、`doc_addenda/F-304.md`）；其余文件（两个模型 `.npz`、`MODEL_INFO.json`、示例等）与已发布包**逐字节相同**〔实测：逐文件比对〕。
已发布的旧包本身没有被替换，它的旧哈希继续有效。已发布 v1 的自检记录（`fresh_check_h3_hemolysis_scorer_v1.txt`，不在已发布的 zip 里）对本版不适用，所以本包没有带它；本版的验收记录不在包内。
证据标签：〔实测〕在原环境（WSL，真 torch / ESM-C / GPU）里跑过；〔读码〕只读了代码；〔推断〕我的判断，没有直接实测；〔未核对〕没验证。

**文件夹名和 README 第 1 步。** 仓库里这个包放在 `scorers/hemolysis_scorer/`（原交付包解压出来叫 `h3_hemolysis_scorer_v1_r1`，已发布的旧包叫 `h3_hemolysis_scorer`）。`README.md` 第 1 步原来写的是压缩包交付的流程（`unzip …`、`cd h3_hemolysis_scorer`），仓库副本里改成了进入本文件夹；README 的其余内容没有改动（除第 1 节表里列出的那几句）。

## 1 与已发布包有差别的文件
| 文件 | S7（只修 bug，F-ID） | R1（整理） |
|---|---|---|
| `code/score_both.py` | F-301、F-302：`compare()` 比较 `sequence`，NaN / Inf / 单边 NA 判失败；`read_hemopi2` 核对序列 | C1、C5、C7 |
| `code/score_hemopi2.py` | F-302：输出末尾加 `sequence` 列；写文件的几行搬进 `write_scores()` | C1、C3、C6 |
| `code/score_esmc_head.py` | F-305：`model/` 三个小文件的哈希登记并在加载前核对；非法 `c_term` 抛 `ValueError` | C1、C3、C4、C7 |
| `code/check_install.py` | F-305：多一行 model/ 文件核对 | C6、C7 |
| `code/h3_common.py` | F-303：`read_input` 短行报错、引号 CSV、`;` 开头的 FASTA、不闭合的引号报错 | C1、C2、C3、C7 |
| `README.md`、`docs/HEMOPI2.md` | `README.md` 改了 4 处说明（F-301、F-302、F-303、F-305），`docs/HEMOPI2.md` 改了 1 处 | — |
| `SHA256SUMS.txt` | 5 个代码文件、`README.md`、`docs/HEMOPI2.md` 的条目已更新；增加两个新文件的行（清单仍按路径排序） | — |
| `doc_addenda/F-304.md`（新） | 文字草案，不改代码 | — |
| `CHANGELOG.md`（新，原名 `R1_NOTE.md`） | 本说明 | — |

## 2 与已发布包比，行为上有什么不同（S7，需要接收者知道）
- **不兼容旧用法（有意）**：旧版 `score_hemopi2.py` 的输出（没有 `sequence` 列）不能再喂给 `--hemopi2-scores`；只缺"没用到的列"的短行表格会被拒绝；以 `"` 开头却没在同一行闭合的单元格（例如备注 `"oops`）会被拒绝（已发布包把它当普通文字读）。
- **有一类文件以前能读但读错，现在读对**：表头里有合规的带引号单元格、其中含分隔符（如 `id,sequence,"notes, free text",c_term`，TSV 同理）。已发布包把这个表头单元格拆成两列，后面的列整体错位：要么报误导性的 "sequence cell is empty"，要么**静默读错**（例如 `c_term` 被读成空即 `unknown`，本应是 `amide` / `free`，而 `c_term` 会影响分数）。**如果你以前用过表头带这种单元格的输入文件，旧包的结果可能与本版不同。**
- 已知残余：闭合引号后还跟字符的单元格（如 `"p1"x`）被读成 `p1x`，未处理。
- 〔实测〕其余有效输入下，输出（分数、列、默认值、退出码）与已发布包逐位相同。

## 3 R1 整理做了什么（不改任何数字）
只改了 `code/` 下五个 `.py` 和 `SHA256SUMS.txt`；没改任何数字、输出字节、报错文字、退出码、列、默认值、CLI 开关。C1 重复的魔法数改成常量（批大小 16、指纹阈值 0.9999、名次至少 10 条、嵌入宽度、HemoPI2 判线 0.45、长度提示范围）；C2 `read_input` 拆成 `_is_fasta / _parse_fasta / _parse_table / _check_rows`；C3 三份相同的"逐文件核哈希"循环合成 `h3_common.check_pinned_files()`；C4 `score_esmc_head`：`np.load` 用 `with`、嵌入回填一句话；C5 `score_both.main` 拆出 `parse_args / check_output_paths / build_out_rows / write_outputs`；C6 `check_install` 的 PASS / FAIL 成对三元式合成 `rec_problems()`、删重复的 `sys.path.insert`；C7 只有注释与文档字符串（语法树去掉文档字符串后逐节点相同）。

## 4 怎么知道没改数字，以及三个重要限定
- 〔实测〕等价性测试台（原环境，GPU）：已发布包（BASE）、S7 结束时的版本（REF）、R1 之后（NEW）三份完整的包跑同一批 509 个输入：REF 对 NEW **509 / 509 逐项相同**（退出码、stdout、stderr、全部输出文件），165 张分数表逐字节相同；BASE 对 NEW 的差异清单与 BASE 对 REF 完全相同（R1 没有新增任何差异）。ESM-C 的 float32 嵌入与 float64 头分数在批大小 1 / 3 / 16 / 64 下与 REF 逐位相同。5 个变异测试全部被发现。
- **限定一（最重要）：HemoPI2 的随机森林这次没有真跑。** 已发布包里的森林是 sklearn 1.3.1 序列化的，原环境是 1.9.1：森林文件能被 pickle 载入，但包的版本门拒绝别的版本，强行放行时算出的又不是概率。所以 HemoPI2 那一路在测试台里用的是**替身**（对 12 个样例回放已发布分数，其它肽给确定性伪分数）；被验证的是森林"周围"的代码，不是森林本身的输出〔未核对〕。
- 限定二：GPU 位级结果只对测试用的机器成立。关于 2.3 GB 的 `model.safetensors`：R1 测试台阶段，复核者自己的运行里只核了大小，建设者的测试台里有两个用例会完整核哈希，结果没有单独存档〔未核对〕；本版组装之后，`check_install.py` 在原环境里完整核对了这个文件的哈希并通过（验收记录（不在包内）里的 `ESM-C snapshot files match the pinned hashes` 一行〔实测〕）。
- 限定三：有效输入的输出逐位不变；只在**无效文件**上有三处错误类型 / 时机的细微差别（头文件或指纹文件若是单数组 `.npy`，异常类型变 `TypeError`；`MODEL_INFO.json` 缺 `esmc_files_bytes` 并用了 `--no-hash-check` 时直接抛 `KeyError`；指纹文件缺 `vectors` 时少做一次嵌入调用）。这些文件使用前都先核哈希，正常流程到不了。

## 5 没做的
- 7 项会改变报错文字或数字的发现（T1…T7，例如 `--hemopi2-scores` 的一格行报 `TypeError`、`assert` 当运行时检查、名次取整口径、ESM-C 分数随批大小 / 输入顺序的末位变化——200 条虚构肽名次改变 0 条，分数最大差 2.2e-5〔实测〕）：未应用。**要逐位复现，批大小和输入顺序要一样**（这句说明还没写进 README）。
- 技术版清单与证据在项目内部的审查记录里，不在本仓库内。
- 包里 `README.md` 第 9 节、`docs/verify_log.txt` 讲的是已发布版本 `h3_hemolysis_scorer_v1` 的测试记录（含"沙箱里测过 HemoPI2"），本版没有改这些文字，也不适用于本版代码；本版的验收记录不在包内。
