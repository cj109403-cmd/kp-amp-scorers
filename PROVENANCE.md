# PROVENANCE —— 本包每个文件与项目原件的关系

哈希为完整 SHA-256。"原件"指项目里冻结的评估文件夹（考卷部分）和 12-09 的 R1 打分包（`scorers/`）。**逐字节相同的拷贝不在这里逐个列**；只列改过的、新写的、没放的。

## 1. 改过的考卷文件（本机路径、个人称呼、留出测试材料名称被替换；脚本顶部加了说明块）

改动只有三类：① 本机绝对路径 → 相对路径或环境变量；② 文件顶部加用途/输入/输出说明（`PACK HEADER`）；③ 文字替换（预登记里的姓名、本机路径、留出测试材料的名称与编号）。**没有改过任何阈值、种子、折分、公式。** 唯一例外是 `s5_analysis_v2.py` 另做了可读性整理（见 `REFACTOR_REPORT.md`）。

| 文件 | 原件 sha256 | 本包 sha256 | 替换处数 |
|---|---|---|---|
| `scripts/config.py` | `784e4259dc21e49c55df2daba1ffd56b0f24fdbe9f6f81ff51be4e77af4a8f96` | `291cc1bca03f548b35da9d119c431d2ea8d3923aaf81884f816adcb213b56e84` | 6 |
| `scripts/edtools.py` | `b21f0b624624fcd83af45d8de9c3832d3eb08d8e22ae5a4832a358888af0a7ac` | `52973a7b4181df3b70effe35de72faad13f3533271558726bee9568cf952b7ef` | 0 |
| `scripts/libload.py` | `5af36d16fd4b44efa6aafe8acb2fe2ccecba8be5f156e5e25593c6b4295b1fab` | `1263a6439cb85460d2b4205f0cb3a506b2a97a86216b08c496664eec60ec8ce7` | 1 |
| `scripts/s1_build_units.py` | `47e031f737b5e812acedbab53a9fcea673ed1b51edea51d71d0e4c3f1a04a824` | `f04e9df201d6e319dbd98b797fe0e291e0fed1defc1b8b3ea17dc30bcb79ba15` | 5 |
| `scripts/s2_classify.py` | `34112b963936c0579ef2a9abaf4bd83f2e2b3066cae37622c8fb033b2861b229` | `6395409e25f1b5d3f09c87e0877bf01eebc72f12aac52577ec882f1a4811568c` | 1 |
| `scripts/s3_isolation_v2.py` | `447f8ece609661227502da9ee5c281ee862712f6ee66e904538afffca05e37c5` | `3aa8ba8f4d55638a3bb9517dddc3bea20158bda8b937a3963bd3008b241af7a0` | 4 |
| `scripts/s4_hard_public.py` | `38fd72eaf7e233e8ae5c23a463f55fac6fe9756c5766737aae857d986e785ec6` | `dd25a4b2ffda74cdce162ae48ea12d0bbc754ba071652874ca334793a3c5eae8` | 2 |
| `scripts/s2_negatives_v2.py` | `561f6bf899012420790000049304ca3ad26d1ed72f29a7340d8f759cb22cd681` | `fbf2051d4d911cceb00f1d37511814b70ccd5658462bc6cb54edbfda54ed4faa` | 0 |
| `scripts/s3_inputs_v2.py` | `6290078ee291165e9c6ad30275824d979f7b6b52b73430b4daaf7800358f8db5` | `1656036311a578ea6ece0239ae44ef84706eae826f0846c23a3ff4504cbd50b5` | 0 |
| `scripts/s5_analysis_v2.py` （另做可读性整理） | `7257f5eb62d078f5ea4a6336645c1c03311c39631de56848799ba812e3cfccd6` | `85e8b30152269b9eb633d3c877c6682552cabc4178563601771dbdd85e3a4ca4` | 1 |
| `scripts/s6_tables_v2.py` | `248af627d3d763bdc6f81c2de28be84ffe56a055acbee78bd9cba6d9568e11fa` | `cf9d6c5f02596739e55452841c564ddb9bad0a0214e7bb702b6f5a7d6f6c723c` | 1 |
| `scripts/run_stage_v2.sh` | `ee2a1b130638b0314b151e4900bf60b4292702cb7cf20b0a71dca3d7eb926595` | `1f70c617af431dab5ad970b52cc584486251ac3cd04a6b1ae165866c5c8fe5d3` | 4 |
| `scripts/s4_score_v2.sh` | `627594cf9235f538e57ad4e6b9e442c5fc93d0a6f82467e22795c5be363a0b4c` | `6cfa74c5e5aea53332562d30d88f95bb95f8b437d932516dfd161245504aa962` | 5 |
| `scripts/run_apex.py` | `f682bef62807a4efde0f34438fe1c07c59d4706c65ffb5803e9c46c601b11071` | `7fc1a381c11007b8439ccba06f23fdb4073d82b2c694b36c95d8f10b977d6af5` | 3 |
| `scripts/run_ampeppy.py` | `72c25cd62adcdbf844a8d2e0554efefccfa6b102263389659b1b25ac97a83c66` | `c50d51ae2e160165a06fc1cd29ad2c23d189f7267d73ebd9aa0913ec89a4e98d` | 3 |
| `scripts/run_macrel.py` | `aa68a821e88e53550e015eb61052f93f5ce55ff0f6229c78fb3cd1115857c930` | `c73114d37b076de87187ac8e48b1335dc161ac0d86fe7c1bf882701fecf9b5d6` | 3 |
| `scripts/onnx_tree_eval.py` | `76651a37acac5321c3d3643979cf1276038461609d0b2c40033839eb7a7c1ef9` | `3e26790c9066cf18a8105256448e6a9be514ff28bb57d95ecc635e2e5a2f5393` | 0 |
| `scripts/run_amplify.py` | `558b25c51323ae62f764199f21bc39761f033493886a49a845d56ceb416b137b` | `6a1eb63df5a59ec2f907b1040f868fce38afc18332664392abead6ad548dcc9f` | 1 |
| `scripts/run_ampscanner.py` | `86c1f4b11df75b6f8efbdf2538adca5778eefeded10c22d603b59f34479b6680` | `7e919b94f0756a96974df54b4ccf188072d99cff519afa39d762a75836d88950` | 1 |
| `scripts/run_ampir.R` | `64a01d63b747de659d73115899172f1386744bbbb02cae21058e29a0ef220e82` | `2db7156e7dd15b333e4c2b271f5811385a037aa0ff356833db265949b04047a9` | 0 |
| `scripts/ampir_validate.py` | `6895bf992ce085f13eae1b9b6ca386615937d4d22e3664dc8029e724636bd54a` | `c5eb3b594b6296e8db2de1c554d85fe80675ddd19e7c3a66274f18d029c9f2a2` | 2 |
| `leak_audit_20261211/scripts/l1_sim.py` | `ee915a4a182e4be8c571ba7285974b411b81a0562ce8abc0fa9d1249bbd6e7d1` | `246175cbff82181bb706619c4c20bd5af5060a48333608d886f99df9d790b3c3` | 2 |
| `leak_audit_20261211/scripts/l2_tables.py` | `937b1ae0097115c06107f35b8f5df22189e914ca3bf7924da643d0b573303618` | `09d772c8ab9bd19e71f71ed687f81c845a925f67c72e9f23649129105c0537e5` | 2 |
| `leak_audit_20261211/scripts/l2b_auroc.py` | `6d05f8e78d2142ae9c229ef15416daa889861af0a52d7691c1877ddeefac0c75` | `df088c3f57e8c07cef8f7a6f0ec9c8d9a556eac7150a4259309ac66b616b5363` | 1 |
| `leak_audit_20261211/scripts/l3b_extra.py` | `d34b0916dbc6be74d89df63f45782c9c743985ef9dcbc0d788a811b0f2231c46` | `b32faf50841f9d6b3ffc450dc48f3dfc9bd53e6403a3ccc41743a178dd80fb42` | 1 |
| `leak_audit_20261211/scripts/l4_substring.py` | `b484d598be8f6c31c04669acb64b01a5c242925b934637282e968db170d8ffdd` | `d0e354c9560952629e32f71087b81a85116e9ebdc07c03326b96282ea7152301` | 1 |
| `leak_audit_20261211/scripts/l3_paper.py` | `cc7e937295af01c4b511711508b547b3f8403731fe279c21c446c05b803ddb3e` | `32fc5bfa2ae2f0aeedf38c75437f54f7dc85755f257674684d161a03911a4511` | 2 |
| `ensemble_vote_20261211/scripts/e1_vote.py` | `bb4ce6463256050597fa78eb05cafb639de3437a9d52f3186ae508868f624845` | `8f6cd7fa8870e9dca92354274615dd7831f94ed84f00898fd2cba7a44c112798` | 1 |
| `docs/PREREG_indepval_v2.md` | `35040d710bd9c81826ec7a1b101cb9c35afa63262fc980243faf7656735a01a5` | `40045215d0d509dd3656f17523235dd497eedb69638ba35c787e939c0cc9c00a` | 4 |
| `ensemble_vote_20261211/PREREG_ensemble_vote.md` | `033cfc26d8df40c6630aeb43aded1042e068d8e24c553ba41608c6eca89ecb83` | `0b7f1a800e6ec9ecde7819b96933d58eef7552d180cda71ad8a97940b1b8404f` | 1 |
| `out/neg/library_sources.tsv` | `e192fa1102dbb2da12f8fa6cbf4fcc079cdd858636e0721f4b27192c53dcb6a5` | `194be4698add66b5375aedbb3abc1331261b843deba6d35760500d1f4cd1f762` | 72 |
| `out/scores/e1_all.tsv.meta.json` | `35ed79508c57827b2491988446898b9c0930f0d12baed53b1835b0cb867a0341` | `01d143c0eea0af8909b0c56fbf56a8a6ae837acd84ec058b610d77a5b1969ea5` | 1 |
| `leak_audit_20261211/out/sim_ampeppy_easy.tsv` | `60050fd93ac1e8a210ce910155199feac63d4c749adb543e7bda782aae02db4b` | `d6df45c4062c344cd967a223aed909792bc9e992f7d85fb679f05ebd2cf60602` | 1260 |
| `leak_audit_20261211/out/sim_ampeppy_lit.tsv` | `bf5fe3cc69099727527353acaa1726db143ffd15a4f72c4783021ea6969c8231` | `d647961d7dd99be68031b029daac73c6aca7fad6531fbd79abc3b063598f0a15` | 679 |
| `leak_audit_20261211/out/sim_amplify_easy.tsv` | `87b5e9fda586ca6466b493cd4b0773b7bd810e464a494ab232923d0549769c39` | `a6a42ce3888de13709195e6685ee6cad099dadc9f92f85dbc74d8593bb8cd67d` | 1260 |
| `leak_audit_20261211/out/sim_amplify_lit.tsv` | `d199a19e1c58756dfcb2a4ce1c30962b5fae3f742d2fb7afc135429df382073f` | `f0d572d5d4828f30bd1c79d99525aff06728b7fe11dfe3a4efa86f7bd9faa5d2` | 679 |
| `leak_audit_20261211/out/sim_ampscanner_easy.tsv` | `817141268ad765d63cc58d74ac9cdaa427c98ca454460ab01a605a997db0b67f` | `8ae68b574325ced9c2a981c46847533268a56cab654655448f6648dd7b0f7572` | 1260 |
| `leak_audit_20261211/out/sim_ampscanner_lit.tsv` | `cd6eb612a1f574055d7842757a0b76e3c306f4a7571be4d16d93fafb26a642f7` | `8c5d3d8f6792277ff9f6bec55bec9daf486b243e817f594c748a3cdcb2e26277` | 679 |
| `leak_audit_20261211/out/sim_e1_chg.tsv` | `57ae7ece0dad5ee546a850b495596f432a8a19260af4eb79e28bee1f05701bad` | `7dcbb63c880ba70856fb5ec3dc5ff8d55a14ca4aedf4755be52f65446b831fe2` | 1260 |
| `leak_audit_20261211/out/sim_e1_easy.tsv` | `d2720ae8712ef870dad80a1c97e8642dd5b6cf85feee4ef53d48493f3ce8eb67` | `7693179c77b8bdc7cdf0c95f8ab74128c1bb2076c021e9c06315fdc0e5d81d66` | 1260 |
| `leak_audit_20261211/out/sim_e1_lit.tsv` | `8ad3d5f5cd95cc6cdf7c602de32f039ecadd1475b66273525acdecd7091e87ea` | `24058119911cf2d34b6827f59b87168d308cf7abd330b2c02e649b0091bd7008` | 679 |

数据文件的处理（内容被改或没放）：

- `leak_audit_20261211/out/sim_ampeppy_easy.tsv`：rows of query group H2_X removed (0 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_ampeppy_lit.tsv`：rows of query group H2_X removed (150 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_amplify_easy.tsv`：rows of query group H2_X removed (0 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_amplify_lit.tsv`：rows of query group H2_X removed (150 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_ampscanner_easy.tsv`：rows of query group H2_X removed (0 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_ampscanner_lit.tsv`：rows of query group H2_X removed (150 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_e1_chg.tsv`：rows of query group H2_X removed (0 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_e1_easy.tsv`：rows of query group H2_X removed (0 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `leak_audit_20261211/out/sim_e1_lit.tsv`：rows of query group H2_X removed (150 rows; they were public-library sequences removed from the exam because they match the E1 training table)
- `out/neg/hard_public_candidates.tsv`：not shipped (793 candidate rows, 567 of them match the E1 training table); the 217 kept rows are in hard_public_H2.tsv
- `leak_audit_20261211/LEAK_TABLES.md`：duplicate of leak_audit_20261211/out/LEAK_TABLES.md (byte-identical) not shipped twice
- `docs/*.sha256, *SHA256SUMS*.txt of the original run`：moved into docs/original_hashes/ and renamed (content unchanged)
- `out/neg/library_sources.tsv`、`out/scores/e1_all.tsv.meta.json`：上表已列；只把本机路径换成相对说明。

## 2. 本包新写的文件（原件里没有）

- `README.md`、`PROVENANCE.md`、`REFACTOR_REPORT.md`、`SHA256SUMS.txt`、`requirements.txt`、`requirements-dataprep.txt`、`.gitignore`、`.gitattributes`
- `docs/HOW_TO_GET_DATA.md`、`docs/ENVIRONMENTS.md`、`docs/original_hashes/README.md`
- `scripts/s3b_make_pos_table.py`：原来的 `pos_table.tsv` 是一次性命令生成、没存脚本；这个脚本事后补的，输出与原表逐字节相同（已核对）
- `scripts/env.example.sh`、`selfcheck/selfcheck.py`、`selfcheck/selfcheck.sh`、`tools/scan_pack.py`、`scorers/README.md`

## 3. 原样拷贝但改了名字的文件

原运行里的各份哈希清单（`*.sha256`、`*SHA256SUMS*.txt`）放进 `docs/original_hashes/`，内容没变，只改文件名（见该文件夹的 README）。

## 4. 没放进来的（原因见 README 第 3 节）

E1 权重和训练表、ESM-C 权重、原始公共数据库、第三方模型的代码和权重、项目内部的文献提取表和参考序列表、运行日志、一张 GRAMPA 候选表（793 行，其中 567 行与 E1 训练表重合）、任何留出的测试材料。

## 5. `scorers/`（三个打分包）

来源：#1 是 12-11 的 R2 包（`amp_classifier/`，整个包原样放入，不含它自己的 `.git` 历史），#2、#3 是 12-09 的 R1 包。放入 117 个文件（含 #2、#3 的 13 个单元测试）：**107 个与原件逐字节相同**（`.py` 共 66 个，其中 3 个改过），10 个改过，下表逐个列出。#2、#3 每个包的 `SHA256SUMS.txt` 改名为 `SHA256SUMS.full_package.txt`（它列的是完整包的文件）；#1 的 R2 包自带的 `SHA256SUMS.txt` 没动。

| 包 / 文件 | 原件 sha256 | 本包 sha256 | 改了什么 |
|---|---|---|---|
| `kp_mic_ranker/CHANGELOG.md` | `c6900236573ee7eb112ce131d47648561987e2241577ed5219560d8aaaba1804` | `88844293bada4d9bc63b7a4114d9cdc36a64956eb19412cdabbc2de4c2e8179d` | 原名 `R1_NOTE.md`；标题、文件夹名一段、两处“交付文件夹/审查工作区”的说法改写 |
| `kp_mic_ranker/README.md` | `f05869fff2c41ccb08dea42e990ad663a89df00e5db048fa2519630f58970c2e` | `4f7c9b929119107d6a3124e1acb0d02e312715d15b16525547e9fd749326990e` | 开头加一段“仓库里的副本”说明（模型文件没放、清单文件名、文件夹名） |
| `kp_mic_ranker/SHA256SUMS.full_package.txt` | `c073bcfe694497afa9f93e4768f188e259105f48424dae14ce58b67526e19e94` | `a006991d76de58f5630b5194d7dfdb41bfb58a308be783efdfc812b4471e0ac7` | 原件的 `SHA256SUMS.txt` 改名；放进来的改过的文本文件的行更新为本仓库版本，`R1_NOTE.md` 一行改成 `CHANGELOG.md`，其余行是原件哈希 |
| `hemolysis_scorer/CHANGELOG.md` | `613ef73003a28ead9db961ebc3726249f1d1f4ca32e8278e80757a6a7f7dba9b` | `d6a5715a0daa62ed7d5c6ec1cf17b42c826da1827b3369bc46a294af0252daaf` | 原名 `R1_NOTE.md`；标题、文件夹名一段、“交付文件夹/审查工作区/工作副本目录名”的说法改写 |
| `hemolysis_scorer/README.md` | `cd3af9c7d23d563722e07a61b4a565cb8f693ab83e994c729aeeef39a762ae72` | `e40336f71447a20b4afb7b574554a9949dd02dfada35d30c00b7bf7785cce0ea` | 涉及最终留出测试的措辞改成中性说法；开头加“仓库里的副本”说明；第 1 步（unzip）改成进入本文件夹 |
| `hemolysis_scorer/SHA256SUMS.full_package.txt` | `94ada0432be1b548c500724414e9183ce78c59843c0448971e67230869383204` | `99213aca0aa9216b8e7498ae29083bea3231b915bf8a1b17ba90d883c703772d` | 同 `kp_mic_ranker` 那一行 |
| `hemolysis_scorer/docs/VALIDATION_SUMMARY.md` | `a49b6bde4ba343505804e16ebbfcb08bcd711449c7f55b80bd8adb70768b10fb` | `7cf8a5961590a12dc4d1179920dd00ffd5b46a8501736f56a5bd71739f2a47e0` | 涉及最终留出测试的措辞改成中性说法 |
| `tests_reference/kp_mic_ranker/_support.py` | `a7f0491c19a9498eb59afca942f7b96bc11adef5a275d6f407e5882133f03ab9` | `d656a467689d71517780ff870e9d880d36be3baffea1f4ae124f85a02b0fe5e2` | 写死的本机路径改成环境变量默认值 |
| `tests_reference/hemolysis_scorer/test_f303_read_input.py` | `d3af1bbaab250ef0008d3ba2ada429e3d97074169e6d81de3129d2b2d95fdda3` | `3bd08e71ea8d5e99d2b39b78d704da4e1395405c7d3125b2725a2dd5a40e6ca1` | 两处注释里的称呼改成"项目负责人" |
| `tests_reference/hemolysis_scorer/test_f305_head.py` | `edf904704adb5465a79d40ba74383b6603564dc531111b2d21c1b8aeaab15966` | `7a29a8759a2f089df3b5ace865293de09287a94a9b911344ac8c8ffbb5d7e06b` | 写死的本机路径改成环境变量 H3_REVIEW_MODEL |

文件夹改名（只改名，`.py` 内容不变）：`mic_predictor_r1` → `scorers/kp_mic_ranker`，`h3_hemolysis_scorer_v1_r1` → `scorers/hemolysis_scorer`，`tests_reference/mic` → `tests_reference/kp_mic_ranker`，`tests_reference/h3pack` → `tests_reference/hemolysis_scorer`，两个包里的 `R1_NOTE.md` → `CHANGELOG.md`（上表里的 `原件 sha256` 是改名前那个文件的）。

**没放**的包内文件（权重、数据表、缓存、内部草案、原始运行记录）见 `scorers/README.md` 的表；它们的哈希大多在各包的 `SHA256SUMS.full_package.txt` 里。
