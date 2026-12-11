# ESM-C 600M 权重：出处和哈希

包里没有 ESM-C 权重（2.3 GB；再分发许可没有核对）。需要自己下载，并放成一个文件夹，传给 `--esmc-dir`。

- 来源：Hugging Face `biohub/ESMC-600M`，固定版本（commit）`5e366569e675ad5ae3512f66bf0b53ffe80ee83e`。
- 该仓库的访问条件和模型许可：**没有核对**，下载页面上的条款请自行确认。由这份权重派生的东西（本包里的线性头和 `esmc_fingerprint.npz` 里的参考向量）是否受同样条款约束，也没有核对；对外使用或商用之前请先核对。
- 需要的 5 个文件（`code/score_esmc_head.py` 和 `check_install.py` 会逐个核对 SHA-256；同样的值也在 `model/MODEL_INFO.json`）：

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `config.json` | 1,114 | `2494562385804f86db4ba04cba57e4453b1c080ce9eb758443df67ee852bfd31` |
| `model.safetensors` | 2,300,201,352 | `526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce` |
| `special_tokens_map.json` | 171 | `0b7245ec86c8c3aeaf61523ba70dfa79be137e6283f127bd651adc30b4f15c74` |
| `tokenizer.json` | 2,879 | `8d3447b278176e65fb3ef0224472927bf5fee3be46ea2bd77fad0111423cee1f` |
| `tokenizer_config.json` | 327 | `dd886af5f7a21ee11455a243e57e421bcd0289dfd15a2d2df4f5135986766a12` |

## 下载方式

下面的方法是 Hugging Face 的标准做法，**这次打包时没有重新下载运行过**；项目里用的是同一个版本的文件，上面的哈希是对那份文件算的（审查时从 Hugging Face 的接口核对过：该版本的仓库公开、文件大小一致、`model.safetensors` 的哈希一致；没有下载）。

```bash
esmcenv/bin/python -m pip install huggingface_hub        # 环境 A 里通常已经有（Windows：esmcenv\Scripts\python.exe）
esmcenv/bin/python -c "from huggingface_hub import snapshot_download as d; d('biohub/ESMC-600M', revision='5e366569e675ad5ae3512f66bf0b53ffe80ee83e', local_dir='ESMC-600M')"
```

之后 `--esmc-dir ESMC-600M`。如果下载下来的文件夹里还有别的文件，没有关系，脚本只读上面 5 个。

## 怎么加载（与训练时相同）

- 库：`esm` 3.4.1.post1（EvolutionaryScale 的 `esm` 包），`from esm.models.esmc import EsmcModel`，`EsmcModel.from_pretrained(<文件夹>, dtype=float32, attn_implementation="sdpa", local_files_only=True)`；分词用 `tokenizers` 读 `tokenizer.json`。
- 向量 = `hidden_states[34]` 在残基位置（去掉 `<cls>`、`<eos>`）上的均值，1152 维；fp32，不用 autocast，关闭 TF32。
- 离线：脚本默认设了 `HF_HUB_OFFLINE=1` 等环境变量，不联网。
- 每次运行先对 3 条固定的合成肽算向量，和 `model/esmc_fingerprint.npz` 里的参考向量比余弦；低于 0.9999 就停（库或权重不对）。参考向量在 RTX 5090 + torch 2.11.0+cu130 上生成；同一台机器上 GPU 和 CPU 的余弦都不低于 0.9999999999999（见 `verify_log.txt`）。
- 其他 ESM-C 实现（比如官方 `ESMC.from_pretrained("esmc_600m")`）没有测过，不能直接换。
