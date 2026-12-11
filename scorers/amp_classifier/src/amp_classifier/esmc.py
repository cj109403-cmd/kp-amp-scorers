"""The torch part: ESM-C 600M encoder, LoRA adapters, and the two scorers built on them.

Copied from the project's training and scoring code, with hard-coded paths and config lookups
replaced by arguments. The scores depend on every detail here (bf16 autocast and encoder, fp32 LoRA
tensors, mean pooling, checkpoint key names, batch order). Do not "tidy up" the numerical code without
re-running the byte-for-byte comparison with the reference outputs.

Needs torch (CUDA), esm (``esm.models.esmc``) and peft.
"""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from amp_classifier.batching import check_batch_size, order_index

DIM = 1152  # hidden size of ESM-C 600M
N_BLOCKS = 36  # transformer blocks of ESM-C 600M
BLOCK = 3  # the BMF features are read from the output of transformer block 3
BLOCK_PREFIX = "esmc.transformer.blocks."
SEED = 2026  # fixes the random initial values of the adapters; a restored checkpoint overwrites them


def seed_all(seed: int) -> None:
    """Seed python, numpy and torch (and the CUDA generators once CUDA is initialised)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def _block_names(module_names) -> list[str]:
    """The names that are transformer blocks (``<prefix><index>``, not their sub-modules)."""
    return [n for n in module_names if n.startswith(BLOCK_PREFIX) and n.count(".") == 3]


class SequenceModel(nn.Module):
    """Frozen bf16 ESM-C encoder and a linear head on the mean-pooled residue states.

    The head is zero-initialised; `LoraScorer` restores it from a checkpoint.
    """

    def __init__(self, esmc_dir, dtype=torch.bfloat16):
        super().__init__()
        from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer

        torch.set_float32_matmul_precision("highest")
        self.base = EsmcForMaskedLM.from_pretrained(
            str(esmc_dir), local_files_only=True, device="cuda", dtype=dtype
        ).eval()
        self.base.requires_grad_(False)
        self.tok = EsmcTokenizer()
        self.head = nn.Linear(DIM, 1, device="cuda", dtype=torch.float32)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def tokens(self, seqs):
        """Token ids, attention mask and residue counts on the GPU.

        Raises:
            ValueError: unless every row has exactly ``len(seq) + 2`` tokens (BOS and EOS); the
                pooling below relies on that layout.
        """
        enc = self.tok(list(seqs), return_tensors="pt", padding=True)
        ids, mask = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
        lengths = torch.tensor([len(s) for s in seqs], device="cuda")
        if not torch.equal(mask.sum(1), lengths + 2):
            raise ValueError("token count mismatch")
        return ids, mask, lengths

    def hidden(self, ids, mask):
        """Last hidden states ``[n, tokens, 1152]`` of the encoder (bf16 autocast)."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.base(input_ids=ids, attention_mask=mask).last_hidden_state

    def pooled(self, seqs):
        """Mean of the last hidden states over residues 1..L (BOS, EOS and padding excluded), float32 ``[n, 1152]``."""
        ids, mask, lengths = self.tokens(seqs)
        hidden = self.hidden(ids, mask).float()
        position = torch.arange(hidden.size(1), device=hidden.device)[None, :]
        residues = (position >= 1) & (position <= lengths[:, None])
        return hidden.masked_fill(~residues[:, :, None], 0).sum(1) / lengths[:, None]

    def forward(self, seqs):
        """Head output (the logit) ``[n]`` for a list of sequences."""
        return self.head(self.pooled(seqs)).flatten()


class QKVLoRA(nn.Module):
    """LoRA around ESM-C's fused LayerNorm + QKV projection.

    That layer is not an ``nn.Linear``, so PEFT cannot wrap it.
    """

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        d_out, d_in = base.weight.shape
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, d_in, dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        """Fused LayerNorm + QKV projection plus the low-rank update."""
        b = self.base
        xn = F.layer_norm(x, (b.d_in,), b.layer_norm_weight, b.layer_norm_bias, b.eps)
        out = F.linear(xn, b.weight)
        return out + F.linear(F.linear(self.drop(xn), self.lora_A), self.lora_B) * self.scale


class LoraSequenceModel(SequenceModel):
    """`SequenceModel` with LoRA adapters on the attention of every block."""

    def attach(self, r, alpha, dropout):
        """Add the adapters and make exactly them trainable (float32).

        PEFT wraps ``out_proj``; `QKVLoRA` wraps the fused ``layernorm_qkv``.

        Raises:
            ValueError: if the encoder does not have the expected layout.
        """
        from peft import LoraConfig, inject_adapter_in_model

        modules = dict(self.base.named_modules())
        linears = {n: m for n, m in modules.items() if isinstance(m, nn.Linear)}
        qkvs = {
            n: m
            for n, m in modules.items()
            if type(m).__name__ == "EsmcLayerNormLinear" and n.endswith(".attn.layernorm_qkv")
        }
        out_projs = sorted(n for n in linears if n.endswith(".attn.out_proj"))
        n_blocks = len(_block_names(modules))
        if not (len(out_projs) == n_blocks == len(qkvs) and n_blocks > 0):
            raise ValueError(
                f"attention targets not found: out_proj {len(out_projs)}, layernorm_qkv {len(qkvs)}, blocks {n_blocks}"
            )
        for name, module in qkvs.items():
            if tuple(module.weight.shape) != (3 * module.d_in, module.d_in):
                raise ValueError("layernorm_qkv weight shape is not (3d, d): " + name)
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=out_projs, bias="none")
        inject_adapter_in_model(config, self.base)
        for name, module in qkvs.items():
            parent_name, attr = name.rsplit(".", 1)
            setattr(self.base.get_submodule(parent_name), attr, QKVLoRA(module, r, alpha, dropout))
        for name, p in self.base.named_parameters():
            if p.requires_grad:
                if "lora_" not in name:
                    raise ValueError("unfrozen base parameter " + name)
                p.data = p.data.float()


def restore(model: nn.Module, path) -> None:
    """Copy an adapter checkpoint into the trainable tensors of ``model``.

    Raises:
        ValueError: unless the checkpoint holds exactly those tensors.
    """
    weights = torch.load(path, map_location="cpu", weights_only=True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError("adapter key mismatch")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])


@torch.no_grad()
def predict(model, values, micro):
    """Model outputs (float32 ``[n]``) for the array of sequences ``values``, in batches of ``micro``."""
    model.eval()
    batches = (values[i : i + micro].tolist() for i in range(0, len(values), micro))
    return np.concatenate([model(batch).float().cpu().numpy() for batch in batches])


class Embedder:
    """ESM-C 600M block-3 mean-pooled features (plain encoder, no adapters), float32 ``[n, 1152]``.

    bf16 encoder, float32 pooling, mean over residues 1..L with BOS, EOS and padding excluded.
    """

    def __init__(self, esmc_dir):
        seed_all(SEED)
        self.model = SequenceModel(esmc_dir, torch.bfloat16)
        self.model.eval()
        block_names = _block_names(name for name, _ in self.model.base.named_modules())
        names = sorted(block_names, key=lambda s: int(s.split(".")[-1]))
        if len(names) != N_BLOCKS:
            raise RuntimeError(f"found {len(names)} transformer blocks (expected {N_BLOCKS})")
        self.store, self.fired = {}, [0]

        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple | list) else output
            self.store[BLOCK] = h.detach()
            self.fired[0] += 1

        self.hook_handle = self.model.base.get_submodule(names[BLOCK]).register_forward_hook(hook)

    def _embed_batch(self, batch):
        lengths = [len(s) for s in batch]
        self.store.clear()
        self.fired[0] = 0
        self.model.pooled(batch)
        if self.fired[0] != 1:  # the hook must see exactly one forward pass of block 3
            raise RuntimeError(f"the encoder ran {self.fired[0]} times for one batch (expected 1)")
        h = self.store[BLOCK].float()
        position = torch.arange(h.shape[1], device=h.device)[None, :]
        n_residues = torch.tensor(lengths, device=h.device)[:, None]
        residues = ((position >= 1) & (position <= n_residues))[..., None]
        return ((h * residues).sum(1) / n_residues).cpu().numpy()

    def embed(self, seqs, order="sorted", batch=32):
        """Features for ``seqs`` (in their order), fed in groups of ``batch`` in the order given by ``order``.

        The values depend slightly (bf16) on which sequences share a batch.

        Raises:
            ValueError: if ``batch`` is less than 1.
            RuntimeError: on non-finite values.
        """
        check_batch_size(batch)
        seqs = list(seqs)
        index = order_index(seqs, order)
        out = np.empty((len(seqs), DIM), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(seqs), batch):
                rows = index[start : start + batch]
                out[rows] = self._embed_batch([seqs[i] for i in rows])
        if not np.isfinite(out).all():
            raise RuntimeError("non-finite features")
        return out

    def close(self):
        """Release the encoder (hook removed, weights dropped) so the LoRA model can use its GPU memory.

        `embed` cannot be called afterwards.
        """
        self.hook_handle.remove()
        self.store.clear()
        self.model = None


class LoraScorer:
    """ESM-C 600M + LoRA adapters (qkv and out_proj of all 36 blocks) + linear head.

    The trainable tensors are restored from one checkpoint at a time.
    """

    def __init__(self, esmc_dir, r, alpha, dropout):
        seed_all(SEED)
        self.model = LoraSequenceModel(esmc_dir, torch.bfloat16)
        self.model.attach(r, alpha, dropout)
        self.model.eval()

    def load(self, checkpoint_path):
        """Restore the adapter and head tensors from one checkpoint file."""
        restore(self.model, checkpoint_path)
        self.model.eval()

    def logits(self, seqs, order="sorted", batch=32):
        """Float64 logits ``[n]`` of the loaded checkpoint, in the order of ``seqs``.

        The sequences are grouped into batches as in `Embedder.embed`.

        Raises:
            ValueError: if ``batch`` is less than 1.
            RuntimeError: on non-finite values.
        """
        check_batch_size(batch)
        seqs = list(seqs)
        index = order_index(seqs, order)
        ordered = np.asarray(seqs, dtype=object)[index]
        z = np.asarray(predict(self.model, ordered, batch), dtype=np.float64)
        out = np.empty(len(seqs), dtype=np.float64)
        out[index] = z
        if not np.isfinite(out).all():
            raise RuntimeError("bad prediction vector")
        return out
