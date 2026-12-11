"""CPU extraction matching the three frozen encoders used to generate the packaged features."""
import gc
import importlib.util
import os
from pathlib import Path

import numpy as np

HUB = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULTS = {
    "esmc": HUB / "models--biohub--ESMC-600M/snapshots/5e366569e675ad5ae3512f66bf0b53ffe80ee83e",
    "pepbert": HUB / "models--dzjxzyd--PepBERT-large-UniRef50/snapshots/a2f2ae4587b0b080288498da10060f75f7f0eba8",
    "prott5": HUB / "models--Rostlab--prot_t5_xl_half_uniref50-enc/snapshots/94a6abc029ae13029317b140b7424e012bf8dfbf",
}

EMBEDDING_DIMS = {"esmc": 1152, "pepbert": 320, "prott5": 1024}  # hidden size of each encoder, same order as DEFAULTS


def _snapshot_module(folder, filename):
    path = folder / filename
    spec = importlib.util.spec_from_file_location("peptide_local_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unpad(hidden, mask):
    """Residue matrices of the batch, one per sequence: the rows of hidden where mask is True (padding and special tokens dropped)."""
    return [v[m].detach().numpy() for v, m in zip(hidden, mask)]


def _pepbert(folder):
    import torch
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    config = _snapshot_module(folder, "config.py").get_config()
    model = _snapshot_module(folder, "model.py").build_transformer(
        src_vocab_size=tokenizer.get_vocab_size(), src_seq_len=config["seq_len"], d_model=config["d_model"]
    )
    checkpoint = torch.load(folder / "tmodel_16.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cpu().float().eval()
    pad, sos, eos, unk = [tokenizer.token_to_id(k) for k in ("[PAD]", "[SOS]", "[EOS]", "[UNK]")]
    if None in (pad, sos, eos, unk):
        raise ValueError("PepBERT special tokens are missing")

    def encode(batch):
        rows = []
        for seq in batch:
            residues = tokenizer.encode(seq).ids
            if len(residues) != len(seq) or unk in residues or len(seq) + 2 > config["seq_len"]:
                raise ValueError("PepBERT tokenization or model length mismatch")
            rows.append([sos, *residues, eos])
        width = max(map(len, rows))
        ids = torch.tensor([row + [pad] * (width - len(row)) for row in rows])
        pos = torch.arange(width)[None, :]
        length = torch.tensor(list(map(len, rows)))[:, None]
        hidden = model.encode(ids, (pos < length)[:, None, None, :])
        mask = (pos > 0) & (pos < length - 1)
        return _unpad(hidden, mask)

    return encode


def _transformer(kind, folder):
    import torch
    if kind == "esmc":
        from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer
        tokenizer = EsmcTokenizer.from_pretrained(str(folder), local_files_only=True)
        model = EsmcForMaskedLM.from_pretrained(str(folder), local_files_only=True, dtype=torch.float32)
    else:
        from transformers import T5EncoderModel, T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained(str(folder), do_lower_case=False, local_files_only=True)
        model = T5EncoderModel.from_pretrained(str(folder), local_files_only=True, dtype=torch.float32)
    model.cpu().eval()

    def encode(batch):
        texts = [" ".join(s) for s in batch] if kind == "prott5" else batch
        tokens = tokenizer(texts, padding=True, truncation=False, return_special_tokens_mask=True, return_tensors="pt")
        mask = tokens["attention_mask"].bool() & ~tokens["special_tokens_mask"].bool()
        if mask.sum(1).tolist() != list(map(len, batch)) or (tokens["input_ids"] == tokenizer.unk_token_id).any():
            raise ValueError(f"{kind} tokenization disagrees with the input sequence")
        inputs = dict(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
        if kind == "esmc":
            hidden = model.esmc(**inputs, compute_sae=False).last_hidden_state
        else:
            hidden = model(**inputs).last_hidden_state
        return _unpad(hidden, mask)

    return encode


def encode_cpu(sequences, snapshots, batch_size=4):
    """Return pooled ESM-C, PepBERT, ProtT5 matrices and per-sequence ESM-C residue matrices."""
    if any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise ValueError("Both Hugging Face offline flags must be 1")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or batch_size < 1 or not sequences:
        raise ValueError("CPU visibility, positive batch size and non-empty input are required")
    paths = {name: Path(snapshots[name]) for name in DEFAULTS}
    for name, path in paths.items():
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local {name} snapshot: {path}")
    import torch

    unique = sorted(set(sequences), key=lambda s: (len(s), s))
    index = {s: i for i, s in enumerate(unique)}
    order = [index[s] for s in sequences]
    matrices, esmc = [], []
    with torch.inference_mode():
        for name, dim in EMBEDDING_DIMS.items():
            encoder = _pepbert(paths[name]) if name == "pepbert" else _transformer(name, paths[name])
            pooled = np.empty((len(unique), dim), dtype=np.float32)
            for i in range(0, len(unique), batch_size):
                batch = unique[i:i + batch_size]
                states = encoder(batch)
                if len(states) != len(batch):
                    raise ValueError(f"Unexpected batch size for {name}")
                for j, (seq, state) in enumerate(zip(batch, states)):
                    if state.shape != (len(seq), dim) or not np.isfinite(state).all():
                        raise ValueError(f"Invalid {name} residue representation")
                    pooled[i + j] = state.mean(axis=0)
                    if name == "esmc":
                        esmc.append(state)
            matrices.append(pooled[order])
            del encoder
            gc.collect()
    return matrices, [esmc[i] for i in order]
