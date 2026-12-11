"""The bookkeeping of esmc.py that needs neither the ESM-C weights, nor a GPU, nor the esm and peft packages.

The encoder is replaced by small stand-ins (plain torch modules and functions on the CPU). What is tried: which
module names count as transformer blocks, which block is hooked, how a batch is pooled, how results find their way
back to the input order, and how adapter checkpoints are restored. Nothing here shows that the real model gives the
frozen numbers (the GPU example does that); the parts that need the real model are not tried at all: the loading of
the encoder, the bf16 autocast in ``SequenceModel.hidden``, and ``LoraSequenceModel.attach`` with PEFT.
"""

import pickle
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from amp_classifier import esmc  # noqa: E402
from amp_classifier.alphabet import AA20  # noqa: E402
from amp_classifier.batching import order_index  # noqa: E402

nn = torch.nn

BOS, EOS, PAD = 1000.0, -1000.0, 555.0  # states at the special positions: if one leaks into a mean, it shows


def residue_value(letter):
    return float(AA20.index(letter) + 1)


def mean_residue_value(seq):
    return float(np.mean([residue_value(letter) for letter in seq]))


def score_of(seq):
    """A score that differs from sequence to sequence and is exact in float32."""
    return float(sum(residue_value(letter) for letter in seq))


def hidden_states(seqs, width):
    """States ``[n, longest + 2, width]``: BOS, the residues, EOS, then padding.

    The state of a residue is its value times a different factor in every column (1 up to 2).
    """
    columns = torch.linspace(1.0, 2.0, width)
    states = torch.full((len(seqs), max(len(s) for s in seqs) + 2, width), PAD)
    for row, seq in enumerate(seqs):
        states[row, 0] = BOS
        for j, letter in enumerate(seq, start=1):
            states[row, j] = residue_value(letter) * columns
        states[row, len(seq) + 1] = EOS
    return states


@pytest.fixture
def seqs(peptides):
    """Nine fictional peptides whose sorted order is a scramble of the given order (not its own inverse)."""
    values = peptides(9, 8, 20, seed=2611)
    index = order_index(values, "sorted")
    assert not np.array_equal(index[index], np.arange(len(values)))
    return values


# ---------------------------------------------------------------- constants and seeding


def test_frozen_constants():
    assert (esmc.DIM, esmc.N_BLOCKS, esmc.BLOCK, esmc.BLOCK_PREFIX, esmc.SEED) == (
        1152,
        36,
        3,
        "esmc.transformer.blocks.",
        2026,
    )


@pytest.fixture
def keep_global_random_state():
    saved = random.getstate(), np.random.get_state(), torch.get_rng_state()
    yield
    random.setstate(saved[0])
    np.random.set_state(saved[1])
    torch.set_rng_state(saved[2])


def test_seed_all_makes_python_numpy_and_torch_repeat_their_draws(keep_global_random_state):
    def draws():
        return random.random(), float(np.random.random()), torch.rand(1).item()

    esmc.seed_all(7)
    first = draws()
    esmc.seed_all(7)
    again = draws()
    esmc.seed_all(8)
    other = draws()
    assert first == again
    assert all(a != b for a, b in zip(first, other, strict=True))


# ---------------------------------------------------------------- which names are transformer blocks


def test_block_names_keeps_the_blocks_and_leaves_out_their_sub_modules_and_everything_else():
    names = [
        "",
        "esmc",
        "esmc.embed",
        "esmc.transformer",
        "esmc.transformer.blocks",
        "esmc.transformer.blocks.12",
        "esmc.transformer.blocks.12.attn",
        "esmc.transformer.blocks.12.attn.out_proj",
        "esmc.transformer.blocks.0",
        "esmc.transformer.blocks.0.ffn",
        "esmc.transformer.norm",
        "other.transformer.blocks.3",
        "esmc.transformer.blocks_extra.5",
    ]
    assert esmc._block_names(names) == ["esmc.transformer.blocks.12", "esmc.transformer.blocks.0"]
    assert esmc._block_names(iter(names)) == ["esmc.transformer.blocks.12", "esmc.transformer.blocks.0"]
    assert esmc._block_names([]) == []


# ---------------------------------------------------------------- Embedder: which block is hooked, how a batch is read


class Block(nn.Module):
    """One transformer block of the stand-in encoder; ``output`` is how it hands back its result."""

    def __init__(self, output):
        super().__init__()
        self.output = output
        self.attn = nn.Identity()  # a sub-module, like the real blocks have: it must not be taken for a block

    def forward(self, x):
        return {"tensor": x, "tuple": (x, "second output"), "list": [x, "second output"]}[self.output]


class StandInEncoder(nn.Module):
    """Modules named like the ESM-C encoder's: esmc.transformer.blocks.0 ... and esmc.transformer.norm."""

    def __init__(self, n_blocks, output):
        super().__init__()
        self.esmc = nn.Module()
        self.esmc.transformer = nn.Module()
        self.esmc.transformer.blocks = nn.ModuleList(Block(output) for _ in range(n_blocks))
        self.esmc.transformer.norm = nn.Identity()

    def named_modules(self, memo=None, prefix="", remove_duplicate=True):
        # listed in the order of the names as text ("blocks.10" before "blocks.2"), not in the order of the blocks
        listed = super().named_modules(memo, prefix, remove_duplicate)
        return iter(sorted(listed, key=lambda item: item[0]))


def build_embedder(monkeypatch, n_blocks=36, output="tensor", block_runs=1, poison=None, events=None):
    """An Embedder around a stand-in for SequenceModel.

    The stand-in's ``pooled`` builds hidden states and runs block 3 on them ``block_runs`` times (the real encoder
    runs it once per batch); ``poison`` is a residue letter whose state is NaN. The seeding is recorded, not done.
    """
    events = [] if events is None else events

    class StandInModel:
        def __init__(self, folder, dtype=None):
            events.append(("model", folder, dtype))
            self.base = StandInEncoder(n_blocks, output)
            self.batches = []

        def eval(self):
            events.append(("eval",))
            return self

        def pooled(self, batch):
            self.batches.append(list(batch))
            states = hidden_states(batch, esmc.DIM)
            for row, seq in enumerate(batch):
                for j, letter in enumerate(seq, start=1):
                    if letter == poison:
                        states[row, j] = float("nan")
            for _ in range(block_runs):
                self.base.esmc.transformer.blocks[3](states)

    monkeypatch.setattr(esmc, "seed_all", lambda seed: events.append(("seed", seed)))
    monkeypatch.setattr(esmc, "SequenceModel", StandInModel)
    return esmc.Embedder("encoder folder")


def test_embedder_seeds_first_then_builds_the_bf16_encoder_and_puts_it_in_eval_mode(monkeypatch):
    events = []
    build_embedder(monkeypatch, events=events)
    assert events == [("seed", 2026), ("model", "encoder folder", torch.bfloat16), ("eval",)]


def test_the_hook_sits_on_block_3_whatever_order_the_module_names_are_listed_in(monkeypatch):
    embedder = build_embedder(monkeypatch)
    names = [name for name, _ in embedder.model.base.named_modules()]
    assert names.index("esmc.transformer.blocks.10") < names.index("esmc.transformer.blocks.2")  # listed as text
    blocks = embedder.model.base.esmc.transformer.blocks
    fired = []
    for block in blocks:
        embedder.fired[0] = 0
        block(torch.zeros(1, 1, 1))
        fired.append(embedder.fired[0])
    assert fired == [1 if k == 3 else 0 for k in range(36)]


@pytest.mark.parametrize("output", ["tensor", "tuple", "list"])
def test_the_hook_keeps_the_hidden_states_of_block_3(monkeypatch, output):
    embedder = build_embedder(monkeypatch, output=output)
    states = torch.arange(6.0).reshape(1, 2, 3).requires_grad_()
    embedder.model.base.esmc.transformer.blocks[3](states)
    assert torch.equal(embedder.store[3], states)
    assert not embedder.store[3].requires_grad
    assert embedder.fired == [1]


@pytest.mark.parametrize("n_blocks", [35, 37])
def test_an_encoder_without_exactly_36_blocks_is_refused(monkeypatch, n_blocks):
    with pytest.raises(RuntimeError, match=rf"found {n_blocks} transformer blocks \(expected 36\)"):
        build_embedder(monkeypatch, n_blocks=n_blocks)


@pytest.mark.parametrize("order", ["sorted", "given"])
def test_embed_gives_every_sequence_the_mean_of_its_own_residue_states_in_input_order(monkeypatch, seqs, order):
    embedder = build_embedder(monkeypatch)
    out = embedder.embed(seqs, order=order, batch=4)
    assert (out.shape, out.dtype) == ((9, esmc.DIM), np.float32)
    columns = np.linspace(1.0, 2.0, esmc.DIM)
    for row, seq in zip(out, seqs, strict=True):
        assert row == pytest.approx(mean_residue_value(seq) * columns, rel=1e-5)  # no BOS, EOS or padding in it


@pytest.mark.parametrize("order", ["sorted", "given"])
def test_embed_feeds_groups_of_the_batch_size_in_the_chosen_order_and_keeps_the_short_last_group(
    monkeypatch, seqs, order
):
    embedder = build_embedder(monkeypatch)
    embedder.embed(seqs, order=order, batch=4)
    fed = [seqs[k] for k in order_index(seqs, order)]
    assert embedder.model.batches == [fed[0:4], fed[4:8], fed[8:9]]


def test_embed_accepts_any_iterable_of_sequences(monkeypatch, seqs):
    embedder = build_embedder(monkeypatch)
    assert embedder.embed(iter(seqs), batch=4).tolist() == embedder.embed(seqs, batch=4).tolist()


def test_embed_refuses_non_finite_values(monkeypatch, seqs):
    embedder = build_embedder(monkeypatch, poison=seqs[3][0])
    with pytest.raises(RuntimeError, match="non-finite features"):
        embedder.embed(seqs, batch=4)


@pytest.mark.parametrize("block_runs", [0, 2])
def test_a_batch_in_which_block_3_does_not_run_exactly_once_is_refused(monkeypatch, seqs, block_runs):
    embedder = build_embedder(monkeypatch, block_runs=block_runs)
    with pytest.raises(RuntimeError, match=rf"the encoder ran {block_runs} times for one batch \(expected 1\)"):
        embedder.embed(seqs, batch=4)


def test_close_removes_the_hook_and_lets_go_of_the_encoder(monkeypatch):
    embedder = build_embedder(monkeypatch)
    blocks = embedder.model.base.esmc.transformer.blocks
    blocks[3](torch.zeros(1, 1, 1))
    assert len(embedder.store) == 1
    embedder.close()
    assert embedder.model is None
    assert embedder.store == {}
    embedder.fired[0] = 0
    blocks[3](torch.zeros(1, 1, 1))
    assert embedder.fired == [0]
    assert embedder.store == {}


# ---------------------------------------------------------------- SequenceModel: tokens and pooling (no GPU)


@pytest.fixture
def on_cpu(monkeypatch):
    """Let the ``.cuda()`` calls and ``device="cuda"`` arguments of SequenceModel.tokens work without a GPU."""
    real_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda data, *args, device=None, **kwargs: real_tensor(data, *args, **kwargs))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)


def stand_in_tokenizer(special_tokens=2):
    """Stand-in for the tokenizer: BOS, the residues, EOS (two extra tokens), padding up to the longest row."""

    def tokenize(seqs, return_tensors, padding):
        assert (return_tensors, padding) == ("pt", True)
        width = max(len(s) for s in seqs) + 2
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        mask = torch.zeros(len(seqs), width, dtype=torch.long)
        for row, seq in enumerate(seqs):
            mask[row, : len(seq) + special_tokens] = 1
            ids[row, : len(seq) + 2] = torch.arange(len(seq) + 2)
        return {"input_ids": ids, "attention_mask": mask}

    return tokenize


def bare_sequence_model(tokenizer, hidden=None, head=None):
    """A SequenceModel without its ESM-C encoder; ``hidden`` replaces the encoder call."""
    model = esmc.SequenceModel.__new__(esmc.SequenceModel)
    nn.Module.__init__(model)
    model.tok = tokenizer
    if hidden is not None:
        model.hidden = hidden
    if head is not None:
        model.head = head
    return model


def test_tokens_returns_ids_mask_and_the_residue_counts(on_cpu):
    model = bare_sequence_model(stand_in_tokenizer())
    ids, mask, lengths = model.tokens(["ACDEFGHIK", "ACDEFGHIKLM"])
    assert lengths.tolist() == [9, 11]
    assert mask.sum(1).tolist() == [11, 13]
    assert ids.shape == (2, 13)


@pytest.mark.parametrize("extra", [1, 3], ids=["one_token_too_few", "one_token_too_many"])
def test_tokens_refuses_rows_that_do_not_have_exactly_two_more_tokens_than_residues(on_cpu, extra):
    model = bare_sequence_model(stand_in_tokenizer(extra))
    with pytest.raises(ValueError, match="token count mismatch"):
        model.tokens(["ACDEFGHIK", "ACDEFGHIKLM"])


def test_pooled_is_the_float32_mean_of_the_residue_states_without_bos_eos_and_padding(on_cpu):
    seqs = ["ACDEFGHIK", "KLMNPQRSTVW", "WYACDEFGHI"]
    states = hidden_states(seqs, 2).to(torch.bfloat16)  # 1000, -1000 and the residue values are exact in bf16
    model = bare_sequence_model(stand_in_tokenizer(), hidden=lambda ids, mask: states)
    pooled = model.pooled(seqs)
    assert pooled.dtype == torch.float32
    expected = [[mean_residue_value(s), 2 * mean_residue_value(s)] for s in seqs]
    assert pooled.numpy() == pytest.approx(np.array(expected), rel=1e-6)


def test_forward_is_the_head_applied_to_the_pooled_vectors_as_one_value_per_sequence(on_cpu):
    seqs = ["ACDEFGHIK", "KLMNPQRSTVW"]
    head = nn.Linear(2, 1)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.5]]))
        head.bias.copy_(torch.tensor([0.25]))
    model = bare_sequence_model(stand_in_tokenizer(), hidden=lambda ids, mask: hidden_states(seqs, 2), head=head)
    out = model(seqs)
    assert out.shape == (2,)
    assert out.tolist() == pytest.approx([2 * mean_residue_value(s) + 0.25 for s in seqs], rel=1e-6)


# ---------------------------------------------------------------- predict and LoraScorer.logits


class ScoreModel(nn.Module):
    """Answers each sequence with a score of its own and remembers the batches it was given."""

    def __init__(self, score=score_of, dtype=torch.float32):
        super().__init__()
        # trainable, like the adapters: an output that is made outside no_grad carries a gradient
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.score, self.dtype = score, dtype
        self.batches = []

    def forward(self, seqs):
        self.batches.append(list(seqs))
        return torch.tensor([self.score(s) for s in seqs], dtype=self.dtype) * self.gain.to(self.dtype)


@pytest.mark.parametrize("micro", [1, 3, 4, 9, 20])
def test_predict_cuts_the_values_into_groups_of_micro_and_keeps_the_short_last_group(seqs, micro):
    model = ScoreModel()
    out = esmc.predict(model, np.array(seqs, dtype=object), micro)
    assert [seq for batch in model.batches for seq in batch] == seqs  # in order, none dropped, none repeated
    assert [len(batch) for batch in model.batches] == [len(seqs[i : i + micro]) for i in range(0, len(seqs), micro)]
    assert out.dtype == np.float32
    assert out.tolist() == [score_of(s) for s in seqs]


def test_predict_turns_bfloat16_outputs_into_float32_and_leaves_no_gradient_behind(seqs):
    model = ScoreModel(score=len, dtype=torch.bfloat16)  # lengths up to 20 are exact in bf16
    out = esmc.predict(model, np.array(seqs, dtype=object), 4)
    assert out.dtype == np.float32
    assert out.tolist() == [len(s) for s in seqs]


def test_predict_puts_the_model_in_eval_mode(seqs):
    model = ScoreModel()
    model.train()
    esmc.predict(model, np.array(seqs, dtype=object), 4)
    assert model.training is False


@pytest.fixture
def scorer():
    scorer = esmc.LoraScorer.__new__(esmc.LoraScorer)  # without __init__, which would load ESM-C onto the GPU
    scorer.model = ScoreModel()
    return scorer


@pytest.mark.parametrize("order", ["sorted", "given"])
def test_logits_come_back_in_input_order_whatever_order_the_batches_were_fed_in(scorer, seqs, order):
    z = scorer.logits(seqs, order=order, batch=4)
    fed = [seqs[k] for k in order_index(seqs, order)]
    assert scorer.model.batches == [fed[0:4], fed[4:8], fed[8:9]]
    assert z.dtype == np.float64
    assert z.tolist() == [score_of(s) for s in seqs]


def test_logits_accept_any_iterable_of_sequences(scorer, seqs):
    assert scorer.logits(iter(seqs), batch=4).tolist() == [score_of(s) for s in seqs]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_logits_refuse_non_finite_predictions(scorer, seqs, bad):
    scorer.model = ScoreModel(score=lambda s: bad if s == seqs[5] else 1.0)
    with pytest.raises(RuntimeError, match="bad prediction vector"):
        scorer.logits(seqs, batch=4)


# ---------------------------------------------------------------- LoraScorer.__init__ and load, restore


def test_lora_scorer_seeds_first_then_builds_the_bf16_model_and_attaches_the_adapters_with_r_alpha_dropout(monkeypatch):
    events = []

    class StandInLoraModel:
        def __init__(self, folder, dtype):
            events.append(("model", folder, dtype))

        def attach(self, r, alpha, dropout):
            events.append(("attach", r, alpha, dropout))

        def eval(self):
            events.append(("eval",))

    monkeypatch.setattr(esmc, "seed_all", lambda seed: events.append(("seed", seed)))
    monkeypatch.setattr(esmc, "LoraSequenceModel", StandInLoraModel)
    esmc.LoraScorer("encoder folder", 8, 16, 0.25)
    assert events == [
        ("seed", 2026),
        ("model", "encoder folder", torch.bfloat16),
        ("attach", 8, 16, 0.25),
        ("eval",),
    ]


class Marker:
    """Not a tensor: reading it back needs pickle's general machinery, which a weights-only load refuses."""


class AdapterModel(nn.Module):
    """A frozen layer and a trainable one: an adapter checkpoint holds the trainable tensors only."""

    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(3, 2)
        self.frozen.requires_grad_(False)
        self.lora_part = nn.Linear(3, 2)


def checkpoint_tensors():
    return {"lora_part.weight": torch.arange(6.0).reshape(2, 3), "lora_part.bias": torch.tensor([10.0, 20.0])}


def state_of(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def test_restore_copies_the_checkpoint_into_the_trainable_tensors_only(tmp_path):
    model = AdapterModel()
    frozen_before = state_of(model)
    path = tmp_path / "adapter.pt"
    torch.save(dict(reversed(checkpoint_tensors().items())), path)  # the order of the keys does not matter
    esmc.restore(model, path)
    assert model.lora_part.weight.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert model.lora_part.bias.tolist() == [10.0, 20.0]
    assert all(p.requires_grad for p in model.lora_part.parameters())
    assert torch.equal(model.frozen.weight, frozen_before["frozen.weight"])
    assert torch.equal(model.frozen.bias, frozen_before["frozen.bias"])


def test_restore_converts_a_double_checkpoint_to_the_dtype_of_the_model(tmp_path):
    model = AdapterModel()
    path = tmp_path / "adapter.pt"
    torch.save({name: t.double() for name, t in checkpoint_tensors().items()}, path)
    esmc.restore(model, path)
    assert model.lora_part.weight.dtype == torch.float32
    assert model.lora_part.bias.tolist() == [10.0, 20.0]


def checkpoint_without_the_bias():
    return {"lora_part.weight": checkpoint_tensors()["lora_part.weight"]}


def checkpoint_with_an_extra_tensor():
    return {**checkpoint_tensors(), "lora_part.extra": torch.zeros(1)}


def checkpoint_with_a_frozen_tensor():
    return {**checkpoint_tensors(), "frozen.weight": torch.zeros(2, 3)}


def checkpoint_with_a_renamed_tensor():
    return {"lora_part.weights": checkpoint_tensors()["lora_part.weight"], "lora_part.bias": torch.zeros(2)}


@pytest.mark.parametrize(
    "make_checkpoint",
    [
        dict,
        checkpoint_without_the_bias,
        checkpoint_with_an_extra_tensor,
        checkpoint_with_a_frozen_tensor,
        checkpoint_with_a_renamed_tensor,
    ],
    ids=["empty", "missing_tensor", "extra_tensor", "frozen_tensor_included", "renamed_tensor"],
)
def test_restore_refuses_a_checkpoint_whose_keys_are_not_exactly_the_trainable_tensors(tmp_path, make_checkpoint):
    model = AdapterModel()
    before = state_of(model)
    path = tmp_path / "adapter.pt"
    torch.save(make_checkpoint(), path)
    with pytest.raises(ValueError, match="adapter key mismatch"):
        esmc.restore(model, path)
    assert all(torch.equal(p, before[name]) for name, p in state_of(model).items())  # nothing was copied


def test_restore_does_not_unpickle_arbitrary_objects(tmp_path):
    path = tmp_path / "adapter.pt"
    torch.save({**checkpoint_tensors(), "note": Marker()}, path)
    with pytest.raises(pickle.UnpicklingError):
        esmc.restore(AdapterModel(), path)


def test_load_restores_the_checkpoint_and_puts_the_model_in_eval_mode(tmp_path):
    scorer = esmc.LoraScorer.__new__(esmc.LoraScorer)
    scorer.model = AdapterModel()
    scorer.model.train()
    path = tmp_path / "adapter.pt"
    torch.save(checkpoint_tensors(), path)
    scorer.load(path)
    assert scorer.model.training is False
    assert scorer.model.lora_part.bias.tolist() == [10.0, 20.0]


# ---------------------------------------------------------------- QKVLoRA


def stand_in_fused_layer(d_in, seed):
    """What QKVLoRA reads from ESM-C's fused LayerNorm + QKV layer."""
    g = torch.Generator().manual_seed(seed)
    return type(
        "FusedLayer",
        (),
        {
            "weight": torch.randn(3 * d_in, d_in, generator=g),
            "layer_norm_weight": torch.rand(d_in, generator=g) + 0.5,
            "layer_norm_bias": torch.randn(d_in, generator=g),
            "d_in": d_in,
            "eps": 1e-5,
        },
    )()


def build_qkv_lora(base, r, alpha):
    with torch.random.fork_rng():  # the adapter's random start must not move the global generator
        torch.manual_seed(5)
        return esmc.QKVLoRA(base, r, alpha, 0.0)


def test_qkv_lora_has_exactly_the_two_float32_adapter_tensors_under_their_checkpoint_names():
    layer = build_qkv_lora(stand_in_fused_layer(8, 1), r=4, alpha=10)
    named = dict(layer.named_parameters())
    assert list(named) == ["lora_A", "lora_B"]
    assert [tuple(named[name].shape) for name in named] == [(4, 8), (24, 4)]
    assert all(p.dtype == torch.float32 and p.requires_grad for p in named.values())
    assert not named["lora_B"].any()  # B starts at zero, so a fresh adapter changes nothing


def test_qkv_lora_without_an_update_is_the_layer_norm_and_projection_of_the_base_layer():
    base = stand_in_fused_layer(8, 1)
    layer = build_qkv_lora(base, r=4, alpha=10)
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(3))
    normed = torch.nn.functional.layer_norm(x, (8,), base.layer_norm_weight, base.layer_norm_bias, base.eps)
    assert torch.equal(layer(x), torch.nn.functional.linear(normed, base.weight))


def test_qkv_lora_adds_the_update_scaled_by_alpha_over_r():
    base = stand_in_fused_layer(8, 1)
    layer = build_qkv_lora(base, r=4, alpha=10)  # scale 10 / 4 = 2.5
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        layer.lora_B.copy_(torch.randn(24, 4, generator=g))
    x = torch.randn(2, 5, 8, generator=g)
    normed = torch.nn.functional.layer_norm(x, (8,), base.layer_norm_weight, base.layer_norm_bias, base.eps)
    expected = normed @ base.weight.T + 2.5 * (normed @ layer.lora_A.T @ layer.lora_B.T)
    assert torch.allclose(layer(x), expected, rtol=1e-5, atol=1e-5)
