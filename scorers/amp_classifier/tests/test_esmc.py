"""The batch-size guard of the two GPU scorers, tried on the CPU with stand-ins for the encoders.

``Embedder`` and ``LoraScorer`` are made without ``__init__`` (it would load ESM-C onto the GPU); what is tried
is how the sequences are cut into batches. torch must be importable; no GPU is used.
"""

import numpy as np
import pytest

SEQS = ["ACDEFGHIKL", "ACDEFGHI", "ACDEFGHIKLMN", "ACDEFGHIK", "ACDEFGHIKLM"]
LENGTHS = [len(s) for s in SEQS]


@pytest.fixture
def esmc_module():
    """The module ``amp_classifier.esmc`` (the tests are skipped when torch is not installed)."""
    pytest.importorskip("torch")
    from amp_classifier import esmc

    return esmc


@pytest.fixture
def embedder(esmc_module):
    """An Embedder without an encoder: each batch is answered with the length of its sequences and noted."""
    embedder = esmc_module.Embedder.__new__(esmc_module.Embedder)
    embedder.batches = []

    def embed_batch(batch):
        embedder.batches.append(list(batch))
        return np.array([[len(s)] * esmc_module.DIM for s in batch], dtype=np.float32)

    embedder._embed_batch = embed_batch
    return embedder


@pytest.fixture
def scorer(esmc_module):
    """A LoraScorer whose model answers with the length of each sequence and notes the batches."""
    import torch

    class LengthModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batches = []

        def forward(self, seqs):
            self.batches.append(list(seqs))
            return torch.tensor([float(len(s)) for s in seqs])

    scorer = esmc_module.LoraScorer.__new__(esmc_module.LoraScorer)
    scorer.model = LengthModel()
    return scorer


@pytest.mark.parametrize("batch", [0, -1, -32])
def test_embed_refuses_a_batch_size_below_one(embedder, batch):
    with pytest.raises(ValueError, match=f"batch size must be >= 1, got {batch}"):
        embedder.embed(SEQS, batch=batch)
    assert embedder.batches == []


@pytest.mark.parametrize("batch", [0, -1, -32])
def test_logits_refuse_a_batch_size_below_one(scorer, batch):
    with pytest.raises(ValueError, match=f"batch size must be >= 1, got {batch}"):
        scorer.logits(SEQS, batch=batch)
    assert scorer.model.batches == []


def test_embed_feeds_groups_of_the_batch_size_and_returns_the_rows_in_input_order(embedder, esmc_module):
    out = embedder.embed(SEQS, order="given", batch=2)
    assert [len(batch) for batch in embedder.batches] == [2, 2, 1]
    assert out.shape == (5, esmc_module.DIM)
    assert out[:, 0].tolist() == LENGTHS


def test_embed_in_sorted_order_still_returns_the_rows_in_input_order(embedder):
    out = embedder.embed(SEQS, order="sorted", batch=2)
    assert embedder.batches == [
        ["ACDEFGHI", "ACDEFGHIK"],
        ["ACDEFGHIKL", "ACDEFGHIKLM"],
        ["ACDEFGHIKLMN"],
    ]
    assert out[:, 0].tolist() == LENGTHS


def test_embed_accepts_a_batch_size_of_one(embedder):
    embedder.embed(SEQS, batch=1)
    assert len(embedder.batches) == 5


def test_logits_feed_groups_of_the_batch_size_and_return_the_values_in_input_order(scorer):
    z = scorer.logits(SEQS, order="sorted", batch=2)
    assert [len(batch) for batch in scorer.model.batches] == [2, 2, 1]
    assert z.dtype == np.float64
    assert z.tolist() == LENGTHS


def test_logits_accept_a_batch_size_of_one(scorer):
    assert scorer.logits(SEQS, order="given", batch=1).tolist() == LENGTHS
    assert len(scorer.model.batches) == 5
