"""Order in which sequences are grouped into GPU batches."""

import numpy as np
import pytest

from amp_classifier.batching import check_batch_size, order_index


def test_given_order_is_the_identity():
    assert order_index(["CCCCCCCC", "AAAAAAAA", "AAAAAAAAA"], "given").tolist() == [0, 1, 2]


def test_sorted_order_is_by_length_then_sequence():
    seqs = ["CAAAAAAA", "AAAAAAAAA", "ACAAAAAA", "AAAAAAAA", "AAAAAAAAC"]
    index = order_index(seqs, "sorted")
    assert [seqs[i] for i in index] == ["AAAAAAAA", "ACAAAAAA", "CAAAAAAA", "AAAAAAAAA", "AAAAAAAAC"]


def test_sorted_order_is_a_permutation_with_integer_indices():
    seqs = ["KKKKKKKK", "AAAAAAAAAA", "DDDDDDDD", "CCCCCCCCC"]
    index = order_index(seqs, "sorted")
    assert index.dtype.kind == "i"
    assert sorted(index.tolist()) == [0, 1, 2, 3]


def test_equal_sequences_keep_their_file_order():
    seqs = ["ACDEFGHIK", "ACDEFGHIK", "AAAAAAAA", "ACDEFGHIK"]
    assert order_index(seqs, "sorted").tolist() == [2, 0, 1, 3]


def test_sorted_batches_do_not_depend_on_the_row_order_of_the_input(peptides):
    seqs = peptides(60, 8, 30, seed=3)
    shuffled = list(seqs)
    random_state = np.random.default_rng(5)
    random_state.shuffle(shuffled)
    fed_in_order = [seqs[i] for i in order_index(seqs, "sorted")]
    fed_after_shuffle = [shuffled[i] for i in order_index(shuffled, "sorted")]
    assert fed_in_order == fed_after_shuffle


def test_given_order_follows_the_row_order(peptides):
    seqs = peptides(20, 8, 30, seed=4)
    assert [seqs[i] for i in order_index(seqs, "given")] == seqs


@pytest.mark.parametrize("order", ["given", "sorted"])
def test_empty_input_gives_an_empty_index(order):
    assert order_index([], order).shape == (0,)


@pytest.mark.parametrize("order", ["random", "Sorted", "", None])
def test_unknown_order_is_refused(order):
    with pytest.raises(ValueError, match="unknown order"):
        order_index(["ACDEFGHIK"], order)


@pytest.mark.parametrize("batch", [1, 2, 32, 10_000])
def test_a_batch_size_of_at_least_one_is_accepted(batch):
    check_batch_size(batch)


@pytest.mark.parametrize("batch", [0, -1, -32])
def test_a_batch_size_below_one_is_refused(batch):
    with pytest.raises(ValueError, match=f"batch size must be >= 1, got {batch}"):
        check_batch_size(batch)
