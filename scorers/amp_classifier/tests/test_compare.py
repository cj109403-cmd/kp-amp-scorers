"""Comparing a fresh run with an expected-output table: ranks, Spearman, compare_with."""

import math

import numpy as np
import pytest

from amp_classifier.compare import average_ranks, compare_with, spearman

IDS = ["a", "b", "c", "d"]
E1 = [0.5, -0.25, 1.0, 2.0]


# ---------------------------------------------------------------- ranks and Spearman


def reference_spearman(a, b):
    """Pure-python average ranks and Pearson correlation, as an independent check."""

    def ranks(values):
        order = sorted(range(len(values)), key=lambda k: values[k])
        out = [0.0] * len(values)
        start = 0
        while start < len(values):
            stop = start
            while stop + 1 < len(values) and values[order[stop + 1]] == values[order[start]]:
                stop += 1
            for k in range(start, stop + 1):
                out[order[k]] = (start + stop) / 2.0 + 1.0
            start = stop + 1
        return out

    ra, rb = ranks([float(x) for x in a]), ranks([float(x) for x in b])
    mean_a, mean_b = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb, strict=True))
    var_a, var_b = sum((x - mean_a) ** 2 for x in ra), sum((y - mean_b) ** 2 for y in rb)
    return float("nan") if var_a == 0 or var_b == 0 else cov / math.sqrt(var_a * var_b)


def test_average_ranks_share_the_mean_rank_of_ties():
    assert average_ranks(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [0.0, 1.5, 1.5, 3.0]
    assert average_ranks(np.array([5.0, 5.0, 5.0, 5.0])).tolist() == [1.5] * 4


def test_average_ranks_of_distinct_values_are_zero_based_positions():
    ranks = average_ranks(np.array([0.3, -1.0, 2.0]))
    assert ranks.tolist() == [1.0, 0.0, 2.0]
    assert ranks.dtype == np.float64


def test_spearman_ties_use_average_ranks():
    assert spearman([1, 1, 2, 3], [1, 2, 2, 3]) == pytest.approx(5 / 6, abs=1e-12)
    assert spearman([1, 2, 2, 3], [1, 1, 2, 3]) == pytest.approx(5 / 6, abs=1e-12)


def test_spearman_of_monotone_vectors():
    assert spearman([0.1, 0.5, 0.3, 0.9], [1, 3, 2, 4]) == pytest.approx(1.0, abs=1e-12)
    assert spearman([0.1, 0.5, 0.3, 0.9], [4, 2, 3, 1]) == pytest.approx(-1.0, abs=1e-12)
    x = np.linspace(-2, 2, 20)
    assert spearman(x, np.exp(x)) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("a", "b"),
    [([1, 1, 1, 1], [1, 2, 3, 4]), ([1, 2, 3, 4], [5, 5, 5, 5]), ([2.0] * 5, [7.0] * 5)],
)
@pytest.mark.filterwarnings("error")  # no numpy "invalid value" warning: the constant column is caught up front
def test_spearman_of_a_constant_vector_is_nan(a, b):
    assert math.isnan(spearman(a, b))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_spearman_with_a_non_finite_value_is_nan(bad):
    assert math.isnan(spearman([1.0, bad, 2.0, 3.0], [1, 2, 3, 4]))
    assert math.isnan(spearman([1, 2, 3, 4], [1.0, bad, 2.0, 3.0]))


@pytest.mark.parametrize("values", [[], [1.0]])
def test_spearman_of_fewer_than_two_values_is_nan(values):
    assert math.isnan(spearman(values, values))


def test_spearman_of_vectors_of_different_length_raises():
    with pytest.raises(ValueError, match="differ in length"):
        spearman([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize("n", [5, 12, 40, 200])
@pytest.mark.parametrize("distinct", [2, 3, 6])
def test_spearman_with_many_ties_against_an_independent_reference(n, distinct):
    rng = np.random.default_rng(20261209 + n + distinct)
    a, b = rng.integers(0, distinct, size=n), rng.integers(0, distinct, size=n)
    expected, got = reference_spearman(a, b), spearman(a, b)
    if math.isnan(expected):
        assert math.isnan(got)
    else:
        assert got == pytest.approx(expected, abs=1e-12)


def test_spearman_accepts_float32_arrays_and_lists():
    rng = np.random.default_rng(11)
    x, y = rng.normal(size=57).astype(np.float32), rng.normal(size=57).astype(np.float32)
    assert spearman(x, y) == spearman(x.tolist(), y.tolist())
    assert spearman(x, y) == spearman(y, x)


# ---------------------------------------------------------------- compare_with


@pytest.fixture
def seqs(peptides):
    return peptides(4, 9, 14, seed=1030)


@pytest.fixture
def expected_table(write_file):
    """Factory: expected-output TSV from (id, sequence, E1) rows; returns its path."""

    def build(rows, header="id\tsequence\tlength\tE1", encoding="utf-8", eol="\n"):
        lines = [header] + [f"{i}\t{s}\t{len(s)}\t{v!r}" for i, s, v in rows]
        return write_file(eol.join(lines) + eol, encoding=encoding)

    return build


@pytest.fixture
def table_without_sequences(write_file):
    """Factory: expected-output TSV with only id and E1."""

    def build(pairs):
        return write_file("id\tE1\n" + "".join(f"{i}\t{v!r}\n" for i, v in pairs))

    return build


def good_rows(seqs):
    return list(zip(IDS, seqs, E1, strict=True))


def run(path, ids, e1, tol, seqs=None):
    return compare_with(path, ids, e1, tol, seqs)


def test_matching_table_is_ok_and_prints_a_summary(expected_table, seqs, capsys):
    assert run(expected_table(good_rows(seqs)), IDS, E1, 0.05, seqs) is True
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith(": 4 sequences, max |dE1| = 0, mean = 0, Spearman = 1.000000")
    assert lines[0].startswith("compare with ")
    assert lines[1] == "COMPARE OK (max difference <= 0.05)"


def test_the_row_order_of_the_expected_table_does_not_matter(expected_table, seqs):
    rows = good_rows(seqs)[::-1]
    assert run(expected_table(rows), IDS, E1, 0.05, seqs) is True


def test_difference_is_compared_to_the_tolerance_inclusively(expected_table, seqs, capsys):
    shifted = [(i, s, v + 0.25) for i, s, v in good_rows(seqs)]
    path = expected_table(shifted)
    assert run(path, IDS, E1, 0.25, seqs) is True
    assert run(path, IDS, E1, 0.24, seqs) is False
    out = capsys.readouterr().out
    assert "max |dE1| = 0.25, mean = 0.25" in out
    assert "COMPARE FAILED (max difference > 0.24): check the environment (see README)" in out


def test_one_value_beyond_the_tolerance_fails(expected_table, seqs, capsys):
    rows = good_rows(seqs)
    rows[0] = ("a", seqs[0], 0.9)
    assert run(expected_table(rows), IDS, E1, 0.05, seqs) is False
    assert "COMPARE FAILED (max difference > 0.05)" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_scored_value_never_passes(expected_table, seqs, bad):
    assert run(expected_table(good_rows(seqs)), IDS, [bad, *E1[1:]], 1e9, seqs) is False


@pytest.mark.parametrize("variant", ["id_missing", "extra_id"])
def test_different_id_sets_fail(expected_table, seqs, capsys, variant):
    rows = good_rows(seqs)
    rows = rows[:3] if variant == "id_missing" else [*rows, ("z", seqs[0], 1.0)]
    assert run(expected_table(rows), IDS, E1, 0.05, seqs) is False
    out = capsys.readouterr().out
    assert "COMPARE FAILED: the ids of" in out
    assert "differ from the scored ids" in out


def test_ties_are_ranked_with_average_ranks_in_the_printed_spearman(expected_table, capsys):
    rows = [(i, "ACDEFGHIK", v) for i, v in zip("abcd", (1.0, 2.0, 2.0, 3.0), strict=True)]
    assert run(expected_table(rows), list("abcd"), [1.0, 1.0, 2.0, 3.0], 5.0) is True
    assert "Spearman = 0.833333" in capsys.readouterr().out


def test_spearman_is_not_computed_for_two_sequences(expected_table, capsys):
    rows = [("a", "ACDEFGHIK", 1.0), ("b", "ACDEFGHIK", 2.0)]
    assert run(expected_table(rows), ["a", "b"], [1.0, 2.0], 0.05) is True
    assert "Spearman = nan" in capsys.readouterr().out


# duplicate ids in the expected table


def test_duplicate_id_with_a_contradicting_value_raises(expected_table, seqs):
    # the first row of "b" contradicts the scored value, the last one matches it
    rows = good_rows(seqs)
    rows.insert(1, ("b", seqs[1], 99.0))
    with pytest.raises(ValueError, match="'b'"):
        run(expected_table(rows), IDS, E1, 0.05, seqs)


def test_duplicate_id_with_equal_values_raises_too(expected_table, seqs):
    rows = [*good_rows(seqs), ("c", seqs[2], E1[2])]
    with pytest.raises(ValueError, match="'c'"):
        run(expected_table(rows), IDS, E1, 0.05, seqs)


def test_every_duplicated_id_is_listed_once_in_order_of_the_second_sighting(write_file):
    path = write_file("id\tE1\n" + "".join(f"{i}\t1.0\n" for i in "abbaccc" + "d"))
    with pytest.raises(ValueError) as caught:
        run(path, list("abcd"), [1.0] * 4, 0.05)
    assert str(caught.value).endswith(": ['b', 'a', 'c']")


def test_the_error_names_every_duplicated_id_even_when_there_are_thousands(write_file):
    n = 5_000
    path = write_file("id\tE1\n" + "".join(f"r{k}\t1.0\nr{k}\t1.0\n" for k in range(n)))
    with pytest.raises(ValueError) as caught:
        run(path, [f"r{k}" for k in range(n)], [1.0] * n, 0.05)
    assert str(caught.value).endswith(str([f"r{k}" for k in range(n)]))  # the list is not cut short


# a BOM at the start of the expected table


def test_bom_in_the_expected_table_is_accepted(expected_table, seqs):
    path = expected_table(good_rows(seqs), encoding="utf-8-sig")
    assert path.read_bytes()[:3] == b"\xef\xbb\xbf"
    assert run(path, IDS, E1, 0.05, seqs) is True


def test_crlf_and_trailing_blank_line_in_the_expected_table(expected_table, seqs):
    path = expected_table(good_rows(seqs), eol="\r\n")
    path.write_bytes(path.read_bytes() + b"\r\n")
    assert run(path, IDS, E1, 0.05, seqs) is True


# the sequence stored for an id must be the scored sequence


def test_a_changed_sequence_fails_even_when_e1_agrees(expected_table, seqs, capsys):
    rows = good_rows(seqs)
    last = seqs[2][-1]
    rows[2] = ("c", seqs[2][:-1] + ("A" if last != "A" else "C"), E1[2])
    assert run(expected_table(rows), IDS, E1, 0.05, seqs) is False
    out = capsys.readouterr().out
    assert "COMPARE FAILED: for 1 id(s) the sequence in" in out
    assert "['c']" in out
    assert "COMPARE OK" not in out


def test_only_the_ids_with_a_different_sequence_are_named(expected_table, seqs, capsys):
    rows = [(i, "W" * 9 if i in "bd" else s, v) for i, s, v in good_rows(seqs)]
    assert run(expected_table(rows), IDS, E1, 0.05, seqs) is False
    out = capsys.readouterr().out
    assert "for 2 id(s)" in out
    assert "['b', 'd']" in out


def test_expected_table_sequences_are_compared_after_stripping(seqs, write_file):
    path = write_file("id\tsequence\tE1\n" + "".join(f"{i}\t {s} \t{v!r}\n" for i, s, v in good_rows(seqs)))
    assert run(path, IDS, E1, 0.05, seqs) is True


def test_without_scored_sequences_the_sequence_column_is_not_compared(expected_table, seqs, capsys):
    rows = [(i, "W" * 9, v) for i, _, v in good_rows(seqs)]
    assert run(expected_table(rows), IDS, E1, 0.05) is True
    out = capsys.readouterr().out
    assert "note:" not in out
    assert "COMPARE OK" in out


def test_table_without_a_sequence_column_is_compared_by_e1_with_a_note(table_without_sequences, seqs, capsys):
    path = table_without_sequences(zip(IDS, E1, strict=True))
    assert run(path, IDS, E1, 0.05, seqs) is True
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (
        f"note: {path} has no sequence column, so only E1 is compared (the sequences are not)"
    )
    assert "COMPARE OK" in out


def test_no_note_when_no_sequences_are_scored_either(table_without_sequences, capsys):
    assert run(table_without_sequences(zip(IDS, E1, strict=True)), IDS, E1, 0.05) is True
    assert "note:" not in capsys.readouterr().out


def test_different_ids_are_reported_before_the_note_about_the_missing_column(table_without_sequences, seqs, capsys):
    assert run(table_without_sequences([("a", 0.5)]), IDS, E1, 0.05, seqs) is False
    out = capsys.readouterr().out
    assert "note:" not in out
    assert "COMPARE FAILED: the ids of" in out


# the edge of the tolerance, the printed numbers, ragged input


def test_a_difference_just_above_the_tolerance_fails_and_exactly_the_tolerance_passes(expected_table, seqs, capsys):
    step = 2**-30  # a power of two: the sums and differences below are exact, and far above the rounding error
    rows = good_rows(seqs)
    rows[3] = ("d", seqs[3], E1[3] + 0.25 + step)  # |dE1| is exactly 0.25 + step for id d and 0 for the others
    path = expected_table(rows)
    assert run(path, IDS, E1, 0.25 + step, seqs) is True
    assert run(path, IDS, E1, 0.25, seqs) is False
    out = capsys.readouterr().out
    assert "COMPARE OK (max difference <= 0.25)" in out
    assert "COMPARE FAILED (max difference > 0.25): check the environment (see README)" in out


def test_spearman_is_computed_from_three_sequences_on(expected_table, capsys):
    rows = [("a", "ACDEFGHIK", 1.0), ("b", "ACDEFGHIK", 3.0), ("c", "ACDEFGHIK", 2.0)]
    assert run(expected_table(rows), ["a", "b", "c"], [1.0, 2.0, 3.0], 5.0) is True
    assert ", Spearman = 0.500000" in capsys.readouterr().out  # ranks (0, 1, 2) against (0, 2, 1)


@pytest.mark.parametrize(
    ("shift", "largest", "mean"),
    [(0.123456, "0.123", "0.0309"), (1234.5678, "1.23e+03", "309")],
    ids=["small", "large"],
)
def test_the_printed_differences_keep_three_significant_digits(expected_table, seqs, capsys, shift, largest, mean):
    rows = good_rows(seqs)
    rows[3] = ("d", seqs[3], E1[3] + shift)  # one id is off by `shift`, the other three agree
    assert run(expected_table(rows), IDS, E1, 0.05, seqs) is False
    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line.endswith(f": 4 sequences, max |dE1| = {largest}, mean = {mean}, Spearman = 1.000000")


@pytest.mark.parametrize("scored_sequences", [3, 5], ids=["fewer_sequences_than_ids", "more_sequences_than_ids"])
def test_scored_ids_and_scored_sequences_of_different_length_are_refused(expected_table, seqs, scored_sequences):
    path = expected_table(good_rows(seqs))
    scored = seqs[:3] if scored_sequences == 3 else [*seqs, seqs[0]]
    with pytest.raises(ValueError):
        run(path, IDS, E1, 0.05, scored)


def test_current_behaviour_a_table_without_an_e1_column_raises_key_error(write_file, seqs):
    path = write_file("id\tsequence\n" + "".join(f"{i}\t{s}\n" for i, s in zip(IDS, seqs, strict=True)))
    with pytest.raises(KeyError) as caught:
        run(path, IDS, E1, 0.05, seqs)
    assert caught.value.args == ("E1",)


def test_current_behaviour_a_table_without_an_id_column_raises_key_error(write_file, seqs):
    path = write_file("sequence\tE1\n" + "".join(f"{s}\t{v!r}\n" for s, v in zip(seqs, E1, strict=True)))
    with pytest.raises(KeyError) as caught:
        run(path, IDS, E1, 0.05, seqs)
    assert caught.value.args == ("id",)
