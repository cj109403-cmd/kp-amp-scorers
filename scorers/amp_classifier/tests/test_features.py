"""The 428 hand-made features: known answers worked out by hand, shapes, column order."""

import math
from pathlib import Path

import numpy as np
import pytest

from amp_classifier import features
from amp_classifier.alphabet import AA20, AA_INDEX, AA_SET
from amp_classifier.features import (
    B3_MAXLEN,
    EISENBERG,
    EISENBERG_VECTOR,
    MOMENT_ANGLES,
    N_B3_FEATURES,
    aa_composition,
    b3_features,
    dipeptide_composition,
    encode_residues,
    hydrophobic_moment,
    physchem,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def encode(seqs, maxlen=12):
    return encode_residues(seqs, maxlen)[0]


# ---------------------------------------------------------------- alphabet


def test_alphabet_is_the_20_standard_letters_in_one_letter_code_order():
    assert AA20 == "ACDEFGHIKLMNPQRSTVWY"
    assert frozenset(AA20) == AA_SET
    assert len(AA_SET) == 20
    assert {aa: k for k, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")} == AA_INDEX


def test_constants_are_the_frozen_ones():
    assert (B3_MAXLEN, N_B3_FEATURES, MOMENT_ANGLES) == (100, 428, (100, 160, 180))
    assert N_B3_FEATURES == 20 + 400 + 4 + 3 + 1


def test_eisenberg_scale_follows_the_alphabet_order():
    assert len(EISENBERG) == 20
    assert EISENBERG_VECTOR.dtype == np.float64
    for aa, value in {"A": 0.62, "R": -2.53, "I": 1.38, "K": -1.50, "D": -0.90, "W": 0.81}.items():
        assert EISENBERG[aa] == value
        assert EISENBERG_VECTOR[AA20.index(aa)] == value
    assert EISENBERG_VECTOR[AA20.index("R")] == -2.53


# ---------------------------------------------------------------- encode_residues


def test_encode_residues_known_answer():
    codes, lengths = encode_residues(["ACD", "Y"], 5)
    assert codes.tolist() == [[0, 1, 2, -1, -1], [19, -1, -1, -1, -1]]
    assert lengths.tolist() == [3, 1]
    assert codes.dtype == np.int8
    assert lengths.dtype == np.int32


def test_encode_residues_cuts_at_maxlen_but_reports_the_full_length():
    codes, lengths = encode_residues(["A" * 4 + "C" * 3], 5)
    assert codes.tolist() == [[0, 0, 0, 0, 1]]
    assert lengths.tolist() == [7]


def test_encode_residues_marks_unknown_letters_and_empty_rows_with_minus_one():
    codes, lengths = encode_residues(["AxB*Z", "", "aU"], 6)
    assert codes.tolist() == [[0, -1, -1, -1, -1, -1], [-1] * 6, [-1] * 6]
    assert lengths.tolist() == [5, 0, 2]


def test_encode_residues_of_nothing_has_the_right_shape():
    codes, lengths = encode_residues([], 100)
    assert codes.shape == (0, 100)
    assert lengths.shape == (0,)


# ---------------------------------------------------------------- composition


def test_composition_of_a_tiny_sequence():
    composition = aa_composition(encode(["AACD"]))
    assert composition.shape == (1, 20)
    assert composition.dtype == np.float64
    expected = np.zeros(20)
    expected[AA20.index("A")], expected[AA20.index("C")], expected[AA20.index("D")] = 0.5, 0.25, 0.25
    assert composition[0].tolist() == expected.tolist()


def test_composition_ignores_padding_and_unknown_letters():
    composition = aa_composition(encode(["AXA", "XXX", ""]))
    assert composition[0, AA20.index("A")] == 1.0
    assert composition[1:].tolist() == np.zeros((2, 20)).tolist()


def test_composition_of_valid_rows_sums_to_one(peptides):
    seqs = peptides(30, 8, 50, seed=11)
    assert aa_composition(encode(seqs, 50)).sum(1) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- dipeptides


def test_dipeptide_column_is_20_times_first_plus_second():
    result = dipeptide_composition(encode(["ACDA"]))
    assert result.shape == (1, 400)
    assert result.dtype == np.float64
    # AC = 20*0+1, CD = 20*1+2, DA = 20*2+0, one third each
    assert np.flatnonzero(result[0]).tolist() == [1, 22, 40]
    assert result[0, [1, 22, 40]].tolist() == pytest.approx([1 / 3] * 3)


def test_every_ordered_pair_lands_in_its_own_column():
    pairs = [first + second for first in AA20 for second in AA20]
    result = dipeptide_composition(encode(pairs, 2))
    assert result.tolist() == np.eye(400).tolist()
    assert [20 * AA_INDEX[p[0]] + AA_INDEX[p[1]] for p in pairs] == list(range(400))


def test_dipeptide_of_a_homopolymer_is_one_in_column_zero():
    result = dipeptide_composition(encode(["AAAAA"]))
    assert result[0, 0] == 1.0
    assert result.sum() == 1.0


def test_unknown_letters_break_the_pairs_they_touch():
    result = dipeptide_composition(encode(["AXAC", "AX", "A", ""]))
    assert np.flatnonzero(result[0]).tolist() == [1]
    assert result[0, 1] == 1.0
    assert result[1:].tolist() == np.zeros((3, 400)).tolist()


def test_dipeptide_ignores_padding():
    assert dipeptide_composition(encode(["AC"], 10))[0, 1] == 1.0


def test_dipeptide_rows_do_not_influence_each_other(peptides):
    seqs = peptides(8, 8, 30, seed=12)
    together = dipeptide_composition(encode(seqs, 30))
    for k, seq in enumerate(seqs):
        assert together[k].tolist() == dipeptide_composition(encode([seq], 30))[0].tolist()


# ---------------------------------------------------------------- hydrophobic moment


def test_moment_of_two_residues_at_180_degrees():
    # positions 0 and 1 are 180 degrees apart: |h0 - h1| / 2, with A = 0.62 and R = -2.53
    assert hydrophobic_moment(encode(["AR"]), 180) == pytest.approx([(0.62 + 2.53) / 2], abs=1e-12)


def test_moment_of_two_residues_at_0_and_90_degrees():
    codes = encode(["AR"])
    assert hydrophobic_moment(codes, 0) == pytest.approx([abs(0.62 - 2.53) / 2], abs=1e-12)
    assert hydrophobic_moment(codes, 90) == pytest.approx([math.hypot(0.62, 2.53) / 2], abs=1e-12)


def test_moment_does_not_count_padding():
    padded = hydrophobic_moment(encode(["AR"], 40), 180)
    assert padded == pytest.approx(hydrophobic_moment(encode(["AR"], 2), 180), abs=1e-12)


def test_moment_of_one_residue_is_its_scale_value():
    assert hydrophobic_moment(encode(["R"]), 100) == pytest.approx([2.53], abs=1e-12)


def test_unknown_letter_keeps_its_position_but_adds_nothing():
    # A at 0 degrees, X at 180 (skipped), R at 360: h_A + h_R = -1.91, over two known residues
    assert hydrophobic_moment(encode(["AXR"]), 180) == pytest.approx([1.91 / 2], abs=1e-12)


def test_moment_of_a_row_without_known_residues_is_zero():
    assert hydrophobic_moment(encode(["XXX", ""]), 100).tolist() == [0.0, 0.0]


# ---------------------------------------------------------------- physchem (Biopython)


@pytest.fixture
def bio():
    import Bio  # a hard dependency of the package: a broken install must fail these tests, not skip them

    return Bio


def test_physchem_shape_and_column_order(bio):
    result = physchem(["ILKD", "KKKKKKKK"])
    assert result.shape == (2, 4)
    assert result.dtype == np.float64
    charge, gravy, isoelectric_point, aromaticity = result[1]
    assert charge > 0
    assert gravy == pytest.approx(-3.9)
    assert isoelectric_point > 10
    assert aromaticity == 0.0


def test_gravy_is_the_mean_kyte_doolittle_value(bio):
    # I 4.5, L 3.8, K -3.9, D -3.5 and A 1.8, G -0.4, K -3.9
    gravy = physchem(["ILKD", "AGK"])[:, 1]
    assert gravy[0] == pytest.approx((4.5 + 3.8 - 3.9 - 3.5) / 4)
    assert gravy[1] == pytest.approx((1.8 - 0.4 - 3.9) / 3)


def test_aromaticity_is_the_share_of_f_w_y(bio):
    assert physchem(["FWYAAAAA", "AAAAAAAA", "FFFFFFFF"])[:, 3].tolist() == pytest.approx([3 / 8, 0.0, 1.0])


def test_charge_and_isoelectric_point_follow_lysine_and_aspartate(bio):
    lysines, aspartates = physchem(["KKKKKKKK", "DDDDDDDD"])
    assert lysines[0] > 5
    assert aspartates[0] < -5
    assert lysines[2] > 10
    assert aspartates[2] < 4


# ---------------------------------------------------------------- b3_features


def stand_in_physchem(calls):
    def fake(seqs):
        calls.append(list(seqs))
        k = np.arange(len(seqs), dtype=np.float64)
        return np.column_stack([100 + k, 200 + k, 300 + k, 400 + k])

    return fake


def test_b3_layout_with_a_stand_in_for_physchem(monkeypatch, peptides):
    seqs = peptides(5, 8, 50, seed=21)
    monkeypatch.setattr(features, "physchem", stand_in_physchem([]))
    x = b3_features(seqs)
    codes, lengths = encode_residues(seqs, B3_MAXLEN)
    assert x.shape == (5, 428)
    assert x.dtype == np.float32
    assert x[:, :20].tolist() == aa_composition(codes).astype(np.float32).tolist()
    assert x[:, 20:420].tolist() == dipeptide_composition(codes).astype(np.float32).tolist()
    assert x[:, 420].tolist() == [100, 101, 102, 103, 104]  # net charge
    assert x[:, 421].tolist() == [200, 201, 202, 203, 204]  # GRAVY
    assert x[:, 422].tolist() == [300, 301, 302, 303, 304]  # isoelectric point
    assert x[:, 423].tolist() == [400, 401, 402, 403, 404]  # aromaticity
    for column, angle in zip((424, 425, 426), (100, 160, 180), strict=True):
        assert x[:, column].tolist() == hydrophobic_moment(codes, angle).astype(np.float32).tolist()
    assert x[:, 427].tolist() == lengths.astype(np.float32).tolist()


def test_physchem_is_evaluated_once_for_all_sequences(monkeypatch, peptides):
    seqs = peptides(7, 8, 30, seed=22)
    calls = []
    monkeypatch.setattr(features, "physchem", stand_in_physchem(calls))
    b3_features(seqs)
    assert calls == [seqs]


def test_b3_of_no_sequences_is_an_empty_matrix(monkeypatch):
    monkeypatch.setattr(features, "physchem", stand_in_physchem([]))
    x = b3_features([])
    assert (x.shape, x.dtype) == ((0, 428), np.float32)


def test_only_the_first_100_residues_enter_but_the_length_column_is_the_full_length(monkeypatch):
    long_one = "A" * 100 + "C" * 30
    monkeypatch.setattr(features, "physchem", stand_in_physchem([]))
    x = b3_features([long_one])
    assert x[0, AA20.index("A")] == 1.0
    assert x[0, AA20.index("C")] == 0.0
    assert x[0, 427] == 130.0


def test_b3_with_biopython_is_finite_and_each_row_is_independent(bio, peptides):
    seqs = peptides(6, 8, 50, seed=23)
    together = b3_features(seqs)
    assert together.shape == (6, 428)
    assert together.dtype == np.float32
    assert np.isfinite(together).all()
    for k in (0, 3, 5):
        assert b3_features([seqs[k]])[0].tolist() == together[k].tolist()


def test_b3_physchem_columns_are_the_float32_biopython_values(bio, peptides):
    seqs = peptides(4, 8, 50, seed=24)
    assert b3_features(seqs)[:, 420:424].tolist() == physchem(seqs).astype(np.float32).tolist()


def test_b3_runs_on_the_example_input(bio):
    text = (EXAMPLES / "example_input.fasta").read_text(encoding="utf-8")
    seqs = [line for line in text.splitlines() if line and not line.startswith(">")]
    x = b3_features(seqs)
    assert x.shape == (len(seqs), 428)
    assert np.isfinite(x).all()
    assert x[:, 427].tolist() == [len(s) for s in seqs]


# ---------------------------------------------------------------- the whole Eisenberg scale


# the published Eisenberg consensus scale, written out letter by letter in the order of "ACDEFGHIKLMNPQRSTVWY"
EISENBERG_PUBLISHED = {
    "A": 0.62,
    "C": 0.29,
    "D": -0.90,
    "E": -0.74,
    "F": 1.19,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "K": -1.50,
    "L": 1.06,
    "M": 0.64,
    "N": -0.78,
    "P": 0.12,
    "Q": -0.85,
    "R": -2.53,
    "S": -0.18,
    "T": -0.05,
    "V": 1.08,
    "W": 0.81,
    "Y": 0.26,
}


def test_eisenberg_scale_is_the_published_value_for_every_one_of_the_20_letters():
    assert "".join(EISENBERG_PUBLISHED) == "ACDEFGHIKLMNPQRSTVWY"
    assert EISENBERG == EISENBERG_PUBLISHED
    assert EISENBERG_VECTOR.tolist() == list(EISENBERG_PUBLISHED.values())


def test_a_single_residue_has_a_moment_equal_to_the_size_of_its_eisenberg_value():
    # one residue sits at angle 0 whatever the rotation per residue is, so its moment is |h| / 1
    for angle in MOMENT_ANGLES:
        moments = hydrophobic_moment(encode(list(AA20), 1), angle)
        assert moments.tolist() == [abs(EISENBERG_PUBLISHED[aa]) for aa in AA20]


# ---------------------------------------------------------------- net charge at pH 7 and isoelectric point, by hand

# pK values of the Bjellqvist set that Biopython's IsoelectricPoint uses, written out so that a change of the
# table, of the pH that is read (7.0) or of the pH range that is searched (0-14) shows up here
PK_POSITIVE = {"Nterm": 7.5, "K": 10.0, "R": 12.0, "H": 5.98}
PK_NEGATIVE = {"Cterm": 3.55, "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
PK_FIRST_RESIDUE = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}  # replaces Nterm
PK_LAST_RESIDUE = {"D": 4.55, "E": 4.75}  # replaces Cterm


def hand_net_charge(seq, ph):
    """Net charge from the Henderson-Hasselbalch share of every titratable site."""
    positive, negative = dict(PK_POSITIVE), dict(PK_NEGATIVE)
    positive["Nterm"] = PK_FIRST_RESIDUE.get(seq[0], positive["Nterm"])
    negative["Cterm"] = PK_LAST_RESIDUE.get(seq[-1], negative["Cterm"])
    charge = 0.0
    for site, pk in positive.items():
        charge += (1 if site == "Nterm" else seq.count(site)) / (1 + 10 ** (ph - pk))
    for site, pk in negative.items():
        charge -= (1 if site == "Cterm" else seq.count(site)) / (1 + 10 ** (pk - ph))
    return charge


def hand_isoelectric_point(seq):
    """The pH in 0-14 at which the net charge is zero, by bisection down to 1e-12."""
    low, high = 0.0, 14.0
    for _ in range(60):
        middle = (low + high) / 2
        if hand_net_charge(seq, middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


# sequence, net charge at pH 7 and isoelectric point worked out with the formula above
CHARGE_AND_PI = [
    ("KKKKKKKK", 7.7521, 10.8453),
    ("DDDDDDDD", -8.2278, 3.1840),
    ("RRRRRRRR", 7.7600, 12.8451),
    ("AGKLD", -0.2008, 6.1316),
    ("KLWKKWKKLIK", 5.7541, 10.6993),
    ("ACDEFGHIKLMNPQRSTVWY", -0.1249, 6.7845),
]


@pytest.mark.parametrize(("seq", "charge", "_pi"), CHARGE_AND_PI)
def test_net_charge_at_ph_7_follows_henderson_hasselbalch(bio, seq, charge, _pi):
    got = physchem([seq])[0, 0]
    assert got == pytest.approx(hand_net_charge(seq, 7.0), abs=1e-9)
    assert got == pytest.approx(charge, abs=1e-4)


@pytest.mark.parametrize(("seq", "_charge", "isoelectric_point"), CHARGE_AND_PI)
def test_isoelectric_point_is_the_ph_of_zero_net_charge(bio, seq, _charge, isoelectric_point):
    got = physchem([seq])[0, 2]
    assert got == pytest.approx(hand_isoelectric_point(seq), abs=1e-3)
    assert got == pytest.approx(isoelectric_point, abs=1e-3)


def test_isoelectric_point_is_searched_over_the_whole_range_from_0_to_14(bio):
    short_d, short_r, long_d, long_r = physchem(["D" * 8, "R" * 8, "D" * 50, "R" * 50])[:, 2]
    assert short_d == pytest.approx(3.18, abs=0.005)  # below 4.05, the lower end of Biopython's own default
    assert short_r == pytest.approx(12.85, abs=0.005)  # above 12, the upper end of Biopython's own default
    assert long_d == pytest.approx(2.357, abs=0.002)
    assert long_r == pytest.approx(13.690, abs=0.002)  # the longest valid input still has a pI below 14
