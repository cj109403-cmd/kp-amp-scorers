"""From model outputs to the E1 score: BMF head, snapshot average, frozen reference ruler."""

import copy

import numpy as np
import pytest

from amp_classifier.scoring import (
    SEEDS,
    SNAP_EPOCHS,
    ZREF_EPS,
    bmf_decision,
    e1_score,
    mean_snapshot_logits,
    z_ref,
)

RULER = {"lora": {"mean": 1.0, "std": 2.0}, "bmf": {"mean": -1.0, "std": 0.5}}


def test_frozen_constants():
    assert SEEDS == (101, 102)
    assert SNAP_EPOCHS == (3, 4, 5)
    assert ZREF_EPS == 1e-12


# ---------------------------------------------------------------- bmf_decision


def reference_decision(params, emb, b3):
    """The documented recipe written out step by step, with the dtypes that the stored model implies."""
    x = np.concatenate([np.asarray(emb, dtype=np.float32), np.asarray(b3, dtype=np.float32)], axis=1)
    x = (x.astype(np.float64) - params["scaler_mean"]).astype(np.float32)
    x = (x.astype(np.float64) / params["scaler_scale"]).astype(np.float32)
    coef = params["coef"].astype(str(params["coef_dtype"]))
    intercept = params["intercept"].astype(str(params["intercept_dtype"]))
    return (x @ coef.T + intercept).reshape(-1)


def features_for(n, n_emb=6, n_b3=4, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n_emb)).astype(np.float32), rng.normal(size=(n, n_b3)).astype(np.float32)


def test_bmf_decision_by_hand():
    params = {
        "scaler_mean": np.array([1.0, 2.0]),
        "scaler_scale": np.array([2.0, 4.0]),
        "coef": np.array([[3.0, 5.0]]),
        "coef_dtype": np.array("float32"),
        "intercept": np.array([0.5]),
        "intercept_dtype": np.array("float32"),
    }
    emb, b3 = np.array([[3.0], [1.0]], dtype=np.float32), np.array([[6.0], [2.0]], dtype=np.float32)
    # row 0 standardises to (1, 1): 3 + 5 + 0.5; row 1 to (0, 0): the intercept
    assert bmf_decision(params, emb, b3).tolist() == [8.5, 0.5]


def test_bmf_decision_float32_matches_the_step_by_step_recipe(bmf_params):
    params = bmf_params(6, 4, seed=3, dtype="float32")
    emb, b3 = features_for(25)
    result = bmf_decision(params, emb, b3)
    assert result.dtype == np.float32
    assert result.shape == (25,)
    assert result.tolist() == reference_decision(params, emb, b3).tolist()


def test_bmf_decision_float64_coefficients_give_a_float64_result(bmf_params):
    params = bmf_params(6, 4, seed=4, dtype="float64")
    emb, b3 = features_for(25)
    result = bmf_decision(params, emb, b3)
    assert result.dtype == np.float64
    assert result.tolist() == reference_decision(params, emb, b3).tolist()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bmf_decision_is_close_to_a_plain_float64_calculation(bmf_params, dtype):
    params = bmf_params(6, 4, seed=5, dtype=dtype)
    emb, b3 = features_for(40)
    x = np.hstack([emb, b3]).astype(np.float64)
    plain = ((x - params["scaler_mean"]) / params["scaler_scale"]) @ params["coef"].ravel() + params["intercept"][0]
    assert bmf_decision(params, emb, b3) == pytest.approx(plain, rel=1e-4, abs=1e-5)


def test_bmf_decision_does_not_modify_its_inputs(bmf_params):
    params = bmf_params(6, 4, seed=6)
    emb, b3 = features_for(10)
    before = copy.deepcopy((params, emb, b3))
    bmf_decision(params, emb, b3)
    assert emb.tolist() == before[1].tolist()
    assert b3.tolist() == before[2].tolist()
    assert params.keys() == before[0].keys()
    for key, value in before[0].items():
        assert np.array_equal(params[key], value), key


def test_bmf_decision_converts_other_input_dtypes_to_float32(bmf_params):
    params = bmf_params(6, 4, seed=7)
    emb, b3 = features_for(10)
    result = bmf_decision(params, emb.astype(np.float64), b3.astype(np.float64))
    assert result.tolist() == bmf_decision(params, emb, b3).tolist()


def test_bmf_decision_accepts_dtype_names_as_plain_strings_or_0d_arrays(bmf_params):
    params = bmf_params(6, 4, seed=8)
    emb, b3 = features_for(10)
    as_strings = {**params, "coef_dtype": "float32", "intercept_dtype": "float32"}
    assert bmf_decision(as_strings, emb, b3).tolist() == bmf_decision(params, emb, b3).tolist()


def test_bmf_decision_survives_a_round_trip_through_npz(bmf_params, tmp_path):
    params = bmf_params(6, 4, seed=9)
    np.savez(tmp_path / "bmf.npz", **params)
    with np.load(tmp_path / "bmf.npz", allow_pickle=False) as npz:
        loaded = {key: npz[key] for key in npz.files}
    emb, b3 = features_for(10)
    assert bmf_decision(loaded, emb, b3).tolist() == bmf_decision(params, emb, b3).tolist()


def test_bmf_decision_refuses_features_of_the_wrong_width(bmf_params):
    params = bmf_params(6, 4, seed=10)
    emb, b3 = features_for(5)
    with pytest.raises(ValueError):
        bmf_decision(params, emb[:, :5], b3)


# ---------------------------------------------------------------- mean_snapshot_logits


def logits_table(values=None, n=3):
    """{(seed, epoch): vector}; by default the six checkpoints are 1, 2, 4, 8, 16 and 32 (times a ramp)."""
    values = values or [1, 2, 4, 8, 16, 32]
    keys = [(seed, epoch) for seed in SEEDS for epoch in SNAP_EPOCHS]
    ramp = np.arange(1, n + 1, dtype=np.float64)
    return {key: value * ramp for key, value in zip(keys, values, strict=True)}


def test_mean_over_the_six_checkpoints_uses_every_one_equally():
    # 1 + 2 + 4 + 8 + 16 + 32 = 63, over 6
    assert mean_snapshot_logits(logits_table()).tolist() == [10.5, 21.0, 31.5]


def test_the_two_seeds_weigh_the_same_whatever_their_values():
    table = logits_table([0, 0, 0, 6, 6, 6], n=1)
    assert mean_snapshot_logits(table).tolist() == [3.0]


def test_mean_snapshot_logits_against_an_independent_formula():
    rng = np.random.default_rng(12)
    table = {(seed, epoch): rng.normal(size=17) for seed in (101, 102) for epoch in (3, 4, 5)}
    per_epoch = [(table[(101, e)] + table[(102, e)]) / 2 for e in (3, 4, 5)]
    expected = (per_epoch[0] + per_epoch[1] + per_epoch[2]) / 3
    assert mean_snapshot_logits(table) == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_mean_snapshot_logits_returns_float64_for_float32_or_list_input():
    table = {key: np.asarray(value, dtype=np.float32) for key, value in logits_table().items()}
    assert mean_snapshot_logits(table).dtype == np.float64
    as_lists = {key: value.tolist() for key, value in logits_table().items()}
    assert mean_snapshot_logits(as_lists).tolist() == [10.5, 21.0, 31.5]


@pytest.mark.parametrize("missing", [(seed, epoch) for seed in (101, 102) for epoch in (3, 4, 5)])
def test_a_missing_checkpoint_raises_key_error(missing):
    table = logits_table()
    del table[missing]
    with pytest.raises(KeyError) as caught:
        mean_snapshot_logits(table)
    assert caught.value.args == (missing,)


def test_checkpoints_that_are_not_part_of_the_recipe_are_ignored():
    table = logits_table()
    table[(103, 3)] = np.full(3, 1e9)
    table[(101, 6)] = np.full(3, -1e9)
    assert mean_snapshot_logits(table).tolist() == [10.5, 21.0, 31.5]


# ---------------------------------------------------------------- z_ref / e1_score


def test_z_ref_is_the_z_score_on_the_frozen_mean_and_std():
    z = z_ref([3.0, 1.0, -1.0], {"mean": 1.0, "std": 2.0})
    assert z.dtype == np.float64
    assert z == pytest.approx([1.0, 0.0, -1.0], rel=1e-9, abs=1e-12)


def test_z_ref_adds_the_small_constant_to_the_std():
    assert z_ref(1.0, {"mean": 0.0, "std": 0.0}) == pytest.approx(1e12)
    assert z_ref(5.0, {"mean": 3.0, "std": 1.0}) == (5.0 - 3.0) / (1.0 + 1e-12)


def test_z_ref_accepts_float32_arrays_and_lists():
    stats = {"mean": 0.5, "std": 4.0}
    values = np.array([0.25, 8.5, -3.5], dtype=np.float32)
    assert z_ref(values, stats).tolist() == z_ref(values.tolist(), stats).tolist()
    assert z_ref(values, stats).dtype == np.float64


def test_e1_is_the_mean_of_the_two_z_scores():
    # LoRA 3 -> z = 1; BMF 0 -> z = 2; mean 1.5
    assert e1_score(np.array([3.0]), np.array([0.0]), RULER) == pytest.approx([1.5], rel=1e-9)
    # one standard deviation above the LoRA mean and below the BMF mean cancel
    assert e1_score(np.array([3.0]), np.array([-1.5]), RULER) == pytest.approx([0.0], abs=1e-9)


def test_e1_at_the_ruler_means_is_zero():
    assert e1_score(np.array([1.0]), np.array([-1.0]), RULER).tolist() == [0.0]


def test_e1_uses_each_head_with_its_own_ruler_entry():
    lora, bmf = np.array([0.3, 2.5, -1.0]), np.array([1.0, -0.2, 4.0])
    swapped = {"lora": RULER["bmf"], "bmf": RULER["lora"]}
    expected = (z_ref(lora, RULER["lora"]) + z_ref(bmf, RULER["bmf"])) / 2
    assert e1_score(lora, bmf, RULER).tolist() == expected.tolist()
    assert e1_score(lora, bmf, swapped).tolist() != expected.tolist()


def test_e1_of_a_vector_has_one_value_per_peptide():
    lora, bmf = np.linspace(-2, 2, 9), np.linspace(3, -3, 9)
    result = e1_score(lora, bmf, RULER)
    assert result.shape == (9,)
    assert result.dtype == np.float64


# ---------------------------------------------------------------- bit for bit: the order of the operations


def random_checkpoint_table(seed, n=400):
    """Six random logit vectors (one per seed and epoch), each with its own centre and spread."""
    rng = np.random.default_rng(seed)
    return {
        (s, e): rng.normal(loc=rng.uniform(-2, 2), scale=rng.uniform(0.5, 3), size=n)
        for s in (101, 102)
        for e in (3, 4, 5)
    }


def test_mean_snapshot_logits_reproduces_the_documented_order_of_operations_bit_for_bit():
    table = random_checkpoint_table(20261211)
    # documented: for every epoch the mean of the two seeds, then the three epochs added in epoch order, divided by 3
    per_epoch = [(table[(101, e)] + table[(102, e)]) / 2 for e in (3, 4, 5)]
    expected = ((per_epoch[0] + per_epoch[1]) + per_epoch[2]) / 3
    assert mean_snapshot_logits(table).tolist() == expected.tolist()  # exact, no tolerance


def test_the_random_checkpoints_tell_equal_but_differently_ordered_averages_apart():
    # guards the test above: every one of these is the same mean on paper, but not in the last bits
    table = random_checkpoint_table(20261211)
    per_epoch = [(table[(101, e)] + table[(102, e)]) / 2 for e in (3, 4, 5)]
    documented = ((per_epoch[0] + per_epoch[1]) + per_epoch[2]) / 3
    per_seed = [(table[(s, 3)] + table[(s, 4)] + table[(s, 5)]) / 3 for s in (101, 102)]
    others = {
        "epochs first, then seeds": (per_seed[0] + per_seed[1]) / 2,
        "epochs added backwards": ((per_epoch[2] + per_epoch[1]) + per_epoch[0]) / 3,
        "multiplied by a third": ((per_epoch[0] + per_epoch[1]) + per_epoch[2]) * (1 / 3),
        "all six added at once": (sum(table[(s, e)] for s in (101, 102) for e in (3, 4, 5))) / 6,
    }
    for name, values in others.items():
        assert values == pytest.approx(documented, rel=1e-12, abs=1e-12), name
        assert values.tolist() != documented.tolist(), name


def test_e1_score_equals_the_explicit_float64_formula_bit_for_bit():
    ruler = {
        "lora": {"mean": 0.3141592653589793, "std": 1.7320508075688772},
        "bmf": {"mean": -0.5772156649015329, "std": 0.6931471805599453},
    }
    rng = np.random.default_rng(20261212)
    lora, bmf = rng.normal(0.4, 2.0, size=300), rng.normal(-0.5, 3.0, size=300)
    z_lora = (lora - 0.3141592653589793) / (1.7320508075688772 + 1e-12)
    z_bmf = (bmf - -0.5772156649015329) / (0.6931471805599453 + 1e-12)
    assert e1_score(lora, bmf, ruler).tolist() == ((z_lora + z_bmf) / 2).tolist()
    assert z_ref(lora, ruler["lora"]).tolist() == z_lora.tolist()
