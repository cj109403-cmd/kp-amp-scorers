"""From model outputs to the E1 score: BMF head, snapshot average and the frozen reference ruler.

E1 = (z(LoRA snapshot logit) + z(BMF logit)) / 2, where z uses the mean and standard deviation that
were frozen in ``model/reference_stats.json``. E1 is a relative score, not a probability.
"""

import numpy as np

SEEDS = (101, 102)  # training seeds of the LoRA checkpoints
SNAP_EPOCHS = (3, 4, 5)  # epochs whose checkpoints are used
ZREF_EPS = 1e-12  # added to the reference std; part of the frozen ruler, do not change


def bmf_decision(params: dict, emb: np.ndarray, b3: np.ndarray) -> np.ndarray:
    """BMF decision function ``[n]`` (a logit, not a probability).

    The float32 features ``[embedding | b3]`` are standardised with the stored scaler arrays
    (float64) and multiplied with the stored coefficients (in their stored dtype). This mirrors
    scikit-learn's ``StandardScaler.transform`` and ``decision_function``; the in-place float32
    arithmetic is deliberate, it reproduces the training-time numbers bit for bit.

    Args:
        params: the arrays of ``model/bmf/bmf_v1.npz``.
        emb: ESM-C block-3 mean-pooled embedding ``[n, 1152]``.
        b3: hand-made features ``[n, 428]``.
    """
    x = np.hstack([np.asarray(emb, dtype=np.float32), np.asarray(b3, dtype=np.float32)])
    x -= np.asarray(params["scaler_mean"], dtype=np.float64)
    x /= np.asarray(params["scaler_scale"], dtype=np.float64)
    coef = np.asarray(params["coef"], dtype=np.float64).astype(str(params["coef_dtype"]))
    intercept = np.asarray(params["intercept"], dtype=np.float64).astype(str(params["intercept_dtype"]))
    return (x @ coef.T + intercept).reshape(-1)


def mean_snapshot_logits(logits: dict) -> np.ndarray:
    """Average the six LoRA checkpoints: mean over the two seeds per epoch, then over the epochs.

    ``logits`` maps ``(seed, epoch)`` to the logit vector of that checkpoint.
    """
    per_seed = [np.stack([np.asarray(logits[(seed, e)], dtype=np.float64) for e in SNAP_EPOCHS]) for seed in SEEDS]
    return np.mean(per_seed, axis=0).mean(0)


def z_ref(values, stats: dict) -> np.ndarray:
    """z-score on the frozen reference ruler; ``stats`` is the ``lora`` or ``bmf`` entry of the ruler."""
    return (np.asarray(values, dtype=np.float64) - stats["mean"]) / (stats["std"] + ZREF_EPS)


def e1_score(lora: np.ndarray, bmf: np.ndarray, ruler: dict) -> np.ndarray:
    """E1 from the LoRA snapshot logit and the BMF logit, both read on the frozen ruler."""
    return (z_ref(lora, ruler["lora"]) + z_ref(bmf, ruler["bmf"])) / 2
