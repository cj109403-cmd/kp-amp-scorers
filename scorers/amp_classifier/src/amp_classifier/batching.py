"""Order in which sequences are grouped into GPU batches."""

import numpy as np


def check_batch_size(batch: int) -> None:
    """Refuse a batch size below 1.

    Raises:
        ValueError: if ``batch`` is less than 1 (``range`` would not step through the sequences, or would
            not reach any of them).
    """
    if batch < 1:
        raise ValueError(f"batch size must be >= 1, got {batch}")


def order_index(seqs: list[str], order: str) -> np.ndarray:
    """Indices that put ``seqs`` in the order in which they are fed to the model.

    ``"sorted"``: by (length, sequence), so that the batch composition, and with it the last digits
    of the bf16 result, does not depend on the row order of the input (default). ``"given"``: file order.
    """
    n = len(seqs)
    if order == "given":
        return np.arange(n)
    if order == "sorted":
        return np.array(sorted(range(n), key=lambda i: (len(seqs[i]), seqs[i])), dtype=np.int64)
    raise ValueError("unknown order " + str(order))
