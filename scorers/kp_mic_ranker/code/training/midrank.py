import numpy as np

def robust_midrank(reference, scores):
    """Treat a training anchor and its floating-point representation as a tie."""
    absolute_tolerance = 1e-10
    left = np.searchsorted(reference, scores - absolute_tolerance, side='left')
    right = np.searchsorted(reference, scores + absolute_tolerance, side='right')
    return (left + right) / (2 * len(reference))
