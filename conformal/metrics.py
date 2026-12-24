"""Coverage, width and the Winkler (interval) score."""
import numpy as np


def coverage(y, lo, hi):
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi):
    return float(np.mean(np.asarray(hi) - np.asarray(lo)))


def winkler(y, lo, hi, alpha):
    """Interval score: width plus a penalty for each side the truth falls outside."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    width = hi - lo
    below = (lo - y) * (y < lo)
    above = (y - hi) * (y > hi)
    return float(np.mean(width + (2 / alpha) * below + (2 / alpha) * above))
