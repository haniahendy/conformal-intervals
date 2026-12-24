"""Tests for the interval methods, the metrics, and the one assumption that matters."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from conformal import Ridge, coverage, cv_plus, jackknife_plus, mean_width, split_conformal, winkler  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  <- {detail}"))
    if not cond:
        failures.append(name)


rng = np.random.default_rng(0)
X = rng.normal(size=(1500, 4))
w = np.array([1.5, -2.0, 0.5, 1.0])
y = X @ w + rng.normal(scale=0.8, size=1500)
Xtr, ytr, Xte, yte = X[:1000], y[:1000], X[1000:], y[1000:]

for name, fn in (("split", split_conformal), ("jackknife+", jackknife_plus), ("cv+", cv_plus)):
    lo, hi = fn(Ridge(1.0), Xtr, ytr, Xte, alpha=0.1)
    cov = coverage(yte, lo, hi)
    check(f"{name} coverage near 90%", 0.86 <= cov <= 0.94, round(cov, 3))
    check(f"{name} intervals are ordered", bool(np.all(lo <= hi)))

lo90, hi90 = split_conformal(Ridge(1.0), Xtr, ytr, Xte, alpha=0.1)
lo50, hi50 = split_conformal(Ridge(1.0), Xtr, ytr, Xte, alpha=0.5)
check("lower alpha gives wider intervals", mean_width(lo50, hi50) < mean_width(lo90, hi90))

lo_small, hi_small = split_conformal(Ridge(1.0), Xtr[:200], ytr[:200], Xte, alpha=0.1)
lo_big, hi_big = split_conformal(Ridge(1.0), Xtr[:900], ytr[:900], Xte, alpha=0.1)
check("a bigger calibration set narrows the interval", mean_width(lo_big, hi_big) < mean_width(lo_small, hi_small),
      f"{mean_width(lo_big, hi_big):.2f} vs {mean_width(lo_small, hi_small):.2f}")

check("coverage of a perfect interval is 1", coverage([1, 2, 3], [1, 2, 3], [1, 2, 3]) == 1.0)
check("coverage of a missed point is 0", coverage([5], [0], [1]) == 0.0)
check("mean width is the average width", abs(mean_width([0, 0], [2, 4]) - 3.0) < 1e-12)
check("winkler equals width when everything is inside", abs(winkler([1, 1], [0, 0], [2, 2], 0.1) - 2.0) < 1e-12)
check("winkler penalises a miss", winkler([3], [0], [2], 0.1) > mean_width([0], [2]))

# exchangeability broken on purpose: the target has a term that only exists above x0 = 1
y_shift = y + 3.0 * np.clip(X[:, 0] - 1.0, 0, None)
shift = X[:, 0] > 1.0
lo, hi = split_conformal(Ridge(1.0), X[~shift], y_shift[~shift], X[shift], alpha=0.1)
cov_shift = coverage(y_shift[shift], lo, hi)
check("coverage falls under distribution shift", cov_shift < 0.85, round(cov_shift, 3))

# a constant target should give zero-width intervals up to the residual quantile of zero
lo, hi = split_conformal(Ridge(1.0), np.ones((200, 2)), np.zeros(200), np.ones((10, 2)), alpha=0.1)
check("constant target gives zero-width intervals", abs(mean_width(lo, hi)) < 1e-9)

print()
if failures:
    print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
    sys.exit(1)
print("all checks passed")
