"""Distribution-free prediction intervals for regression, in numpy only.

Three methods, all with the same interface:

    model = Ridge(alpha=1.0).fit(X, y)
    lo, hi = split_conformal(model, X_train, y_train, X_test, alpha=0.1)
    lo, hi = jackknife_plus(model, X_train, y_train, X_test, alpha=0.1)
    lo, hi = cv_plus(model, X_train, y_train, X_test, alpha=0.1, folds=5)

`alpha` is the miscoverage rate: alpha=0.1 asks for 90% intervals. Coverage is marginal over the calibration and
test data under exchangeability, which is the assumption the README is honest about.
"""
from .methods import cv_plus, jackknife_plus, split_conformal
from .metrics import coverage, mean_width, winkler
from .ridge import Ridge

__all__ = ["Ridge", "split_conformal", "jackknife_plus", "cv_plus", "coverage", "mean_width", "winkler"]
