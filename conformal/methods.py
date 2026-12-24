"""Split conformal, jackknife+ and CV+ prediction intervals for regression.

All three are distribution-free: with exchangeable data and a fixed alpha they cover the truth at least 1 - alpha of
the time on average over calibration and test points. That "on average" is the part the README is honest about.
"""
import numpy as np


def _q_level(alpha, n):
    return min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)


def _q_level_low(alpha, n):
    return max(0.0, np.floor(alpha * (n + 1)) / n)


def split_conformal(model, X_train, y_train, X_test, alpha=0.1):
    """Fit on half the training data, calibrate on the other half, widen the point prediction by the residual quantile."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    cut = len(X_train) // 2
    fit = model.clone().fit(X_train[:cut], y_train[:cut])
    resid = np.abs(y_train[cut:] - fit.predict(X_train[cut:]))
    q = np.quantile(resid, _q_level(alpha, len(resid)), method="higher")
    point = fit.predict(X_test)
    return point - q, point + q


def jackknife_plus(model, X_train, y_train, X_test, alpha=0.1):
    """Leave-one-out intervals, with each test point's interval built from the LOO predictions near it.

    Uses the ridge leverage shortcut instead of refitting n times: mu_{-i}(x) = mu(x) + h_i(x)/(1 - h_ii) * resid_i.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    fit = model.clone().fit(X_train, y_train)
    pred_train = fit.predict(X_train)
    resid = y_train - pred_train
    h_ii = fit.hat_diagonal(X_train)

    Z = fit._scale(X_train)
    A_inv = np.linalg.inv(Z.T @ Z + fit.alpha * np.eye(Z.shape[1]))
    Zt = fit._scale(X_test)
    h_test = Zt @ A_inv @ Z.T                      # (n_test, n_train)

    pred_test = fit.predict(X_test)
    mu_loo = pred_test[:, None] - h_test * (resid / np.clip(1 - h_ii, 1e-6, None))[None, :]
    abs_resid = np.abs(resid)[None, :]
    lower = np.quantile(mu_loo - abs_resid, _q_level_low(alpha, len(resid)), axis=1, method="lower")
    upper = np.quantile(mu_loo + abs_resid, _q_level(alpha, len(resid)), axis=1, method="higher")
    return lower, upper


def cv_plus(model, X_train, y_train, X_test, alpha=0.1, folds=5, seed=0):
    """K-fold version: every test point is scored against every fold's predictions and residuals."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    n = len(X_train)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    chunks = np.array_split(order, folds)

    pred_train = np.zeros((folds, n))
    pred_test = np.zeros((folds, len(X_test)))
    for k, idx in enumerate(chunks):
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        m = model.clone().fit(X_train[mask], y_train[mask])
        pred_train[k] = m.predict(X_train)
        pred_test[k] = m.predict(X_test)

    resid = y_train[None, :] - pred_train
    abs_resid = np.abs(resid)
    lower = np.empty(len(X_test))
    upper = np.empty(len(X_test))
    for j in range(len(X_test)):
        # stack this test point's prediction from each fold against every fold's residuals
        mu = np.repeat(pred_test[:, j][:, None], n, axis=1)
        lower[j] = np.quantile(mu - abs_resid, _q_level_low(alpha, n), method="lower")
        upper[j] = np.quantile(mu + abs_resid, _q_level(alpha, n), method="higher")
    return lower, upper
