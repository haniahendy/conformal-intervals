"""Closed-form ridge regression with an intercept, standardised features, numpy only."""
import numpy as np


class Ridge:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.mu_ = None
        self.sd_ = None
        self.w_ = None
        self.b_ = None

    def _scale(self, X):
        return (X - self.mu_) / self.sd_

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = self._scale(X)
        n, p = Z.shape
        A = Z.T @ Z + self.alpha * np.eye(p)
        self.w_ = np.linalg.solve(A, Z.T @ (y - y.mean()))
        self.b_ = float(y.mean())
        return self

    def predict(self, X):
        Z = self._scale(np.asarray(X, dtype=float))
        return Z @ self.w_ + self.b_

    def hat_diagonal(self, X):
        """Leverage of each training row, used by jackknife+ (the ridge hat matrix shortcut)."""
        Z = self._scale(np.asarray(X, dtype=float))
        A_inv = np.linalg.inv(Z.T @ Z + self.alpha * np.eye(Z.shape[1]))
        return np.einsum("ij,jk,ik->i", Z, A_inv, Z)

    def clone(self):
        return Ridge(self.alpha)
