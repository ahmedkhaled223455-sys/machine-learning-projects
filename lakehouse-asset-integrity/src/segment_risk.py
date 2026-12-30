"""Risk model and metrics, from scratch in NumPy (no sklearn).

L2-regularized logistic regression with standardization fit on training rows only,
plus the metrics an integrity team actually uses: ROC-AUC, and recall/precision
under a dig budget (the top-k riskiest segments get excavated).
"""
from __future__ import annotations

import numpy as np


class RiskModel:
    def __init__(self, l2: float = 1.0, lr: float = 0.1, epochs: int = 3000):
        self.l2, self.lr, self.epochs = l2, lr, epochs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RiskModel":
        X = np.asarray(X, float)
        self.median_ = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.median_, X)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        n, d = Z.shape
        self.w_, self.b_ = np.zeros(d), np.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))
        for _ in range(self.epochs):
            p = _sigmoid(Z @ self.w_ + self.b_)
            g = p - y
            self.w_ -= self.lr * (Z.T @ g / n + self.l2 * self.w_ / n)
            self.b_ -= self.lr * g.mean()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        X = np.where(np.isnan(X), self.median_, X)
        return _sigmoid(((X - self.mu_) / self.sd_) @ self.w_ + self.b_)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney U formulation with average ranks for ties."""
    y = np.asarray(y)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def budget_metrics(y: np.ndarray, score: np.ndarray, budget_frac: float) -> dict:
    """Recall and precision if the top `budget_frac` of segments are dug."""
    k = max(1, int(round(budget_frac * len(y))))
    top = np.argsort(-np.asarray(score), kind="mergesort")[:k]
    hits = int(np.asarray(y)[top].sum())
    return {"budget_frac": budget_frac, "digs": k, "hits": hits,
            "recall": hits / max(1, int(np.sum(y))), "precision": hits / k}


def stratified_split(y: np.ndarray, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    idx_tr, idx_te = [], []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_te = int(round(test_frac * len(idx)))
        idx_te.extend(idx[:n_te]); idx_tr.extend(idx[n_te:])
    return np.array(sorted(idx_tr)), np.array(sorted(idx_te))
