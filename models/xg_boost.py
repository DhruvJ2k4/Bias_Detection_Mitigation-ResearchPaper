"""
Gradient boosting, written by hand
----------------------------------
Many small trees, each one fitted to what the trees before it still get wrong.
Binary classification with logistic loss, in plain NumPy.
"""

from typing import List, Optional

import numpy as np


class ResidualTree:
    """
    A small tree that predicts a number, not a class.

    `gradient` is how far off each prediction is (label minus probability), and
    `hessian` is how much that prediction can still move (p * (1 - p)). Each leaf
    answers with the step that corrects its own samples best: sum(g) / sum(h).
    """

    def __init__(self, max_depth: int, min_samples_split: int):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.value = 0.0
        self.feature: Optional[int] = None
        self.threshold = 0.0
        self.left: Optional["ResidualTree"] = None
        self.right: Optional["ResidualTree"] = None

    def fit(self, X: np.ndarray, gradient: np.ndarray, hessian: np.ndarray) -> "ResidualTree":
        total_g, total_h = gradient.sum(), hessian.sum() + 1e-12
        self.value = total_g / total_h
        if self.max_depth == 0 or len(X) < self.min_samples_split:
            return self

        best_gain = 1e-12
        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            left_g = np.cumsum(gradient[order])[:-1]
            left_h = np.cumsum(hessian[order])[:-1] + 1e-12
            gain = (
                left_g**2 / left_h
                + (total_g - left_g) ** 2 / (total_h - left_h + 1e-12)
                - total_g**2 / total_h
            )
            gain[values[1:] == values[:-1]] = -np.inf  # equal values can't be separated
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                self.feature, self.threshold = feature, (values[i] + values[i + 1]) / 2

        if self.feature is not None:
            goes_left = X[:, self.feature] < self.threshold
            self.left = ResidualTree(self.max_depth - 1, self.min_samples_split).fit(
                X[goes_left], gradient[goes_left], hessian[goes_left])
            self.right = ResidualTree(self.max_depth - 1, self.min_samples_split).fit(
                X[~goes_left], gradient[~goes_left], hessian[~goes_left])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.feature is None:
            return np.full(len(X), self.value)
        goes_left = X[:, self.feature] < self.threshold
        out = np.empty(len(X))
        out[goes_left] = self.left.predict(X[goes_left])
        out[~goes_left] = self.right.predict(X[~goes_left])
        return out


class GradientBoostingClassifier:
    """
    Parameters
    ----------
    n_estimators : number of trees
    learning_rate : how much of each tree's correction to use
    max_depth : depth of each tree
    min_samples_split : fewest samples a node needs before it may split
    """

    def __init__(self, n_estimators: int = 50, learning_rate: float = 0.1,
                 max_depth: int = 3, min_samples_split: int = 2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees: List[ResidualTree] = []

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifier":
        """y must be 0 or 1."""
        base_rate = np.mean(y)
        self.start = np.log(base_rate / (1 - base_rate + 1e-12))  # everyone starts at the average
        score = np.full(len(y), self.start)
        for _ in range(self.n_estimators):
            p = self._sigmoid(score)
            tree = ResidualTree(self.max_depth, self.min_samples_split).fit(X, y - p, p * (1 - p))
            score += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of the positive class."""
        score = np.full(len(X), self.start)
        for tree in self.trees:
            score += self.learning_rate * tree.predict(X)
        return self._sigmoid(score)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)
