"""Cross-validation settings, the evaluated model and its scores."""

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TypedDict

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FloatArray

METRIC_LABELS = {"accuracy": "accuracy",  # scikit-learn name -> plain text
                 "balanced_accuracy": "balanced accuracy",
                 "f1_macro": "macro F1"}


def model(dim: int | None, k: int) -> Pipeline:
    """Return ``StandardScaler -> PCA(dim) -> k-NN(k)``; no PCA if ``None``."""
    reducer = "passthrough" if dim is None else PCA(dim)
    return Pipeline([("scale", StandardScaler()), ("pca", reducer),
                     ("knn", KNeighborsClassifier(k))])


@dataclass(frozen=True)
class CrossValidation:
    """Repeated stratified ``folds``-fold split scored by ``metric``."""

    folds: int
    repeats: int
    seed: int
    metric: str

    @cached_property
    def splitter(self) -> RepeatedStratifiedKFold:
        """Return the splitter; every ``split`` call gives the same folds."""
        return RepeatedStratifiedKFold(n_splits=self.folds,
                                       n_repeats=self.repeats,
                                       random_state=self.seed)


@dataclass(frozen=True)
class FoldScores:
    """Scores of all test folds, shape ``(repeats, folds)``."""

    splits: FloatArray

    @property
    def mean(self) -> float:
        """Return the mean score over all test folds."""
        return float(np.mean(self.splits))

    @property
    def std(self) -> float:
        """Return the sample standard deviation of the fold scores."""
        return float(np.std(self.splits, ddof=1))

    @property
    def se(self) -> float:
        """Return the standard error of a single ``folds``-fold estimate.

        Repeats reuse the same samples, so they do not shrink it further.
        """
        return self.std / math.sqrt(self.splits.shape[1])


class ScoreSummary(TypedDict):
    """Key results of ``Score``."""

    dim: int | None
    k: int
    mean: float
    std: float
    se: float


@dataclass(frozen=True)
class Score(FoldScores):
    """Test scores of one ``(dim, k)`` pair; no PCA if ``dim`` is ``None``."""

    dim: int | None
    k: int

    def summary(self) -> ScoreSummary:
        """Return the pair with its mean, std and standard error."""
        return ScoreSummary(dim=self.dim, k=self.k, mean=self.mean,
                            std=self.std, se=self.se)
