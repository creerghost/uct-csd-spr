"""Cross-validated grid of PCA dimensions ``D`` and neighbourhoods ``k``."""

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, TypedDict

import numpy as np
from sklearn.model_selection import GridSearchCV

from .component import Component
from .data import FloatArray, WineData
from .validation import CrossValidation, Score, ScoreSummary, model


class GridSummary(TypedDict):
    """Key results of ``GridSearch``."""

    metric: str
    folds: int
    repeats: int
    seed: int
    dims: list[int]
    ks: list[int]
    mean: FloatArray
    se: FloatArray
    baselines: list[ScoreSummary]
    best: ScoreSummary
    simplest: ScoreSummary
    baseline: ScoreSummary
    unscaled: ScoreSummary


@dataclass(frozen=True)
class GridSearch(Component):
    """Score ``D = 2..max_dim`` with odd ``k <= max_k``, and k-NN without PCA.

    Scaler and PCA are refitted on the training part of every fold.  The
    comparisons without PCA are computed only when they are read.
    """

    data: WineData
    cv: CrossValidation
    max_dim: int
    max_k: int

    @property
    def dims(self) -> list[int]:
        """Return the PCA dimensions of the grid."""
        return list(range(2, self.max_dim + 1))

    @property
    def ks(self) -> list[int]:
        """Return the odd neighbourhood sizes of the grid."""
        return list(range(1, self.max_k + 1, 2))

    def _search(self, **steps: list[Any]) -> list[Score]:
        """Return the scores of ``steps`` with every ``k``, by ``D``, ``k``."""
        self._check_bounds()
        search = GridSearchCV(
            model(self.dims[0], 1), {**steps, "knn__n_neighbors": self.ks},
            scoring=self.cv.metric, cv=self.cv.splitter, refit=False,
            error_score="raise", n_jobs=-1).fit(self.data.x, self.data.y)
        res = search.cv_results_
        splits = np.column_stack(
            [res[f"split{i}_test_score"]
             for i in range(self.cv.folds * self.cv.repeats)])
        scores = [Score(np.asarray(s, np.float64).reshape(self.cv.repeats,
                                                          self.cv.folds),
                        p.get("pca__n_components"), p["knn__n_neighbors"])
                  for p, s in zip(res["params"], splits)]
        return sorted(scores, key=lambda s: (s.dim or 0, s.k))

    @cached_property
    def scores(self) -> list[Score]:
        """Return the PCA pairs ordered by ``D``, then ``k``."""
        return self._search(pca__n_components=self.dims)

    @cached_property
    def baselines(self) -> list[Score]:
        """Return k-NN on the standardised data without PCA, by ``k``."""
        return self._search(pca=["passthrough"])

    @property
    def mean(self) -> FloatArray:
        """Return the mean scores, one row per ``D``, one column per ``k``."""
        values = [s.mean for s in self.scores]
        return np.reshape(values, (len(self.dims), len(self.ks)))

    @property
    def se(self) -> FloatArray:
        """Return the standard errors laid out like ``mean``."""
        values = [s.se for s in self.scores]
        return np.reshape(values, (len(self.dims), len(self.ks)))

    @cached_property
    def best(self) -> Score:
        """Return the highest mean; ties go to smaller ``D``, larger ``k``."""
        return max(self.scores, key=lambda s: (s.mean, -(s.dim or 0), s.k))

    @cached_property
    def simplest(self) -> Score:
        """Return the smallest ``D``, then largest ``k``, within 1 SE of it."""
        floor = self.best.mean - self.best.se
        close = [s for s in self.scores if s.mean >= floor]
        return min(close, key=lambda s: (s.dim or 0, -s.k))

    @cached_property
    def baseline(self) -> Score:
        """Return the best k-NN without PCA; ties go to larger ``k``."""
        return max(self.baselines, key=lambda s: (s.mean, s.k))

    @cached_property
    def unscaled(self) -> Score:
        """Return the best k-NN on the original units, without PCA."""
        scores = self._search(scale=["passthrough"], pca=["passthrough"])
        return max(scores, key=lambda s: (s.mean, s.k))

    def _check_bounds(self) -> None:
        """Raise ``ValueError`` if the grid cannot be cross-validated."""
        n, features = self.data.x.shape
        smallest = int(np.min(self.data.counts))
        if self.cv.folds > smallest:
            raise ValueError(f"--folds {self.cv.folds} exceeds the "
                             f"{smallest} samples of the smallest class")
        if self.max_dim > features:
            raise ValueError(f"max dimension {self.max_dim} exceeds the "
                             f"{features} features")
        train = n - math.ceil(n / self.cv.folds)
        if self.max_k > train:
            raise ValueError(f"--max-k {self.max_k} exceeds the {train} "
                             "samples of the smallest training fold")

    def verify(self) -> None:
        """Raise ``ValueError`` unless every score is valid and complete."""
        splits = np.array([s.splits for s in [*self.scores, *self.baselines,
                                              self.unscaled]])
        if not np.all((splits >= 0) & (splits <= 1)):
            raise ValueError("cross-validation scores outside [0, 1]")
        if len(self.scores) != len(self.dims) * len(self.ks):
            raise ValueError("grid search did not score every (D, k) pair")

    def summary(self) -> GridSummary:
        """Return the score tables and the chosen and compared pairs."""
        return GridSummary(
            metric=self.cv.metric, folds=self.cv.folds,
            repeats=self.cv.repeats, seed=self.cv.seed, dims=self.dims,
            ks=self.ks, mean=self.mean, se=self.se,
            baselines=[s.summary() for s in self.baselines],
            best=self.best.summary(), simplest=self.simplest.summary(),
            baseline=self.baseline.summary(),
            unscaled=self.unscaled.summary())
