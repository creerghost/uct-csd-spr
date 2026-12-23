"""Nested cross-validation of the whole choice of ``(D, k)``."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TypedDict

import numpy as np
from sklearn.metrics import get_scorer

from .component import Component
from .data import FloatArray
from .grid import GridSearch
from .validation import FoldScores, Score, model


class NestedSummary(TypedDict):
    """Key results of ``NestedValidation``."""

    mean: float
    std: float
    se: float
    chosen_dims: dict[int, int]


@dataclass(frozen=True)
class NestedValidation(Component):
    """Score the best pair chosen anew without the wines it is tested on.

    ``grid`` is repeated on the training part of every one of its folds,
    with one inner cross-validation of as many folds.
    """

    grid: GridSearch

    @cached_property
    def _outer(self) -> list[tuple[Score, float]]:
        """Return the chosen pair and its test score for every outer fold."""
        data, cv = self.grid.data, self.grid.cv
        scorer, inner = get_scorer(cv.metric), replace(cv, repeats=1)
        outer = []
        for train, test in cv.splitter.split(data.x, data.y):
            part = replace(data, x=data.x[train], y=data.y[train])
            try:
                best = replace(self.grid, data=part, cv=inner).best
            except ValueError as e:
                raise ValueError(f"nested cross-validation: {e}") from e
            fitted = model(best.dim, best.k).fit(part.x, part.y)
            outer.append((best, float(scorer(fitted, data.x[test],
                                             data.y[test]))))
        return outer

    @cached_property
    def score(self) -> FoldScores:
        """Return the scores of the outer test folds."""
        cv = self.grid.cv
        splits: FloatArray = np.array([s for _, s in self._outer], np.float64)
        return FoldScores(splits.reshape(cv.repeats, cv.folds))

    @property
    def chosen_dims(self) -> dict[int, int]:
        """Return how many outer folds chose each ``D``."""
        return dict(sorted(Counter(best.dim or 0
                                   for best, _ in self._outer).items()))

    def verify(self) -> None:
        """Raise ``ValueError`` unless every outer score lies in [0, 1]."""
        splits = self.score.splits
        if not np.all((splits >= 0) & (splits <= 1)):
            raise ValueError("nested cross-validation scores outside [0, 1]")

    def summary(self) -> NestedSummary:
        """Return the unbiased score and the chosen dimensions."""
        return NestedSummary(mean=self.score.mean, std=self.score.std,
                             se=self.score.se, chosen_dims=self.chosen_dims)
