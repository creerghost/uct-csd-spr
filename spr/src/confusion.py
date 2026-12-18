"""Confusion matrix and per-class rates of one cross-validated pair."""

from dataclasses import dataclass
from functools import cached_property
from typing import TypedDict

import numpy as np
from sklearn.metrics import confusion_matrix

from .component import Component
from .data import FloatArray, IntArray, WineData
from .validation import CrossValidation, Score, model


class ConfusionSummary(TypedDict):
    """Key results of ``Confusion``."""

    dim: int | None
    k: int
    repeats: int
    matrix: IntArray
    sensitivity: dict[str, float]
    specificity: dict[str, float]


@dataclass(frozen=True)
class Confusion(Component):
    """Predictions of the ``score`` pair over all test folds of ``cv``.

    Every sample is tested once per repeat; rows are true classes.
    """

    data: WineData
    cv: CrossValidation
    score: Score

    @cached_property
    def matrix(self) -> IntArray:
        """Return the confusion matrix summed over all test folds."""
        x, y = self.data.x, self.data.y
        labels = np.arange(len(self.data.classes))
        total = np.zeros((len(labels), len(labels)), np.int64)
        for train, test in self.cv.splitter.split(x, y):
            fitted = model(self.score.dim, self.score.k).fit(x[train],
                                                             y[train])
            total += confusion_matrix(y[test], fitted.predict(x[test]),
                                      labels=labels)
        return total

    @property
    def sensitivity(self) -> FloatArray:
        """Return the share of each class recognised as itself."""
        return np.diag(self.matrix) / self.matrix.sum(axis=1)

    @property
    def specificity(self) -> FloatArray:
        """Return the share of other classes not assigned to each class."""
        m = self.matrix
        negatives = m.sum() - m.sum(axis=1)
        false_pos = m.sum(axis=0) - np.diag(m)
        return np.asarray(1 - false_pos / negatives, np.float64)

    def verify(self) -> None:
        """Raise ``ValueError`` unless every sample is tested once a repeat."""
        expected = self.data.counts * self.cv.repeats
        if not np.array_equal(self.matrix.sum(axis=1), expected):
            raise ValueError("confusion matrix rows do not match the class "
                             "sizes times the repeats")

    def summary(self) -> ConfusionSummary:
        """Return the matrix and the per-class sensitivity and specificity."""
        classes = self.data.classes
        return ConfusionSummary(
            dim=self.score.dim, k=self.score.k, repeats=self.cv.repeats,
            matrix=self.matrix,
            sensitivity=dict(zip(classes, self.sensitivity.tolist())),
            specificity=dict(zip(classes, self.specificity.tolist())))
