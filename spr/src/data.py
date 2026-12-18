"""UCI Wine data: 13 chemical features of wines from three cultivars."""

from dataclasses import dataclass
from typing import Self, TypedDict

import numpy as np
import numpy.typing as npt
from sklearn.datasets import load_wine

from .component import Component

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class DataSummary(TypedDict):
    """Key results of ``WineData``."""

    samples: int
    counts: dict[str, int]
    mean: dict[str, float]
    std: dict[str, float]


@dataclass(frozen=True)
class WineData(Component):
    """Samples ``x`` (one row per wine), labels ``y`` and their names."""

    x: FloatArray
    y: IntArray
    features: list[str]
    classes: list[str]

    @classmethod
    def load(cls) -> Self:
        """Return the Wine data bundled with scikit-learn."""
        wine = load_wine()
        return cls(wine.data.astype(np.float64), wine.target.astype(np.int64),
                   list(wine.feature_names), list(wine.target_names))

    @property
    def counts(self) -> IntArray:
        """Return the number of samples in each class."""
        return np.bincount(self.y, minlength=len(self.classes))

    def verify(self) -> None:
        """Raise ``ValueError`` if the data are inconsistent or incomplete."""
        if self.x.shape != (len(self.y), len(self.features)):
            raise ValueError(f"data shape {self.x.shape} does not match "
                             "the labels and feature names")
        if not np.all(np.isfinite(self.x)):
            raise ValueError("data contain missing or infinite values")
        if np.min(self.counts) < 2:
            raise ValueError("every class needs at least two samples")

    def summary(self) -> DataSummary:
        """Return class sizes and the mean and std of each feature."""
        return DataSummary(
            samples=len(self.y),
            counts=dict(zip(self.classes, self.counts.tolist())),
            mean=dict(zip(self.features, self.x.mean(axis=0).tolist())),
            std=dict(zip(self.features, self.x.std(axis=0).tolist())))
