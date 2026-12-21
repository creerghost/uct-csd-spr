"""PCA of the standardised data, used to describe and plot it."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, TypedDict

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .component import Component
from .data import FloatArray, WineData

TOLERANCE = 1e-9  # agreement of the variance ratios with the eigenvalues
TOP_LOADINGS = 3  # features named per principal component


class PcaSummary(TypedDict):
    """Key results of ``PrincipalComponents``."""

    max_dim: int
    eigenvalues: FloatArray
    explained: FloatArray
    cumulative: FloatArray
    loadings: dict[str, FloatArray]


@dataclass(frozen=True)
class PrincipalComponents(Component):
    """All components of the standardised ``data``, studied up to ``max_dim``.

    Fitted on the whole data set; cross-validation refits it in every fold.
    """

    data: WineData
    max_dim: int

    @cached_property
    def model(self) -> Pipeline:
        """Return the fitted ``StandardScaler -> PCA`` pipeline."""
        return make_pipeline(StandardScaler(), PCA()).fit(self.data.x)

    @property
    def pca(self) -> Any:
        """Return the fitted PCA step."""
        return self.model[-1]

    @cached_property
    def eigenvalues(self) -> FloatArray:
        """Return the eigenvalues of the correlation matrix, largest first."""
        corr = np.corrcoef(self.data.x, rowvar=False)
        return np.linalg.eigvalsh(corr)[::-1]

    @property
    def explained(self) -> FloatArray:
        """Return the share of variance carried by each component."""
        return np.asarray(self.pca.explained_variance_ratio_, np.float64)

    @property
    def cumulative(self) -> FloatArray:
        """Return the share of variance kept by the first ``D`` components."""
        return np.cumsum(self.explained)

    def scores(self, dim: int) -> FloatArray:
        """Return every sample projected onto the first ``dim`` components."""
        return np.asarray(self.model.transform(self.data.x)[:, :dim],
                          np.float64)

    def top_loadings(self, component: int) -> list[int]:
        """Return the features weighing most in ``component`` (0 = PC1)."""
        weights = np.abs(self.pca.components_[component])
        return [int(i) for i in np.argsort(-weights)[:TOP_LOADINGS]]

    def verify(self) -> None:
        """Raise ``ValueError`` unless PCA matches the correlation matrix.

        The variance ratios must equal its eigenvalues divided by their sum.
        """
        eig = self.eigenvalues
        if np.max(np.abs(eig / eig.sum() - self.explained)) > TOLERANCE:
            raise ValueError("PCA disagrees with the correlation eigenvalues")
        if self.max_dim > len(self.explained):
            raise ValueError(f"max dimension {self.max_dim} exceeds the "
                             f"{len(self.explained)} features")

    def summary(self) -> PcaSummary:
        """Return eigenvalues, variance shares and the PC1, PC2 loadings."""
        return PcaSummary(
            max_dim=self.max_dim, eigenvalues=self.eigenvalues,
            explained=self.explained, cumulative=self.cumulative,
            loadings={f"PC{i + 1}": self.pca.components_[i] for i in range(2)})
