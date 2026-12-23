"""Shared interface of every writer: one method per project stage."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..confusion import Confusion
from ..data import WineData
from ..grid import GridSearch
from ..nested import NestedValidation
from ..pca import PrincipalComponents

METRIC_NAMES = {"accuracy": "správnost",  # Czech, for the figures and LaTeX
                "balanced_accuracy": "vyvážená správnost",
                "f1_macro": r"makro $F_1$"}


@dataclass(frozen=True)
class Writer(ABC):
    """Output for every project stage, saved into ``out_dir``."""

    out_dir: Path

    @abstractmethod
    def data(self, data: WineData) -> None:
        """Write the data description."""

    @abstractmethod
    def pca(self, pca: PrincipalComponents) -> None:
        """Write the principal components."""

    @abstractmethod
    def grid(self, grid: GridSearch) -> None:
        """Write the cross-validated grid and the chosen pairs."""

    def nested(self, nested: NestedValidation) -> None:
        """Write the nested estimate; by default nothing (no figure)."""

    @abstractmethod
    def confusion(self, confusion: Confusion) -> None:
        """Write the confusion matrix of the best pair."""
