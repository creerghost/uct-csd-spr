"""Shared interface of every writer: one method per project stage."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..confusion import Confusion
from ..data import WineData
from ..grid import GridSearch
from ..pca import PrincipalComponents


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

    @abstractmethod
    def confusion(self, confusion: Confusion) -> None:
        """Write the confusion matrix of the best pair."""
