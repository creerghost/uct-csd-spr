"""Shared interface of every writer: one method per project stage."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..data import WineData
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
