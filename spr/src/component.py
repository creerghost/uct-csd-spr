"""Shared interface of the data, the PCA and the grid search."""

from abc import ABC, abstractmethod
from collections.abc import Mapping


class Component(ABC):
    """A verifiable project result that can describe itself."""

    @abstractmethod
    def verify(self) -> None:
        """Raise ``ValueError`` if the result is not valid."""

    @abstractmethod
    def summary(self) -> Mapping[str, object]:
        """Return the key results for printing and JSON."""
