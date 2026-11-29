"""Shared interface of every writer: one method per project stage."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..controller import MultipoleController
from ..plant import AstaticPlant
from ..simulation import Simulation


@dataclass(frozen=True)
class Writer(ABC):
    """Output for every project stage, saved into ``out_dir``."""

    out_dir: Path

    @abstractmethod
    def plant(self, plant: AstaticPlant) -> None:
        """Write the discrete plant."""

    @abstractmethod
    def controllers(self, controllers: list[MultipoleController]) -> None:
        """Write the controller designs."""

    @abstractmethod
    def simulations(self, simulations: list[Simulation]) -> None:
        """Write the closed-loop simulations."""
