"""Console tables and JSON files of the project components."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..controller import MultipoleController
from ..plant import AstaticPlant, FloatArray
from ..simulation import Simulation
from .base import Writer


@dataclass(frozen=True)
class ResultWriter(Writer):
    """Print results as tables and save each summary as a JSON file."""

    def plant(self, plant: AstaticPlant) -> None:
        """Print ``F(s)``, ``F*(z)``, poles and zeros; save ``plant.json``."""
        info = plant.summary()
        self._title("Plant")
        print(f"  F(s)  = 1 / (s ({plant.time_constant:g} s + 1)^"
              f"{plant.order}),   Ts = {plant.sample_time:g} s")
        num, den = self._poly(info["num"]), self._poly(info["den"])
        print(f"  F*(z) = {num}\n          {'-' * max(len(num), len(den))}"
              f"\n          {den}")
        print(f"  poles   {self._roots(info['poles'])}")
        print(f"  zeros   {self._roots(info['zeros'])}")
        self._save("plant.json", info)

    def controllers(self, controllers: list[MultipoleController]) -> None:
        """Print the designs as a table and save ``controllers.json``."""
        self._title("Controllers (multiple dominant pole)")
        print(f"  {'':<4}{'alpha':>10}{'|p|max':>10}{'K':>10}{'Ti [s]':>10}"
              f"{'Td [s]':>10}   q")
        infos = {c.structure.name: c.summary() for c in controllers}
        for name, info in infos.items():
            g, q = info["gains"], ", ".join(f"{v:.6f}" for v in info["q"])
            print(f"  {name:<4}{info['alpha']:>10.6f}"
                  f"{np.max(np.abs(info['poles'])):>10.6f}{g['K']:>10.6f}"
                  f"{self._number(g['Ti'], 4)}"
                  f"{self._number(g['Td'] or np.nan, 4)}   {q}")
        self._save("controllers.json", infos)

    def simulations(self, simulations: list[Simulation]) -> None:
        """Print the response metrics and save ``simulation.json``."""
        infos = {s.controller.structure.name: s.summary()
                 for s in simulations}
        load = simulations[0]
        self._title(f"Simulation (w = 1, load v = {load.disturbance:g} at "
                    f"t = {load.load_time:g} s)")
        print(f"  {'':<4}{'OS [%]':>9}{'tr [s]':>9}{'ts [s]':>9}{'IAE w':>9}"
              f"{'IAE':>9}{'|u|max':>9}{'offset':>10}{'theory':>10}")
        for name, info in infos.items():
            m = info["metrics"]
            print(f"  {name:<4}{self._number(m['overshoot'], 2, 9)}"
                  f"{self._number(m['rise_time'], 2, 9)}"
                  f"{self._number(m['settling_time'], 2, 9)}"
                  f"{m['iae_step']:>9.3f}{m['iae']:>9.3f}{m['u_max']:>9.3f}"
                  f"{m['offset']:>10.4f}{m['expected_offset']:>10.4f}")
        self._save("simulation.json", infos)

    @staticmethod
    def _title(text: str) -> None:
        """Print a section heading underlined to its width."""
        print(f"\n{text}\n{'=' * len(text)}")

    @staticmethod
    def _poly(coeffs: FloatArray) -> str:
        """Return ``coeffs`` as ``c0 + c1 z^-1 + ...``, zero terms skipped."""
        terms = [(c, "" if k == 0 else f" z^-{k}")
                 for k, c in enumerate(coeffs) if c != 0]
        text = "".join(f" {'-' if c < 0 else '+'} {abs(c):.7g}{power}"
                       for c, power in terms)
        return text[3:] if text.startswith(" + ") else "-" + text[3:]

    @staticmethod
    def _roots(values: npt.NDArray[np.complex128]) -> str:
        """Return roots as a sorted list, real ones without ``+0j``."""
        texts = [f"{v.real:.6f}" if abs(v.imag) < 1e-6 else f"{v:.6f}"
                 for v in sorted(values, key=abs, reverse=True)]
        return ", ".join(texts)

    @staticmethod
    def _number(value: float, digits: int, width: int = 10) -> str:
        """Return a right-aligned column; ``-`` marks inf or nan."""
        if not math.isfinite(value):
            return f"{'-':>{width}}"
        return f"{value:>{width}.{digits}f}"

    @classmethod
    def _json(cls, value: Any) -> Any:
        """Return ``value`` with arrays, complex and inf made JSON-friendly."""
        if isinstance(value, dict):
            return {k: cls._json(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [cls._json(v) for v in value]
        if isinstance(value, complex | np.complexfloating):
            return [cls._json(value.real), cls._json(value.imag)]
        if isinstance(value, float | np.floating):
            return float(value) if math.isfinite(value) else None
        return value

    def _save(self, name: str, data: Mapping[str, object]) -> None:
        """Write ``data`` as indented JSON to ``out_dir / name``."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._json(data), indent=2, allow_nan=False)
        (self.out_dir / name).write_text(text + "\n")
