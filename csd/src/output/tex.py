"""LaTeX macros with the computed results, read by ``report/report.tex``."""

import math
import re
from dataclasses import dataclass

import numpy as np

from ..controller import MultipoleController
from ..plant import AstaticPlant, ComplexArray, FloatArray
from ..simulation import Simulation
from .base import Writer

DASH = r"\text{--}"  # absent value, inside math mode


@dataclass(frozen=True)
class TexWriter(Writer):
    r"""Save every stage as ``\newcommand`` definitions for the report."""

    def plant(self, plant: AstaticPlant) -> None:
        """Save the constants, numeric ``F*(z)``, its poles and zeros."""
        info = plant.summary()
        lag = np.exp(-plant.sample_time / plant.time_constant)
        self._save("plant", {
            "TimeConstant": f"{plant.time_constant:g}",
            "Order": str(plant.order), "SampleTime": f"{plant.sample_time:g}",
            "LagPole": f"{lag:.6f}",
            "FzNumeric": rf"\frac{{{self._poly(info['num'])}}}"
                         rf"{{{self._poly(info['den'])}}}",
            "PlantPoles": self._roots(info["poles"]),
            "PlantZeros": self._roots(info["zeros"])})

    def controllers(self, controllers: list[MultipoleController]) -> None:
        """Save the design table and each ``alpha``, ``K``, ``Ti``, ``Td``."""
        macros: dict[str, str] = {}
        rows = []
        for c in controllers:
            info, name = c.summary(), c.structure.name
            g = info["gains"]
            values = {"Alpha": self._num(info["alpha"], 6),
                      "K": self._num(g["K"], 6), "Ti": self._num(g["Ti"], 4),
                      "Td": self._num(g["Td"] or math.nan, 4)}
            macros |= {key + name: v for key, v in values.items()}
            q = r";\ ".join(self._num(v, 6) for v in info["q"])
            rows.append(" & ".join([name, *values.values(), q]))
        macros["ControllerRows"] = self._rows(rows)
        self._save("controllers", macros)

    def simulations(self, simulations: list[Simulation]) -> None:
        """Save the scenario, the metrics table and each metric."""
        load = simulations[0]
        macros = {"Disturbance": f"{load.disturbance:g}",
                  "LoadTime": f"{load.load_time:g}",
                  "Horizon": f"{load.time[-1]:g}"}
        rows = []
        for s in simulations:
            m, name = s.metrics, s.controller.structure.name
            values = {"Overshoot": self._num(m["overshoot"], 2),
                      "Rise": self._num(m["rise_time"], 2),
                      "Settle": self._num(m["settling_time"], 2),
                      "IaeStep": self._num(m["iae_step"], 3),
                      "Iae": self._num(m["iae"], 3),
                      "Umax": self._num(m["u_max"], 3),
                      "Offset": self._num(m["offset"], 4),
                      "Theory": self._num(m["expected_offset"], 4)}
            macros |= {key + name: v for key, v in values.items()}
            rows.append(" & ".join([name, *values.values()]))
        macros["SimulationRows"] = self._rows(rows)
        self._save("simulation", macros)

    @staticmethod
    def _num(value: float, digits: int) -> str:
        """Return ``value`` rounded to ``digits``; a dash marks inf or nan."""
        return f"{value:.{digits}f}" if math.isfinite(value) else DASH

    @staticmethod
    def _rows(rows: list[str]) -> str:
        r"""Return table rows, each ended by ``\\``."""
        return "\n".join(rf"{r} \\" for r in rows)

    @staticmethod
    def _poly(coeffs: FloatArray) -> str:
        """Return ``coeffs`` as ``c0 + c1 z^{-1} + ...`` without zero terms."""
        terms = [f"{c:+.7g}" + ("" if k == 0 else f"z^{{-{k}}}")
                 for k, c in enumerate(coeffs) if c != 0]
        return "".join(terms).removeprefix("+")

    @staticmethod
    def _roots(values: ComplexArray) -> str:
        """Return roots sorted by magnitude, real ones without ``+0j``."""
        texts = [f"{v.real:.4f}" if abs(v.imag) < 1e-6
                 else f"{v.real:.4f}{v.imag:+.4f}j"
                 for v in sorted(values, key=abs, reverse=True)]
        return r";\ ".join(texts)

    def _save(self, name: str, macros: dict[str, str]) -> None:
        r"""Write ``macros`` as ``\newcommand`` lines, with decimal commas."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
        text = re.sub(r"(?<=\d)\.(?=\d)", "{,}", "\n".join(lines))
        (self.out_dir / f"{name}.tex").write_text(text + "\n")
