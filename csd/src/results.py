"""Console and JSON output of the plant and the controller designs."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .controller import MultipoleController
from .plant import AstaticPlant


class ResultWriter:
    """Print results as tables and save them as JSON files in ``build_dir``."""

    def __init__(self, build_dir: Path) -> None:
        """Write every result file into ``build_dir``."""
        self.build_dir = build_dir

    def plant(self, plant: AstaticPlant) -> None:
        """Print ``F(s)``, ``F*(z)``, poles and zeros; save ``plant.json``."""
        tf = plant.discrete()
        self._title("Plant")
        print(f"  F(s)  = 1 / (s ({plant.time_constant:g} s + 1)^"
              f"{plant.order}),   Ts = {plant.sample_time:g} s")
        num, den = self._poly(plant.num), self._poly(plant.den)
        print(f"  F*(z) = {num}\n          {'-' * max(len(num), len(den))}"
              f"\n          {den}")
        print(f"  poles   {self._roots(tf.poles())}")
        print(f"  zeros   {self._roots(tf.zeros())}")
        self._save("plant.json", {
            "sample_time": plant.sample_time, "num": plant.num.tolist(),
            "den": plant.den.tolist(), "latex": plant.latex,
            "poles": self._pairs(tf.poles()),
            "zeros": self._pairs(tf.zeros())})

    def controllers(self, controllers: list[MultipoleController]) -> None:
        """Print the designs as a table and save ``controllers.json``."""
        self._title("Controllers (multiple dominant pole)")
        print(f"  {'':<4}{'alpha':>10}{'|p|max':>10}{'K':>10}{'Ti [s]':>10}"
              f"{'Td [s]':>10}   q")
        data = {}
        for c in controllers:
            poles = c.closed_loop().poles()
            g = c.gains
            q = ", ".join(f"{v:.6f}" for v in c.q)
            print(f"  {c.structure.name:<4}{c.alpha:>10.6f}"
                  f"{np.max(np.abs(poles)):>10.6f}{g['K']:>10.6f}"
                  f"{self._time(g['Ti'])}{self._time(g['Td'])}   {q}")
            data[c.structure.name] = {
                "alpha": c.alpha, "q": c.q.tolist(),
                "gains": {k: v if math.isfinite(v) else None
                          for k, v in g.items()},
                "poles": self._pairs(poles)}
        self._save("controllers.json", data)

    @staticmethod
    def _title(text: str) -> None:
        """Print a section heading underlined to its width."""
        print(f"\n{text}\n{'=' * len(text)}")

    @staticmethod
    def _poly(coeffs: np.ndarray) -> str:
        """Return ``coeffs`` as ``c0 + c1 z^-1 + ...``, zero terms skipped."""
        terms = [(c, "" if k == 0 else f" z^-{k}")
                 for k, c in enumerate(coeffs) if c != 0]
        text = "".join(f" {'-' if c < 0 else '+'} {abs(c):.7g}{power}"
                       for c, power in terms)
        return text[3:] if text.startswith(" + ") else "-" + text[3:]

    @staticmethod
    def _roots(values: np.ndarray) -> str:
        """Return roots as a sorted list, real ones without ``+0j``."""
        texts = [f"{v.real:.6f}" if abs(v.imag) < 1e-6 else f"{v:.6f}"
                 for v in sorted(values, key=abs, reverse=True)]
        return ", ".join(texts)

    @staticmethod
    def _time(value: float) -> str:
        """Return a time column; ``-`` marks an absent term (inf or 0)."""
        if not math.isfinite(value) or value == 0:
            return f"{'-':>10}"
        return f"{value:>10.4f}"

    @staticmethod
    def _pairs(values: np.ndarray) -> list[list[float]]:
        """Return complex ``values`` as JSON-friendly ``[re, im]`` pairs."""
        return [[v.real, v.imag] for v in values]

    def _save(self, name: str, data: dict[str, Any]) -> None:
        """Write ``data`` as indented JSON to ``build_dir / name``."""
        self.build_dir.mkdir(exist_ok=True)
        text = json.dumps(data, indent=2, allow_nan=False)
        (self.build_dir / name).write_text(text + "\n")
