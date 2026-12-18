"""Console tables and JSON files of the project components."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..data import WineData
from ..pca import PrincipalComponents
from .base import Writer

TOP_LOADINGS = 3  # features listed per principal component


@dataclass(frozen=True)
class ResultWriter(Writer):
    """Print results as tables and save each summary as a JSON file."""

    def data(self, data: WineData) -> None:
        """Print class sizes and feature scales; save ``data.json``."""
        info = data.summary()
        counts = ", ".join(f"{k} {v}" for k, v in info["counts"].items())
        self._title("Data (UCI Wine)")
        print(f"  {info['samples']} samples, {len(data.features)} features, "
              f"classes: {counts}\n")
        width = max(map(len, data.features))
        print(f"  {'feature':<{width}}{'mean':>11}{'std':>11}")
        for name in data.features:
            print(f"  {name:<{width}}{info['mean'][name]:>11.3f}"
                  f"{info['std'][name]:>11.3f}")
        self._save("data.json", info)

    def pca(self, pca: PrincipalComponents) -> None:
        """Print variance per component and top loadings; save JSON."""
        info = pca.summary()
        self._title("PCA of the standardised data")
        print(f"  {'D':>3}{'eigenvalue':>12}{'variance [%]':>14}"
              f"{'cumulative [%]':>16}")
        for d in range(pca.max_dim):
            print(f"  {d + 1:>3}{info['eigenvalues'][d]:>12.3f}"
                  f"{100 * info['explained'][d]:>14.2f}"
                  f"{100 * info['cumulative'][d]:>16.2f}")
        print()
        for name, weights in info["loadings"].items():
            top = np.argsort(-np.abs(weights))[:TOP_LOADINGS]
            text = ", ".join(f"{pca.data.features[i]} {weights[i]:+.3f}"
                             for i in top)
            print(f"  {name} mainly: {text}")
        self._save("pca.json", info)

    @staticmethod
    def _title(text: str) -> None:
        """Print a section heading underlined to its width."""
        print(f"\n{text}\n{'=' * len(text)}")

    @classmethod
    def _json(cls, value: Any) -> Any:
        """Return ``value`` with arrays and inf made JSON-friendly."""
        if isinstance(value, dict):
            return {k: cls._json(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [cls._json(v) for v in value]
        if isinstance(value, float | np.floating):
            return float(value) if math.isfinite(value) else None
        if isinstance(value, np.integer):
            return int(value)
        return value

    def _save(self, name: str, data: Mapping[str, object]) -> None:
        """Write ``data`` as indented JSON to ``out_dir / name``."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._json(data), indent=2, allow_nan=False)
        (self.out_dir / name).write_text(text + "\n")
