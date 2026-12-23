"""Console tables and JSON files of the project components."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..confusion import Confusion
from ..data import WineData
from ..grid import GridSearch
from ..nested import NestedValidation
from ..pca import PrincipalComponents
from ..validation import METRIC_LABELS
from .base import Writer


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
            text = ", ".join(f"{pca.data.features[i]} {weights[i]:+.3f}"
                             for i in pca.top_loadings(int(name[2:]) - 1))
            print(f"  {name} mainly: {text}")
        self._save("pca.json", info)

    def grid(self, grid: GridSearch) -> None:
        """Print mean scores per (D, k) and the chosen pairs; save JSON."""
        info = grid.summary()
        cv = grid.cv
        self._title(f"Mean {METRIC_LABELS[cv.metric]} [%], {cv.repeats} x "
                    f"stratified {cv.folds}-fold CV (seed {cv.seed})")
        print("  D \\ k" + "".join(f"{k:>6}" for k in grid.ks))
        rows = [(str(d), row) for d, row in zip(grid.dims, info["mean"])]
        rows.append(("no PCA", np.array([s.mean for s in grid.baselines])))
        for label, row in rows:
            print(f"  {label:<6}" + "".join(f"{100 * v:>6.1f}" for v in row))
        print()
        for label, score in [("best", grid.best), ("1-SE", grid.simplest),
                             ("no PCA", grid.baseline),
                             ("raw", grid.unscaled)]:
            dim = "-" if score.dim is None else score.dim
            print(f"  {label:<7}D = {dim:<3}k = {score.k:<4}"
                  f"{100 * score.mean:6.2f} ± {100 * score.se:.2f} %")
        self._save("grid.json", info)

    def nested(self, nested: NestedValidation) -> None:
        """Print the nested score and how often each D won; save JSON."""
        score, cv = nested.score, nested.grid.cv
        self._title("Nested cross-validation of the choice of (D, k)")
        print(f"  {METRIC_LABELS[cv.metric]} {100 * score.mean:.2f} ± "
              f"{100 * score.se:.2f} %")
        print(f"  chosen D in {score.splits.size} outer folds: "
              + ", ".join(f"{d} ({n}x)"
                          for d, n in nested.chosen_dims.items()))
        self._save("nested.json", nested.summary())

    def confusion(self, confusion: Confusion) -> None:
        """Print the confusion matrix and per-class rates; save JSON."""
        info = confusion.summary()
        classes = confusion.data.classes
        score = confusion.score
        self._title(f"Confusion matrix of D = {score.dim}, k = {score.k} "
                    f"(all {confusion.cv.repeats} repeats)")
        width = max(map(len, classes)) + 2
        print(f"  {'true':<{width}}" + "".join(f"{c:>{width}}"
                                               for c in classes)
              + f"{'sens [%]':>10}{'spec [%]':>10}")
        for i, name in enumerate(classes):
            print(f"  {name:<{width}}"
                  + "".join(f"{v:>{width}}" for v in info["matrix"][i])
                  + f"{100 * info['sensitivity'][name]:>10.2f}"
                  f"{100 * info['specificity'][name]:>10.2f}")
        self._save("confusion.json", info)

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
