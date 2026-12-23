"""LaTeX macros with the computed results, read by ``report/report.tex``."""

import re
from dataclasses import dataclass

import numpy as np

from ..confusion import Confusion
from ..data import WineData
from ..grid import GridSearch
from ..nested import NestedValidation
from ..pca import PrincipalComponents
from ..validation import Score
from .base import METRIC_NAMES, Writer

DASH = r"\text{--}"  # no PCA dimension, inside math mode


@dataclass(frozen=True)
class TexWriter(Writer):
    r"""Save every stage as ``\newcommand`` definitions for the report."""

    def data(self, data: WineData) -> None:
        """Save sizes, the class table and the widest and narrowest scales."""
        info = data.summary()
        std = data.x.std(axis=0)
        wide, narrow = int(np.argmax(std)), int(np.argmin(std))
        self._save("data", {
            "Samples": str(info["samples"]),
            "Features": str(len(data.features)),
            "Classes": str(len(data.classes)),
            "ClassRows": self._rows([f"{self._escape(c)} & {n}"
                                     for c, n in info["counts"].items()]),
            "MaxStdFeature": self._escape(data.features[wide]),
            "MaxStd": f"{std[wide]:.3f}",
            "MinStdFeature": self._escape(data.features[narrow]),
            "MinStd": f"{std[narrow]:.3f}",
            "StdRatio": f"{std[wide] / std[narrow]:.0f}"})

    def pca(self, pca: PrincipalComponents) -> None:
        """Save the variance table, the Kaiser count and the top loadings."""
        info = pca.summary()
        rows = [f"{d + 1} & {info['eigenvalues'][d]:.3f} & "
                f"{100 * info['explained'][d]:.2f} & "
                f"{100 * info['cumulative'][d]:.2f}"
                for d in range(pca.max_dim)]
        tops = [", ".join(self._escape(pca.data.features[i])
                          for i in pca.top_loadings(c)) for c in range(2)]
        self._save("pca", {
            "MaxDim": str(pca.max_dim), "PcaRows": self._rows(rows),
            "KaiserCount": str(int(np.sum(pca.eigenvalues > 1))),
            "CumTwo": f"{100 * pca.cumulative[1]:.2f}",
            "CumMax": f"{100 * pca.cumulative[pca.max_dim - 1]:.2f}",
            "PcOneTop": tops[0], "PcTwoTop": tops[1]})

    def grid(self, grid: GridSearch) -> None:
        """Save the CV settings, the score table and the chosen pairs."""
        cv, best = grid.cv, grid.best
        header = " & ".join([r"$D$ \textbackslash{} $k$",
                             *map(str, grid.ks)])
        rows = []
        for d, row in zip(grid.dims, grid.mean):
            cells = [rf"\textbf{{{100 * v:.1f}}}"
                     if (d, k) == (best.dim, best.k) else f"{100 * v:.1f}"
                     for k, v in zip(grid.ks, row)]
            rows.append(" & ".join([str(d), *cells]))
        rows.append(" & ".join(["bez PCA", *(f"{100 * s.mean:.1f}"
                                             for s in grid.baselines)]))
        macros = {
            "Folds": str(cv.folds), "Repeats": str(cv.repeats),
            "Seed": str(cv.seed), "Splits": str(cv.folds * cv.repeats),
            "Metric": METRIC_NAMES[cv.metric], "MaxK": str(grid.max_k),
            "Candidates": str(len(grid.scores) + len(grid.baselines)),
            "KCount": str(len(grid.ks)),
            "GridHeader": header, "GridRows": self._rows(rows),
            "Floor": f"{100 * (best.mean - best.se):.2f}"}
        for name, score in [("Best", best), ("Simplest", grid.simplest),
                            ("Baseline", grid.baseline),
                            ("Unscaled", grid.unscaled)]:
            macros |= self._score(name, score)
        self._save("grid", macros)

    def nested(self, nested: NestedValidation) -> None:
        """Save the nested score and the table of the chosen dimensions."""
        score, chosen = nested.score, nested.chosen_dims
        self._save("nested", {
            "NestedMean": f"{100 * score.mean:.2f}",
            "NestedSe": f"{100 * score.se:.2f}",
            "NestedCount": str(len(chosen)),
            "NestedDims": " & ".join(map(str, chosen)),
            "NestedWins": " & ".join(map(str, chosen.values()))})

    def confusion(self, confusion: Confusion) -> None:
        """Save the totals and per-class sensitivity and specificity."""
        info, m = confusion.summary(), confusion.matrix
        rows = [f"{self._escape(c)} & "
                f"{100 * info['sensitivity'][c]:.2f} & "
                f"{100 * info['specificity'][c]:.2f}"
                for c in confusion.data.classes]
        self._save("confusion", {
            "ConfusionDim": self._dim(confusion.score),
            "ConfusionK": str(confusion.score.k),
            "ConfusionTotal": str(int(m.sum())),
            "ConfusionErrors": str(int(m.sum() - np.trace(m))),
            "ConfusionRows": self._rows(rows)})

    @classmethod
    def _score(cls, name: str, score: Score) -> dict[str, str]:
        """Return the ``D``, ``k``, mean and SE macros of one pair."""
        return {f"{name}Dim": cls._dim(score), f"{name}K": str(score.k),
                f"{name}Mean": f"{100 * score.mean:.2f}",
                f"{name}Se": f"{100 * score.se:.2f}"}

    @staticmethod
    def _dim(score: Score) -> str:
        """Return the PCA dimension of ``score``, a dash without PCA."""
        return DASH if score.dim is None else str(score.dim)

    @staticmethod
    def _escape(text: str) -> str:
        """Return ``text`` with underscores escaped for LaTeX."""
        return text.replace("_", r"\_")

    @staticmethod
    def _rows(rows: list[str]) -> str:
        r"""Return table rows, each ended by ``\\``."""
        return "\n".join(rf"{r} \\" for r in rows)

    def _save(self, name: str, macros: dict[str, str]) -> None:
        r"""Write ``macros`` as ``\newcommand`` lines, with decimal commas."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
        text = re.sub(r"(?<=\d)\.(?=\d)", "{,}", "\n".join(lines))
        (self.out_dir / f"{name}.tex").write_text(text + "\n")
