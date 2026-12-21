"""Figures of the data, the PCA, the grid search and the confusion matrix."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.typing import RcKeyType

from ..confusion import Confusion
from ..data import FloatArray, WineData
from ..grid import GridSearch
from ..pca import PrincipalComponents
from ..validation import METRIC_LABELS, Score
from .base import Writer

CLASS_COLORS = ["#257de0", "#f47230", "#00b894"]  # all-pairs CVD-safe
CLASS_MARKERS = ["o", "s", "^"]
BLUES = LinearSegmentedColormap.from_list(  # sequential blue, light -> dark
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac",
              "#0e3d7e"])
ORDINAL = (0.25, 1.0)  # part of BLUES for ordered lines, clear of the surface
INK = "#191919"
MUTED = "#666666"
STYLE: dict[RcKeyType, Any] = {
    "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "xtick.color": MUTED,
    "ytick.color": MUTED, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.bbox": "tight"}


@dataclass(frozen=True)
class Plotter(Writer):
    """Save every figure as PDF (for LaTeX) and PNG (for the README)."""

    def data(self, data: WineData) -> None:
        """Plot the std of each feature on a log axis: why we standardise."""
        std = data.x.std(axis=0)
        order = np.argsort(std)
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 3.4))
            ax = fig.subplots()
            ax.hlines(np.arange(len(order)), std.min() / 2, std[order],
                      color="#e7e7e7", linewidth=1.0)
            ax.plot(std[order], np.arange(len(order)), "o",
                    color=CLASS_COLORS[0], markersize=6)
            ax.set_yticks(np.arange(len(order)),
                          [data.features[i] for i in order])
            ax.set(xscale="log", xlabel="standard deviation (original units)",
                   xlim=(std.min() / 2, std.max() * 2))
            ax.grid(axis="y", visible=False)
            self._save("scales", fig)

    def pca(self, pca: PrincipalComponents) -> None:
        """Plot the scree and the wines in the PC1-PC2 plane."""
        self._scree(pca)
        self._scatter(pca)

    def grid(self, grid: GridSearch) -> None:
        """Plot the D x k score heatmap and the score against k."""
        self._heatmap(grid)
        self._score_k(grid)

    def confusion(self, confusion: Confusion) -> None:
        """Plot the confusion matrix as row shares with the counts."""
        m = confusion.matrix
        shares = m / m.sum(axis=1, keepdims=True)
        classes = confusion.data.classes
        s = confusion.score
        dim = "no PCA" if s.dim is None else f"D = {s.dim}"
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(3.8, 3.3))
            ax = fig.subplots()
            image = ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
            self._annotate(ax, shares, Normalize(0, 1), lambda i, j:
                           f"{m[i, j]}\n{100 * shares[i, j]:.1f} %")
            ticks = np.arange(len(classes))
            ax.set_xticks(ticks, classes)
            ax.set_yticks(ticks, classes)
            ax.set(xlabel="predicted class", ylabel="true class",
                   title=f"{dim}, k = {s.k}, {confusion.cv.repeats} repeats")
            ax.grid(False)
            fig.colorbar(image, ax=ax, label="share of the true class",
                         shrink=0.8)
            self._save("confusion", fig)

    def _scree(self, pca: PrincipalComponents) -> None:
        """Plot eigenvalues with the Kaiser line and the cumulative share."""
        n = np.arange(1, len(pca.eigenvalues) + 1)
        kept = n <= pca.max_dim
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 2.8))
            ax_eig, ax_cum = fig.subplots(1, 2)
            ax_eig.bar(n, pca.eigenvalues, width=0.7,
                       color=np.where(kept, CLASS_COLORS[0], "#b6d5f8"))
            ax_eig.axhline(1.0, color=MUTED, linestyle="--", linewidth=1.0)
            ax_eig.annotate("λ = 1 (Kaiser)", (n[-1] + 0.4, 1.0),
                            xytext=(0, 3), textcoords="offset points",
                            ha="right", va="bottom", color=MUTED)
            ax_eig.set(xlabel="component", ylabel="eigenvalue λ", xticks=n)
            cum = 100 * pca.cumulative
            ax_cum.plot(n, cum, "o-", color=CLASS_COLORS[0], markersize=4)
            ax_cum.axvline(pca.max_dim, color=MUTED, linestyle=":",
                           linewidth=1.0)
            kept_share = cum[pca.max_dim - 1]
            right = pca.max_dim > len(n) / 2  # keep the label in the frame
            ax_cum.annotate(f"D = {pca.max_dim}: {kept_share:.1f} %",
                            (pca.max_dim, 2), xytext=(-4 if right else 4, 0),
                            textcoords="offset points",
                            ha="right" if right else "left", va="bottom",
                            color=MUTED)
            ax_cum.set(xlabel="number of components D",
                       ylabel="cumulative variance [%]", xticks=n,
                       ylim=(0, 102))
            for ax in (ax_eig, ax_cum):
                ax.grid(axis="x", visible=False)
            self._save("scree", fig)

    def _scatter(self, pca: PrincipalComponents) -> None:
        """Plot every wine in the PC1-PC2 plane, one colour per class."""
        z = pca.scores(2)
        y = pca.data.y
        share = 100 * pca.explained
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(5.0, 4.0))
            ax = fig.subplots()
            for c, name in enumerate(pca.data.classes):
                ax.scatter(z[y == c, 0], z[y == c, 1], s=22,
                           marker=CLASS_MARKERS[c], color=CLASS_COLORS[c],
                           edgecolors="white", linewidths=0.6, label=name)
            ax.set(xlabel=f"PC1 ({share[0]:.1f} % of variance)",
                   ylabel=f"PC2 ({share[1]:.1f} % of variance)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
            self._save("scatter", fig)

    def _heatmap(self, grid: GridSearch) -> None:
        """Plot the mean score per (D, k), best and 1-SE pairs outlined."""
        mean = 100 * grid.mean
        norm = Normalize(float(mean.min()), float(mean.max()))
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 3.0))
            ax = fig.subplots()
            image = ax.imshow(mean, cmap=BLUES, norm=norm, aspect="auto")
            self._annotate(ax, mean, norm, lambda i, j: f"{mean[i, j]:.1f}",
                           fontsize=7)
            ax.set_xticks(np.arange(len(grid.ks)), map(str, grid.ks))
            ax.set_yticks(np.arange(len(grid.dims)), map(str, grid.dims))
            ax.set(xlabel="neighbours k", ylabel="PCA dimension D")
            ax.grid(False)
            same = grid.best is grid.simplest
            marks = [(grid.best, "-", "best = 1-SE" if same else "best")]
            if not same:
                marks.append((grid.simplest, "--", "1-SE"))
            for score, style, label in marks:
                row, col = self._cell(grid, score)
                ax.add_patch(Rectangle((col - 0.45, row - 0.45), 0.9, 0.9,
                                       fill=False, edgecolor=INK,
                                       linestyle=style, linewidth=1.5,
                                       label=label))
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                      ncols=2)
            metric = METRIC_LABELS[grid.cv.metric]
            fig.colorbar(image, ax=ax, label=f"mean {metric} [%]",
                         pad=0.01)
            self._save("heatmap", fig)

    def _score_k(self, grid: GridSearch) -> None:
        """Plot the score against k, one line per D, and the 1-SE floor."""
        mean = 100 * grid.mean
        shades = BLUES(np.linspace(*ORDINAL, len(grid.dims)))
        best = grid.best
        floor = 100 * (best.mean - best.se)
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 3.4))
            ax = fig.subplots()
            for d, row, color in zip(grid.dims, mean, shades):
                top = d == best.dim
                ax.plot(grid.ks, row, "o-" if top else "-", color=color,
                        linewidth=2.2 if top else 1.0, markersize=4,
                        label=f"D = {d}", zorder=3 if top else 2)
            ax.plot(grid.ks, [100 * s.mean for s in grid.baselines], "--",
                    color=CLASS_COLORS[1], linewidth=1.5, label="no PCA")
            ax.axhline(floor, color=MUTED, linestyle=":", linewidth=1.0)
            ax.annotate(f"best − SE = {floor:.2f} %", (grid.ks[0], floor),
                        xytext=(0, 3), textcoords="offset points",
                        va="bottom", color=MUTED)
            ax.set(xlabel="neighbours k",
                   ylabel=f"mean {METRIC_LABELS[grid.cv.metric]} [%]",
                   xticks=grid.ks,
                   xlim=(grid.ks[0] - 0.5, grid.ks[-1] + 0.5))
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                      ncols=4)
            self._save("score_k", fig)

    @staticmethod
    def _cell(grid: GridSearch, score: Score) -> tuple[int, int]:
        """Return the heatmap row and column of a PCA pair."""
        if score.dim is None:
            raise ValueError("a pair without PCA has no heatmap cell")
        return grid.dims.index(score.dim), grid.ks.index(score.k)

    @staticmethod
    def _annotate(ax: Axes, values: FloatArray, norm: Normalize,
                  text: Any, fontsize: float = 8) -> None:
        """Write ``text(i, j)`` in each cell in the more legible ink."""
        for (i, j), v in np.ndenumerate(values):
            color = INK if Plotter._light(BLUES(norm(v))) else "white"
            ax.text(j, i, text(i, j), ha="center", va="center",
                    color=color, fontsize=fontsize)

    @staticmethod
    def _light(color: Any) -> bool:
        """Return whether dark ink contrasts more than white on ``color``."""
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                  for c in to_rgb(color)]
        lum = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
        ink = 0.0097  # WCAG relative luminance of INK
        return (lum + 0.05) / (ink + 0.05) > 1.05 / (lum + 0.05)

    def _save(self, name: str, fig: Figure) -> None:
        """Save ``fig`` as ``name.pdf`` and ``name.png`` in ``out_dir``."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.out_dir / f"{name}.pdf",
                    metadata={"CreationDate": None})  # same bytes each run
        fig.savefig(self.out_dir / f"{name}.png", dpi=200)
