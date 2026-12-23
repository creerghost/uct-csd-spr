"""Figures for the Czech report: plant, closed-loop poles, responses."""

from dataclasses import dataclass
from typing import Any

import control
import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter
from matplotlib.typing import RcKeyType

from ..controller import MultipoleController
from ..plant import AstaticPlant
from ..simulation import Simulation
from .base import Writer

COLORS = {"P": "#2a78d6", "PD": "#eb6834", "PSD": "#1baf7a"}
MARKERS = {"P": "o", "PD": "s", "PSD": "^"}
MUTED = "#52514e"
STYLE: dict[RcKeyType, Any] = {
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": "#0b0b0b",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "xtick.color": MUTED,
    "ytick.color": MUTED, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.bbox": "tight"}


class CommaFormatter(ScalarFormatter):
    """Default tick labels with a decimal comma."""

    def __call__(self, x: float, pos: int | None = None) -> str:
        """Return the label of tick ``x``."""
        return super().__call__(x, pos).replace(".", ",")


@dataclass(frozen=True)
class Plotter(Writer):
    """Save every figure as PDF (for LaTeX) and PNG (for the README)."""

    def plant(self, plant: AstaticPlant) -> None:
        """Plot the continuous step response against its ZOH samples."""
        ts = plant.sample_time
        k = ts * np.arange(max(10, int(np.ceil(5 * plant.time_constant / ts)))
                           + 1)
        t_end = float(k[-1])
        t = np.linspace(0.0, t_end, 500)
        y = control.step_response(plant.continuous(), T=t).outputs
        y_k = control.step_response(plant.tf(), T=k).outputs
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 2.8))
            ax = fig.subplots()
            ax.plot(t, y, color=COLORS["P"], label="F(s), spojitá")
            ax.plot(k, y_k, "o", color=COLORS["PD"], markersize=4,
                    label=f"F*(z), vzorky po {self._num(ts)} s")
            ax.set(xlabel="t [s]", ylabel="y", xlim=(0, t_end))
            ax.legend(loc="upper left")
            self._save("plant", fig)

    def controllers(self, controllers: list[MultipoleController]) -> None:
        """Plot the closed-loop poles: full unit circle and a dominant zoom."""
        poles = {c.structure.name: c.closed_loop().poles()
                 for c in controllers}
        low = min(c.alpha for c in controllers)
        margin = 0.25 * (1 - low) + 0.02
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 3.0))
            axes = fig.subplots(1, 2)
            circle = np.exp(1j * np.linspace(0, 2 * np.pi, 400))
            for ax in axes:
                ax.plot(circle.real, circle.imag, color=MUTED, linewidth=0.8)
                for c in controllers:
                    p, name = poles[c.structure.name], c.structure.name
                    ax.plot(p.real, p.imag, MARKERS[name], color=COLORS[name],
                            markersize=7, markerfacecolor="none",
                            markeredgewidth=1.5,
                            label=f"{name}: {c.structure.size + 1}× α = "
                            f"{self._num(c.alpha, '.4f')}")
                ax.set(xlabel="Re z", ylabel="Im z", aspect="equal")
            half = (1.0 - low + margin) / 2
            axes[0].set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
            axes[1].set(xlim=(low - margin, 1.0), ylim=(-half, half),
                        ylabel="", title="detail dominantních pólů")
            fig.legend(*axes[0].get_legend_handles_labels(),
                       loc="outside upper center", ncols=3)
            self._save("poles", fig)

    def simulations(self, simulations: list[Simulation]) -> None:
        """Plot ``y`` with the reference and ``u`` below it, as staircases.

        ``u`` is stacked in reverse so the larger kicks do not hide the others.
        """
        first = simulations[0]
        with rc_context(STYLE):
            fig = Figure(layout="constrained", figsize=(6.3, 4.6))
            ax_y, ax_u = fig.subplots(2, 1, sharex=True)
            for i, s in enumerate(simulations):
                t, y, u = s.response
                name = s.controller.structure.name
                ax_y.plot(t, y, drawstyle="steps-post", color=COLORS[name],
                          label=name)
                ax_u.plot(t, u, drawstyle="steps-post", color=COLORS[name],
                          zorder=3 - 0.1 * i)
            t = first.response[0]
            ax_y.plot(t, np.ones_like(t), "--", color=MUTED, linewidth=1.0,
                      label="w")
            for ax in (ax_y, ax_u):
                ax.axvline(first.load_time, color=MUTED, linestyle=":",
                           linewidth=1.0)
            ax_y.annotate(f" porucha v = {self._num(first.disturbance)}",
                          (first.load_time, 0.05), color=MUTED,
                          xycoords=("data", "axes fraction"))
            ax_y.set(ylabel="y")
            ax_u.set(xlabel="t [s]", ylabel="u", xlim=(0, t[-1]))
            ax_y.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                        ncols=4)
            self._save("response", fig)

    @staticmethod
    def _num(value: float, spec: str = "g") -> str:
        """Return ``value`` formatted by ``spec`` with a decimal comma."""
        return format(value, spec).replace(".", ",")

    def _save(self, name: str, fig: Figure) -> None:
        """Save ``fig`` as ``name.pdf`` and ``name.png`` in ``out_dir``."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for ax in fig.axes:
            ax.xaxis.set_major_formatter(CommaFormatter())
            ax.yaxis.set_major_formatter(CommaFormatter())
        fig.savefig(self.out_dir / f"{name}.pdf",
                    metadata={"CreationDate": None})  # same bytes each run
        fig.savefig(self.out_dir / f"{name}.png", dpi=200)
