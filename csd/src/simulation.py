"""Closed-loop response to a reference step and a load disturbance step."""

from dataclasses import dataclass
from functools import cached_property
from typing import TypedDict

import control
import numpy as np

from .component import Component
from .controller import MultipoleController
from .plant import FloatArray

FINAL_TOL = 1e-3  # absolute final-value tolerance in output units


class Metrics(TypedDict):
    """Reference-step and load metrics; ``nan`` when not available.

    ``iae_step`` ends where the load starts, ``iae`` covers the whole horizon.
    """

    overshoot: float
    rise_time: float
    settling_time: float
    iae_step: float
    iae: float
    u_max: float
    offset: float
    expected_offset: float


class SimulationSummary(TypedDict):
    """Key results of ``Simulation``."""

    load_time: float
    metrics: Metrics
    t: FloatArray
    y: FloatArray
    u: FloatArray


@dataclass(frozen=True)
class Simulation(Component):
    """Closed loop driven by ``w = 1`` and a plant-input load step.

    The load ``disturbance`` starts at the first sample after ``horizon / 2``.
    """

    controller: MultipoleController
    horizon: float
    disturbance: float

    @cached_property
    def time(self) -> FloatArray:
        """Return the sampling instants up to and including ``horizon``."""
        ts = self.controller.plant.sample_time
        steps = int(np.floor(self.horizon / ts + 1e-9))
        if steps < 4:
            raise ValueError("--horizon must cover at least 4 samples")
        return ts * np.arange(steps + 1, dtype=float)

    @property
    def load_time(self) -> float:
        """Return the sampling instant at which the load starts."""
        return float(self.time[np.searchsorted(self.time, self.horizon / 2)])

    @cached_property
    def response(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(t, y, u)``; ``u`` is the controller output."""
        t = self.time
        w, v = np.ones_like(t), self.disturbance * (t >= self.load_time)
        r, f = self.controller.tf(), self.controller.plant.tf()
        loop = self.controller.closed_loop()
        paths = {"wy": loop, "vy": control.feedback(f, r),
                 "wu": control.feedback(r, f), "vu": -loop}
        out = {k: control.forced_response(sys, t, w if k[0] == "w" else v)
               .outputs for k, sys in paths.items()}
        return t, out["wy"] + out["vy"], out["wu"] + out["vu"]

    @property
    def expected_offset(self) -> float:
        """Return the theoretical final ``y - w``: ``v / K`` without S, 0."""
        if self.controller.structure.summation:
            return 0.0
        return self.disturbance / self.controller.gains["K"]

    @cached_property
    def metrics(self) -> Metrics:
        """Return step and load metrics; ``nan`` if the window is too short."""
        t, y, u = self.response
        error = np.abs(1.0 - y) * (t[1] - t[0])
        ref = t < self.load_time if self.disturbance else t >= 0
        step = {"Overshoot": np.nan, "RiseTime": np.nan,
                "SettlingTime": np.nan}
        if np.max(y[ref]) >= 0.9:  # step_info needs the 90 % rise point
            step = control.step_info(self.controller.closed_loop(), T=t[ref],
                                     SettlingTimeThreshold=0.02)
        return Metrics(
            overshoot=step["Overshoot"], rise_time=step["RiseTime"],
            settling_time=step["SettlingTime"],
            iae_step=float(np.sum(error[ref])), iae=float(np.sum(error)),
            u_max=float(np.max(np.abs(u))), offset=float(y[-1] - 1.0),
            expected_offset=self.expected_offset)

    def verify(self) -> None:
        """Raise ``ValueError`` unless the final offset matches theory."""
        name = self.controller.structure.name
        _, y, u = self.response
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(u))):
            raise ValueError(f"{name}: simulation diverged")
        error = abs(self.metrics["offset"] - self.expected_offset)
        if error > FINAL_TOL + 0.02 * abs(self.expected_offset):
            raise ValueError(f"{name}: final offset differs from theory; "
                             "use a longer --horizon")

    def summary(self) -> SimulationSummary:
        """Return the load time, the metrics and the simulated signals."""
        t, y, u = self.response
        return SimulationSummary(load_time=self.load_time,
                                 metrics=self.metrics, t=t, y=y, u=u)
