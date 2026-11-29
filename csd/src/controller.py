"""P, PD and PSD controllers tuned by the multiple dominant pole method."""

from dataclasses import dataclass
from enum import Enum
from typing import Self, TypedDict

import control
import numpy as np
import sympy as sp

from .component import Component
from .plant import AstaticPlant, ComplexArray, FloatArray, z_inverse_tf

z, alpha_sym = sp.symbols("z alpha")


class Structure(Enum):
    """Controller structure: number of ``q`` coefficients, summation term."""

    P = (1, False)
    PD = (2, False)
    PSD = (3, True)

    @property
    def size(self) -> int:
        """Return the number of coefficients of ``Q(z^-1)``."""
        return self.value[0]

    @property
    def summation(self) -> bool:
        """Return True if the structure has an integrating S term."""
        return self.value[1]

    @property
    def den(self) -> FloatArray:
        """Return ``P(z^-1)``: ``1 - z^-1`` with a summation term, else 1."""
        return np.array([1.0, -1.0] if self.summation else [1.0])


class Gains(TypedDict):
    """Positional PSD parameters; ``Ti = inf`` and ``Td = 0`` when absent."""

    K: float
    Ti: float
    Td: float


class ControllerSummary(TypedDict):
    """Key results of ``MultipoleController``."""

    alpha: float
    q: FloatArray
    gains: Gains
    poles: ComplexArray


@dataclass(frozen=True)
class MultipoleController(Component):
    """Controller ``Q(z^-1) / P(z^-1)`` with multiple dominant pole ``alpha``.

    ``q`` holds the coefficients of ``Q`` in ascending powers of ``z^-1``.
    """

    plant: AstaticPlant
    structure: Structure
    alpha: float
    q: FloatArray

    @classmethod
    def design(cls, plant: AstaticPlant, structure: Structure) -> Self:
        """Return the controller with the fastest stable dominant pole."""
        m = structure.size
        q = sp.symbols(f"q0:{m}")
        d = plant.characteristic(structure.den, np.array(q, dtype=object))
        d_z = sum(c * z ** (len(d) - 1 - k) for k, c in enumerate(d))
        eqs = [sp.diff(d_z, z, j).subs(z, alpha_sym) for j in range(m + 1)]
        q_of_alpha = sp.solve(eqs[:m], q, dict=True)[0]
        last = sp.numer(sp.together(eqs[m].subs(q_of_alpha)))
        coeffs = sp.Poly(last, alpha_sym).all_coeffs()
        roots = np.roots(np.array(coeffs, dtype=float))
        for root in sorted(r.real for r in roots if abs(r.imag) < 1e-9):
            if not 0 < root < 1:
                continue
            values = [float(q_of_alpha[s].subs(alpha_sym, root)) for s in q]
            candidate = cls(plant, structure, root, np.array(values))
            if candidate.dominant:
                return candidate
        raise ValueError(f"no stable dominant pole for {structure.name}")

    @property
    def gains(self) -> Gains:
        """Return ``K``, ``Ti``, ``Td`` of ``K (1 + Ts/(Ti S) + Td S/Ts)``.

        ``S = 1 - z^-1``; ``Ti = inf`` and ``Td = 0`` mark absent terms.
        """
        p, has_sum = self.structure.den, self.structure.summation
        terms = {"K": p, "I": np.array([1.0]), "D": np.convolve(p, [1, -1])}
        names = (["K", "I", "D"] if has_sum else ["K", "D"])[:len(self.q)]
        basis = np.zeros((len(self.q), len(names)))
        for i, name in enumerate(names):
            basis[:len(terms[name]), i] = terms[name][:len(self.q)]
        r = dict(zip(names, np.linalg.solve(basis, self.q).tolist()))
        k, ts = r["K"], self.plant.sample_time
        return Gains(K=k, Ti=ts * k / r["I"] if "I" in r else float("inf"),
                     Td=ts * r["D"] / k if "D" in r else 0.0)

    def tf(self) -> control.TransferFunction:
        """Return ``R(z)`` as a python-control transfer function."""
        return z_inverse_tf(self.q, self.structure.den, self.plant.sample_time)

    def closed_loop(self) -> control.TransferFunction:
        """Return the reference-to-output transfer function."""
        return control.feedback(self.tf() * self.plant.tf(), 1)

    @property
    def dominant(self) -> bool:
        """Tell if ``alpha`` is an ``m + 1``-fold pole above all the others."""
        d = self.plant.characteristic(self.structure.den, self.q)
        mult = self.structure.size + 1
        rest, remainder = np.polydiv(d, np.poly([self.alpha] * mult))
        if np.max(np.abs(remainder)) > 1e-8 * np.max(np.abs(d)):
            return False
        return bool(np.all(np.abs(np.roots(rest)) < self.alpha))

    def verify(self) -> None:
        """Raise ``ValueError`` unless ``alpha`` dominates in a stable loop."""
        if not self.dominant:
            raise ValueError(f"{self.structure.name}: alpha not dominant")
        if np.max(np.abs(self.closed_loop().poles())) >= 1:
            raise ValueError(f"{self.structure.name}: closed loop unstable")

    def summary(self) -> ControllerSummary:
        """Return ``alpha``, ``q``, the gains and the closed-loop poles."""
        return ControllerSummary(alpha=self.alpha, q=self.q, gains=self.gains,
                                 poles=self.closed_loop().poles())
