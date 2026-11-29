"""Astatic plant and its ZOH ``F*(z)``, derived by residues for any order."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, TypedDict

import control
import numpy as np
import numpy.typing as npt
import sympy as sp

from .component import Component

s, z = sp.symbols("s z")
T, Ts, d = sp.symbols("T T_s d", positive=True)
FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]
PRECISION = 50  # digits for evaluating F*(z): its coefficients cancel heavily


def residue(expr: sp.Expr, pole: sp.Expr, mult: int) -> sp.Expr:
    """Return the residue of ``expr`` at ``pole`` of multiplicity ``mult``."""
    regular = sp.cancel(expr * (s - pole) ** mult)
    deriv = sp.diff(regular, s, mult - 1)
    return sp.simplify(deriv.subs(s, pole) / sp.factorial(mult - 1))


def z_inverse_tf(num: FloatArray, den: FloatArray,
                 ts: float) -> control.TransferFunction:
    """Return ``num(z^-1) / den(z^-1)`` as a transfer function in ``z``."""
    width = max(len(num), len(den))
    num = np.pad(num, (0, width - len(num)))
    den = np.pad(den, (0, width - len(den)))
    return control.tf(np.trim_zeros(num, "f"), den, ts)


class PlantSummary(TypedDict):
    """Key results of ``AstaticPlant``."""

    time_constant: float
    order: int
    sample_time: float
    num: FloatArray
    den: FloatArray
    poles: ComplexArray
    zeros: ComplexArray
    latex: str


@dataclass(frozen=True)
class AstaticPlant(Component):
    """Plant ``F(s) = 1 / (s (T s + 1)^n)`` sampled through a ZOH every Ts.

    Discrete coefficients are in ascending powers of ``z^-1``, ``den[0] = 1``.
    """

    time_constant: float
    order: int
    sample_time: float

    @cached_property
    def symbolic(self) -> sp.Expr:
        """Return ``F*(z)`` as an expression in ``z``, ``T`` and ``T_s``."""
        kernel = z / (s**2 * (T * s + 1) ** self.order * (z - sp.exp(s * Ts)))
        image = residue(kernel, sp.Integer(0), 2)
        image += residue(kernel, -1 / T, self.order)
        return sp.factor(sp.simplify((z - 1) / z * image))

    @cached_property
    def latex(self) -> str:
        """Return ``F*(z)`` in LaTeX, lag pole ``d = exp(-T_s / T)``."""
        in_d = sp.expand(self.symbolic.subs(Ts, -T * sp.log(d)))
        num, den = sp.fraction(sp.factor(sp.simplify(in_d)))
        num = sp.expand(sp.expand(num).subs(sp.log(d), -Ts / T))
        coeffs = sp.Poly(num, z).all_coeffs()
        terms = [sp.factor(c) * z ** (len(coeffs) - 1 - k)
                 for k, c in enumerate(coeffs)]
        return str(sp.latex(sp.Add(*terms, evaluate=False) / sp.factor(den)))

    @cached_property
    def coefficients(self) -> tuple[FloatArray, FloatArray]:
        """Return numeric ``(num, den)`` of ``F*(z)``."""
        values = {T: sp.Float(self.time_constant, PRECISION),
                  Ts: sp.Float(self.sample_time, PRECISION)}
        expr = sp.cancel(self.symbolic.subs(values).evalf(PRECISION))
        num_expr, den_expr = sp.fraction(expr)
        num = np.array(sp.Poly(num_expr, z).all_coeffs(), dtype=float)
        den = np.array(sp.Poly(den_expr, z).all_coeffs(), dtype=float)
        num = np.concatenate([np.zeros(len(den) - len(num)), num])
        return num / den[0], den / den[0]

    @property
    def num(self) -> FloatArray:
        """Return the numerator ``B(z^-1)``."""
        return self.coefficients[0]

    @property
    def den(self) -> FloatArray:
        """Return the denominator ``A(z^-1)``."""
        return self.coefficients[1]

    def characteristic(self, p: FloatArray,
                       q: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Return ``A P + B Q`` in ``z^-1`` for a controller ``Q / P``.

        Works for numeric ``q`` and for SymPy symbols in an object array.
        """
        ap, bq = np.convolve(self.den, p), np.convolve(self.num, q)
        return np.polyadd(ap[::-1], bq[::-1])[::-1]

    def continuous(self) -> control.TransferFunction:
        """Return ``F(s)`` as a python-control transfer function."""
        lag = np.poly1d([self.time_constant, 1.0]) ** self.order
        return control.tf([1.0], np.polymul([1.0, 0.0], lag.coeffs))

    def tf(self) -> control.TransferFunction:
        """Return ``F*(z)`` as a python-control transfer function."""
        return z_inverse_tf(self.num, self.den, self.sample_time)

    def verify(self) -> None:
        """Raise ``ValueError`` if ``F*(z)`` differs from ``control``'s ZOH."""
        ref = control.sample_system(self.continuous(), self.sample_time, "zoh")
        own = self.tf()
        for mine, theirs in ((own.num, ref.num), (own.den, ref.den)):
            a = np.asarray(mine[0][0], float) / own.den[0][0][0]
            b = np.asarray(theirs[0][0], float) / ref.den[0][0][0]
            scale = np.max(np.abs(b))
            if a.shape != b.shape or np.max(np.abs(a - b)) > 1e-6 * scale:
                raise ValueError("F*(z) disagrees with control.sample_system;"
                                 " use a longer Ts or a lower order")

    def summary(self) -> PlantSummary:
        """Return constants, coefficients, poles, zeros and LaTeX ``F*(z)``."""
        tf = self.tf()
        return PlantSummary(
            time_constant=self.time_constant, order=self.order,
            sample_time=self.sample_time, num=self.num, den=self.den,
            poles=tf.poles(), zeros=tf.zeros(), latex=self.latex)
