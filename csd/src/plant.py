"""ZOH discretisation ``F*(z) = (1 - z^-1) Z{F(s) / s}`` of the plant.

The Z-transform is the sum of residues of ``F(s) / s * z / (z - e^(s Ts))``
at the poles of ``F(s) / s``, so the derivation holds for any order ``n``.
"""

from dataclasses import dataclass
from functools import cached_property

import control
import numpy as np
import sympy as sp

s, z = sp.symbols("s z")
T, Ts, d = sp.symbols("T T_s d", positive=True)


def residue(expr: sp.Expr, pole: sp.Expr, mult: int) -> sp.Expr:
    """Return the residue of ``expr`` at ``pole`` of multiplicity ``mult``."""
    regular = sp.cancel(expr * (s - pole) ** mult)
    deriv = sp.diff(regular, s, mult - 1)
    return sp.simplify(deriv.subs(s, pole) / sp.factorial(mult - 1))


@dataclass(frozen=True)
class AstaticPlant:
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
    def coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Return numeric ``(num, den)`` of ``F*(z)``."""
        values = {T: self.time_constant, Ts: self.sample_time}
        num_expr, den_expr = sp.fraction(sp.cancel(self.symbolic.subs(values)))
        num = np.array(sp.Poly(num_expr, z).all_coeffs(), dtype=float)
        den = np.array(sp.Poly(den_expr, z).all_coeffs(), dtype=float)
        num = np.concatenate([np.zeros(len(den) - len(num)), num])
        return num / den[0], den / den[0]

    @property
    def num(self) -> np.ndarray:
        """Return the numerator ``B(z^-1)``."""
        return self.coefficients[0]

    @property
    def den(self) -> np.ndarray:
        """Return the denominator ``A(z^-1)``."""
        return self.coefficients[1]

    @property
    def poles(self) -> np.ndarray:
        """Return the roots of ``A``."""
        return np.roots(self.den)

    @property
    def zeros(self) -> np.ndarray:
        """Return the roots of ``B``."""
        return np.roots(np.trim_zeros(self.num))

    def continuous(self) -> control.TransferFunction:
        """Return ``F(s)`` as a python-control transfer function."""
        lag = np.poly1d([self.time_constant, 1.0]) ** self.order
        return control.tf([1.0], np.polymul([1.0, 0.0], lag.coeffs))

    def discrete(self) -> control.TransferFunction:
        """Return ``F*(z)`` as a python-control transfer function."""
        return control.tf(np.trim_zeros(self.num, "f"), self.den,
                          self.sample_time)

    def verify(self) -> None:
        """Raise ``ValueError`` if ``F*(z)`` differs from ``control``'s ZOH."""
        ref = control.sample_system(self.continuous(), self.sample_time, "zoh")
        own = self.discrete()
        for mine, theirs in ((own.num, ref.num), (own.den, ref.den)):
            a = np.asarray(mine[0][0], float) / own.den[0][0][0]
            b = np.asarray(theirs[0][0], float) / ref.den[0][0][0]
            if a.shape != b.shape or not np.allclose(a, b, atol=1e-10):
                raise ValueError(f"ZOH mismatch: {a} vs {b}")
