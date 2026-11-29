# Discrete P, PD and PSD Control of an Astatic Plant (Multiple-Pole Placement)

UCT Prague — Sensorics and Cybernetics in Chemistry — Control Systems Design.

> Pro astatický systém $F(s)=\dfrac{1}{s(Ts+1)^n}$ a vhodně zvolenou periodu
> vzorkování $T_s$ odvoďte diskrétní přenos $F^*(z)$ a navrhněte P, PD, PSD
> regulátory, např. metodou multipole. $T=1$, $n=2$, $T_s=1/4$.

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) (Python 3.14 is fetched automatically).

```sh
make install            # uv sync (creates .venv from uv.lock)
make run                # uv run python -m src (defaults T=1, n=2, Ts=0.25)
make run ARGS="--order 3 --sample-time 0.5"
make lint               # flake8 (PEP 257 docstrings) + mypy --strict
make clean              # caches and build/
make fclean             # clean + .venv
```

Plant constants are CLI options (`--time-constant`, `--order`,
`--sample-time`; see `uv run python -m src -h`). Output goes to `build/`.

`uv.lock` is committed so dependency versions are pinned.

## Task plan

| # | Task | Status |
|---|------|--------|
| 1 | Project scaffold, derivation of $F^*(z)$ (`src/plant.py`) | done |
| 2 | P, PD, PSD design by multiple-pole placement (`src/controllers.py`) | pending |
| 3 | Closed-loop simulation, figures, stability/performance tables | pending |
| 4 | LaTeX report (`report/`) | pending |

## Task 1 — Discrete plant $F^*(z)$

**Choice of $T_s$.** The plant has an integrator and a double lag with
$T=1$ s. The assigned $T_s = 0.25$ s $= T/4$ is within the usual rule
$T_s \approx (0.1\text{–}0.25)\,T_{\text{dom}}$: four samples per lag time
constant (≈ 20 samples over the open-loop 95 % step of the lag part),
while the sampled poles stay well away from $z=1$ for numerical conditioning.

**Derivation.** With a zero-order hold,

$$
F^*(z) = (1-z^{-1})\,\mathcal{Z}\!\left\{\frac{F(s)}{s}\right\}
       = \frac{z-1}{z}\sum_{p}\operatorname{Res}_{s=p}
         \frac{1}{s^2(Ts+1)^n}\,\frac{z}{z-e^{sT_s}} .
$$

`src/plant.py` evaluates the residues symbolically (SymPy) at the double pole
$s=0$ and the $n$-fold pole $s=-1/T$, so it is valid for any $n$.
For $n=2$, with $d=e^{-T_s/T}$:

$$
F^*(z)=\frac{b_1z^2+b_2z+b_3}{(z-1)(z-d)^2},\quad
\begin{aligned}
b_1 &= T_s(1+d)-2T(1-d),\\
b_2 &= 2T(1-d^2)-4T_s d,\\
b_3 &= d\,b_1 .
\end{aligned}
$$

**Numbers** ($T=1$, $T_s=0.25$, $d=e^{-0.25}=0.778801$):

$$
F^*(z)=\frac{0.0023017619z^{-1}+0.0081378975z^{-2}+0.0017926140z^{-3}}
{1-2.5576015661z^{-1}+2.1641322259z^{-2}-0.6065306597z^{-3}}
$$

- poles: $z=1$ (integrator preserved), $z=d=0.7788$ (double);
- zeros: $z=-0.2360$, $z=-3.2995$ — the second is **outside the unit circle**
  (sampling zero, typical for relative degree 3 with fast sampling). The
  controller design must therefore not cancel the plant numerator.

The symbolic result is asserted to match `control.sample_system(..., "zoh")`
to $10^{-10}$. Output is written to `build/plant.json` (consumed by the report).

### Files

- `src/plant.py` — `AstaticPlant`: symbolic ZOH derivation (cached),
  numeric coefficients, poles/zeros, python-control objects, `verify()`.
- `src/__main__.py` — argparse entry point, prints results and writes
  `build/plant.json`.
- `pyproject.toml`, `uv.lock` — dependencies, mypy and flake8 config
  (via `flake8-pyproject`).
- `Makefile` — `install`, `run`, `lint`, `clean`, `fclean`.
