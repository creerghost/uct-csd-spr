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
$T_s/T$ is limited to $[0.01, 2]$: with faster sampling all poles crowd
towards $z=1$ and the multiple pole cannot be resolved in double precision.
$F^*(z)$ is evaluated with 50 digits before rounding, because its numerator
coefficients cancel heavily for small $T_s$. `verify()` compares it with
`control.sample_system` relative to the coefficient scale ($10^{-6}$); that
reference itself loses accuracy for high order and fast sampling, so such
cases (e.g. $n=4$ with $T_s/T\le0.02$, $n=6$ with $T_s/T\le0.1$) stop with
an error instead of passing unchecked. JSON output uses `null` for
an absent $T_i$.

`uv.lock` is committed so dependency versions are pinned.

## Task plan

| # | Task | Status |
|---|------|--------|
| 1 | Project scaffold, derivation of $F^*(z)$ (`src/plant.py`) | done |
| 2 | P, PD, PSD design by multiple dominant pole (`src/controller.py`) | done |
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

## Task 2 — P, PD, PSD by the multiple dominant pole method

**Controllers** (velocity form for PSD, $S = 1-z^{-1}$):

$$
R(z)=\frac{Q(z^{-1})}{P(z^{-1})},\qquad
\begin{aligned}
\text{P:}&\ Q=q_0, & P&=1,\\
\text{PD:}&\ Q=q_0+q_1z^{-1}, & P&=1,\\
\text{PSD:}&\ Q=q_0+q_1z^{-1}+q_2z^{-2}, & P&=1-z^{-1}.
\end{aligned}
$$

The plant already integrates, so P and PD track a step without offset; the
summation term of PSD is there to reject load disturbances.

**Method** (Vítečková, Víteček — *metoda násobného dominantního pólu*).
The closed-loop characteristic polynomial is

$$D(z^{-1}) = A(z^{-1})P(z^{-1}) + B(z^{-1})Q(z^{-1}).$$

A controller with $m$ coefficients is tuned so that $D$ (written in positive
powers of $z$) has one real pole $\alpha$ of multiplicity $m+1$:

$$D^{(j)}(\alpha)=0,\qquad j=0,\dots,m .$$

These are $m+1$ equations in $q_0,\dots,q_{m-1},\alpha$. They are linear in
$q$, so SymPy solves the first $m$ for $q(\alpha)$; substituting into the
last gives a polynomial in $\alpha$. Its real roots in $(0,1)$ are tried in
increasing order (fastest first) and the first one that is **dominant** —
$D/(z-\alpha)^{m+1}$ has all roots with $|p|<\alpha$ — is kept. The controller
never cancels $B$, so the loop stays internally stable; the
non-minimum-phase sampling zero $z=-3.30$ is retained in the closed-loop
numerator $BQ$ and still shapes the transient.

**Physical gains.** $Q$ is matched to the positional PSD
$K\left[1+\frac{T_s}{T_iS}+\frac{T_d}{T_s}S\right]$ multiplied by $P$:

$$Q = K\,P + K\frac{T_s}{T_i} + K\frac{T_d}{T_s}\,P\,S ,$$

one linear solve for all structures (absent terms: $T_i=\infty$, $T_d=0$).

**Results** ($T=1$, $n=2$, $T_s=0.25$):

| | $\alpha$ | $s=\ln\alpha/T_s$ | $q$ | $K$ | $T_i$ [s] | $T_d$ [s] |
|---|---|---|---|---|---|---|
| P   | 0.922175 | −0.324 | 0.142145 | 0.142145 | ∞ | 0 |
| PD  | 0.852544 | −0.638 | 1.337427, −1.074504 | 0.262923 | ∞ | 1.0217 |
| PSD | 0.889374 | −0.469 | 2.007751, −3.571353, 1.575901 | 0.419550 | 8.5279 | 0.9390 |

- P agrees with the continuous multiple-pole result for
  $1/(s(s+1)^2)$: $s=-1/3$, $K=4/27=0.148$.
- PD gives the fastest dominant pole; adding the summation term (PSD)
  slows it down, the usual price of integral action.
- `verify()` re-checks multiplicity and dominance on the numeric $D$ and
  that all closed-loop poles lie inside the unit circle; every closed
  loop has unit DC gain.

### Files

- `src/plant.py` — `AstaticPlant`: symbolic ZOH derivation (cached),
  numeric coefficients, characteristic polynomial `A P + B Q`,
  python-control objects, `verify()`.
- `src/controller.py` — `Structure` (P/PD/PSD), `MultipoleController`.
- `src/__main__.py` — entry point: runs every stage.
- `src/arg_parser.py` — `ArgParser`: parses and validates the plant
  constants when constructed.
- `src/results.py` — `ResultWriter`: prints results and writes
  `build/plant.json`, `build/controllers.json`.
- `pyproject.toml`, `uv.lock` — dependencies, mypy and flake8 config
  (via `flake8-pyproject`).
- `Makefile` — `install`, `run`, `lint`, `clean`, `fclean`.
