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
make run ARGS="--order 3 --sample-time 0.5 --horizon 100"
make run ARGS="--horizon 80 --disturbance 0.1"
make report             # make run, then report/report.pdf (pdflatex)
make lint               # flake8 (PEP 257 docstrings) + mypy --strict
make clean              # caches, build/ and LaTeX aux files
make fclean             # clean + .venv
```

Plant constants (`--time-constant`, `--order`, `--sample-time`) and
simulation settings (`--horizon`, `--disturbance`) are CLI options; see
`uv run python -m src -h`. Tables and JSON go to `build/` (ignored by git),
figures to `figures/` (committed, PDF for LaTeX and PNG for this README).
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
| 3 | Closed-loop simulation and figures (`src/simulation.py`, `src/output/`) | done |
| 4 | LaTeX report (`report/`, `src/output/tex.py`) | done |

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

The symbolic result is checked against `control.sample_system(..., "zoh")`
(relative tolerance $10^{-6}$). Output is written to `build/plant.json`.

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

## Task 3 — Closed-loop simulation

**Scenario.** Unit reference step $w=1$ at $t=0$ and a load step $v$ added
to the plant input at half the horizon (defaults: $v=0.05$ at 30 s,
horizon 60 s). Signals are computed at the sampling instants with
`control.forced_response` on four closed-loop paths:

$$
y = \frac{RF}{1+RF}\,w + \frac{F}{1+RF}\,v,\qquad
u = \frac{R}{1+RF}\,w - \frac{RF}{1+RF}\,v .
$$

**Expected offset.** The plant integrates, so at steady state its input
$u+v$ must vanish. Without the summation term $u=K(w-y)$, hence
$y_\infty-w=v/K$; PSD integrates the error and removes it.
`Simulation.verify()` checks that the final offset matches this theory
within $10^{-3} + 2\,\%$ of the expected offset (and fails with a hint to
use a longer `--horizon` otherwise). The time grid ends at the last sample
not after the horizon, and the load starts at the first sample from its
middle; step metrics are shown as `-` (JSON `null`) if the response does
not reach 90 % before the load.

**Results** ($T=1$, $n=2$, $T_s=0.25$; overshoot, rise and 2 % settling
time from `control.step_info` on the reference part; IAE$_w$ ends where the
load starts, IAE covers the whole horizon):

| | OS [%] | $t_r$ [s] | $t_s$ [s] | IAE$_w$ | IAE | $\max\lvert u\rvert$ | offset | theory $v/K$ |
|---|---|---|---|---|---|---|---|---|
| P   | 0.00  | 10.50 | 19.00 | 7.032 | 15.197 | 0.142 | 0.3515 | 0.3518 |
| PD  | 0.00  | 5.75  | 10.50 | 3.803 | 8.638  | 1.337 | 0.1902 | 0.1902 |
| PSD | 28.99 | 2.75  | 19.50 | 4.676 | 5.693  | 2.008 | 0.0002 | 0      |

![Closed-loop responses](figures/response.png)

- P is aperiodic but slow; PD is about twice as fast, still without
  overshoot, at the price of a derivative kick $u(0)=q_0=1.34$.
- PSD is the only one that rejects the load ($y\to w$), but it overshoots
  by 29 %: the integral adds a closed-loop zero, and the multiple pole only
  fixes the poles. It rises fastest but settles last, and its initial kick
  is the largest, $q_0=2.01$.
- PD has the smallest IAE for the reference step alone; PSD wins over the
  whole horizon because it removes the load.
- The P offset (0.3515 vs 0.3518) has not fully decayed 30 s after the
  load; the slowest loop needs the longest horizon.

![Closed-loop poles](figures/poles.png)

Each $\alpha$ is the rightmost closed-loop pole with multiplicity
$m+1$ (2, 3, 4 coincident markers); the remaining poles lie closer to the
origin (the $z^{-1}$ terms of PD and PSD each add one near $z=0$, at
$-0.003$ and $-0.005$).

![Plant step response](figures/plant.png)

The ZOH samples of $F^*(z)$ lie exactly on the continuous step response of
$F(s)$, a visual check of Task 1.

## Task 4 — LaTeX report

[`report/report.pdf`](report/report.pdf) (committed) is built from
`report/report.tex` by `make report`. It is written in Czech, and so are the
labels of the figures; numbers use decimal commas. The command runs the
program first and then `pdflatex` twice (for cross-references). The report
covers the choice of
$T_s$, the residue derivation of $F^*(z)$ (both residues for $n=2$ written
out), the controller structures and their relation to $K$, $T_i$, $T_d$,
the multiple dominant pole method, the simulation and a conclusion.

No result is typed into the report by hand. `TexWriter`
(`src/output/tex.py`) is a third `Writer`; it saves `build/tex/plant.tex`,
`controllers.tex` and `simulation.tex` as `\newcommand` macros (e.g.
`\AlphaPSD`, `\OffsetP`, `\ControllerRows`), which `report.tex` inputs
next to the figures in `figures/*.pdf`. Running `make report ARGS=...`
updates every table, figure and number for other options; the discussion
text describes the assigned case. Only base LaTeX packages (amsmath,
array, fontenc, geometry, graphicx) and `lmodern` are used; Czech names are
set by hand and hyphenation is off, so babel-czech is not needed.

### Files

- `src/plant.py` — `AstaticPlant`: symbolic ZOH derivation (cached),
  numeric coefficients, characteristic polynomial `A P + B Q`,
  python-control objects, `verify()`.
- `src/controller.py` — `Structure` (P/PD/PSD), `MultipoleController`.
- `src/__main__.py` — entry point: builds every component, verifies them,
  passes them to every writer.
- `src/component.py` — `Component` ABC: `verify()` and a typed `summary()`
  (`TypedDict` per class), shared
  by the plant, controllers and simulations.
- `src/simulation.py` — `Simulation`: responses, metrics, offset theory.
- `src/arg_parser.py` — `ArgParser`: parses and validates plant and simulation
  options when constructed.
- `src/output/` — `Writer` ABC (one method per stage) with
  `ResultWriter` (console tables, `build/*.json`), `Plotter`
  (`figures/*.pdf|png`) and `TexWriter` (`build/tex/*.tex` macros).
- `report/report.tex`, `report/report.pdf` — the report.
- `pyproject.toml`, `uv.lock` — dependencies, mypy and flake8 config
  (via `flake8-pyproject`).
- `Makefile` — `install`, `run`, `report`, `lint`, `clean`, `fclean`.
