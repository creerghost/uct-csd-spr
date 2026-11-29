"""Entry point: ``uv run python -m src [--time-constant T] ...``."""

import argparse
import json
from pathlib import Path

import numpy as np

from .plant import AstaticPlant

BUILD_DIR = Path("build")


def positive(text: str) -> float:
    """Parse ``text`` as a float greater than zero for argparse."""
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def parse_args() -> argparse.Namespace:
    """Return the plant constants given on the command line."""
    parser = argparse.ArgumentParser(
        prog="src", description="Discrete control of 1 / (s (T s + 1)^n).")
    parser.add_argument("--time-constant", type=positive, default=1.0,
                        help="lag time constant T in s (default: 1)")
    parser.add_argument("--order", type=int, choices=range(1, 7), default=2,
                        metavar="{1..6}", help="number of lags n (default: 2)")
    parser.add_argument("--sample-time", type=positive, default=0.25,
                        help="sampling period Ts in s (default: 0.25)")
    return parser.parse_args()


def report_plant(plant: AstaticPlant) -> None:
    """Print ``plant`` and save it to ``build/plant.json``."""
    np.set_printoptions(precision=10, suppress=True)
    print(f"F*(z) = {plant.latex}")
    print(f"b (z^-1): {plant.num}")
    print(f"a (z^-1): {plant.den}")
    print(f"poles: {np.round(plant.poles, 6)}")
    print(f"zeros: {np.round(plant.zeros, 6)}")
    data = {"sample_time": plant.sample_time, "num": plant.num.tolist(),
            "den": plant.den.tolist(), "latex": plant.latex,
            "poles": [[p.real, p.imag] for p in plant.poles],
            "zeros": [[q.real, q.imag] for q in plant.zeros]}
    BUILD_DIR.mkdir(exist_ok=True)
    (BUILD_DIR / "plant.json").write_text(json.dumps(data, indent=2))


def main() -> None:
    """Run every implemented stage for the constants on the command line."""
    args = parse_args()
    print(f"F(s) = 1 / (s ({args.time_constant:g} s + 1)^{args.order}), "
          f"Ts = {args.sample_time:g} s")
    plant = AstaticPlant(args.time_constant, args.order, args.sample_time)
    plant.verify()
    report_plant(plant)


if __name__ == "__main__":
    main()
