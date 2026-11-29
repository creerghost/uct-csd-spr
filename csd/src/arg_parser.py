"""Command-line options: plant constants and simulation settings."""

import argparse
import math


class ArgParser:
    """Plant and simulation settings parsed from the command line."""

    def __init__(self) -> None:
        """Parse ``sys.argv``; invalid options exit with the usage line."""
        args = self._parse_args()
        self.time_constant: float = args.time_constant
        self.order: int = args.order
        self.sample_time: float = args.sample_time
        self.horizon: float = args.horizon
        self.disturbance: float = args.disturbance

    @staticmethod
    def _finite(text: str) -> float:
        """Parse ``text`` as a finite float."""
        value = float(text)
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"must be finite, got {text}")
        return value

    @classmethod
    def _positive(cls, text: str) -> float:
        """Parse ``text`` as a finite float greater than zero."""
        value = cls._finite(text)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
        return value

    def _parse_args(self) -> argparse.Namespace:
        """Return the parsed options; exit with usage if they are invalid."""
        parser = argparse.ArgumentParser(
            prog="src", description="Discrete control of 1 / (s (T s + 1)^n).")
        parser.add_argument("--time-constant", type=self._positive,
                            default=1.0,
                            help="lag time constant T in s (default: 1)")
        parser.add_argument("--order", type=int, choices=range(1, 7),
                            default=2, metavar="{1..6}",
                            help="number of lags n (default: 2)")
        parser.add_argument("--sample-time", type=self._positive,
                            default=0.25,
                            help="sampling period Ts in s (default: 0.25)")
        parser.add_argument("--horizon", type=self._positive, default=60.0,
                            help="simulated time in s (default: 60)")
        parser.add_argument("--disturbance", type=self._finite, default=0.05,
                            help="plant-input load step at horizon / 2 "
                            "(default: 0.05)")
        args = parser.parse_args()
        ratio = args.sample_time / args.time_constant
        if not 0.01 <= ratio <= 2:
            parser.error(f"Ts / T must be in [0.01, 2], got {ratio:g}")
        return args
