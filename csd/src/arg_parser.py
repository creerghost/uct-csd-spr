"""Command-line options: the plant constants ``T``, ``n`` and ``Ts``."""

import argparse
import math


class ArgParser:
    """Plant constants parsed from the command line on construction."""

    def __init__(self) -> None:
        """Parse ``sys.argv`` into ``time_constant``, ``order``, ``Ts``."""
        args = self._parse_args()
        self.time_constant: float = args.time_constant
        self.order: int = args.order
        self.sample_time: float = args.sample_time

    @staticmethod
    def _positive(text: str) -> float:
        """Parse ``text`` as a finite float greater than zero."""
        value = float(text)
        if not math.isfinite(value) or value <= 0:
            raise argparse.ArgumentTypeError(
                f"must be finite and > 0, got {text}")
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
        args = parser.parse_args()
        ratio = args.sample_time / args.time_constant
        if not 0.01 <= ratio <= 2:
            parser.error(f"Ts / T must be in [0.01, 2], got {ratio:g}")
        return args
