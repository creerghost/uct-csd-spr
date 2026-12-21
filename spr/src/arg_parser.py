"""Command-line options of the PCA and k-NN study."""

import argparse

from .validation import METRIC_LABELS


class ArgParser:
    """Study settings parsed from the command line."""

    def __init__(self) -> None:
        """Parse ``sys.argv``; invalid options exit with the usage line."""
        args = self._parse_args()
        self.max_dim: int = args.max_dim
        self.max_k: int = args.max_k
        self.folds: int = args.folds
        self.repeats: int = args.repeats
        self.seed: int = args.seed
        self.metric: str = args.metric

    @staticmethod
    def _natural(text: str) -> int:
        """Parse ``text`` as an integer of at least zero."""
        value = int(text)
        if value < 0:
            raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
        return value

    @classmethod
    def _positive(cls, text: str) -> int:
        """Parse ``text`` as an integer of at least one."""
        value = cls._natural(text)
        if value < 1:
            raise argparse.ArgumentTypeError(f"must be >= 1, got {text}")
        return value

    @classmethod
    def _odd(cls, text: str) -> int:
        """Parse ``text`` as an odd positive integer."""
        value = cls._positive(text)
        if value % 2 == 0:
            raise argparse.ArgumentTypeError(f"must be odd, got {text}")
        return value

    def _parse_args(self) -> argparse.Namespace:
        """Return the parsed options; exit with usage if they are invalid."""
        parser = argparse.ArgumentParser(
            prog="src", description="PCA dimension and k-NN neighbourhood "
            "chosen by cross-validation on the Wine data.")
        parser.add_argument("--max-dim", type=int, choices=range(2, 14),
                            default=7, metavar="{2..13}",
                            help="largest PCA dimension D (default: 7)")
        parser.add_argument("--max-k", type=self._odd, default=25,
                            help="largest odd neighbourhood k (default: 25)")
        parser.add_argument("--folds", type=self._positive, default=10,
                            help="cross-validation folds, >= 2 "
                            "(default: 10)")
        parser.add_argument("--repeats", type=self._positive, default=10,
                            help="repeats of the cross-validation "
                            "(default: 10)")
        parser.add_argument("--seed", type=self._natural, default=0,
                            help="seed of the fold shuffling (default: 0)")
        parser.add_argument("--metric", choices=list(METRIC_LABELS),
                            default="accuracy",
                            help="score to maximise (default: accuracy)")
        args = parser.parse_args()
        if args.folds < 2:
            parser.error(f"--folds must be >= 2, got {args.folds}")
        return args
