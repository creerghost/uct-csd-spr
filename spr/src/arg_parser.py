"""Command-line options of the PCA and k-NN study."""

import argparse


class ArgParser:
    """Study settings parsed from the command line."""

    def __init__(self) -> None:
        """Parse ``sys.argv``; invalid options exit with the usage line."""
        args = self._parse_args()
        self.max_dim: int = args.max_dim

    @staticmethod
    def _parse_args() -> argparse.Namespace:
        """Return the parsed options; exit with usage if they are invalid."""
        parser = argparse.ArgumentParser(
            prog="src", description="PCA dimension and k-NN neighbourhood "
            "chosen by cross-validation on the Wine data.")
        parser.add_argument("--max-dim", type=int, choices=range(2, 14),
                            default=7, metavar="{2..13}",
                            help="largest PCA dimension D (default: 7)")
        return parser.parse_args()
