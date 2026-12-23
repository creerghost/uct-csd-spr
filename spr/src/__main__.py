"""Entry point: ``uv run python -m src [--max-dim D] ...``."""

import sys
from pathlib import Path

from .arg_parser import ArgParser
from .confusion import Confusion
from .data import WineData
from .grid import GridSearch
from .nested import NestedValidation
from .output import Plotter, ResultWriter, TexWriter
from .pca import PrincipalComponents
from .validation import CrossValidation


def run() -> None:
    """Run every stage for the options given on the command line."""
    args = ArgParser()
    writers = [ResultWriter(Path("build")), Plotter(Path("figures")),
               TexWriter(Path("build/tex"))]
    data = WineData.load()
    pca = PrincipalComponents(data, args.max_dim)
    cv = CrossValidation(args.folds, args.repeats, args.seed, args.metric)
    grid = GridSearch(data, cv, args.max_dim, args.max_k)
    nested = NestedValidation(grid)
    confusion = Confusion(data, cv, grid.best)
    for component in [data, pca, grid, nested, confusion]:
        component.verify()
    for w in writers:
        w.data(data)
        w.pca(pca)
        w.grid(grid)
        w.nested(nested)
        w.confusion(confusion)


def main() -> None:
    """Call ``run`` and print expected errors without a traceback."""
    try:
        run()
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"Error: cannot write results: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
