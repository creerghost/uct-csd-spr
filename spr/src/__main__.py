"""Entry point: ``uv run python -m src [--max-dim D] ...``."""

import sys
from pathlib import Path

from .arg_parser import ArgParser
from .data import WineData
from .output import ResultWriter
from .pca import PrincipalComponents


def run() -> None:
    """Run every stage for the options given on the command line."""
    args = ArgParser()
    writers = [ResultWriter(Path("build"))]
    data = WineData.load()
    pca = PrincipalComponents(data, args.max_dim)
    for component in [data, pca]:
        component.verify()
    for w in writers:
        w.data(data)
        w.pca(pca)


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
