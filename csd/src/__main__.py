"""Entry point: ``uv run python -m src [--time-constant T] ...``."""

import sys
from pathlib import Path

from .arg_parser import ArgParser
from .controller import MultipoleController, Structure
from .plant import AstaticPlant
from .results import ResultWriter


def run() -> None:
    """Run every implemented stage for the constants on the command line."""
    args = ArgParser()
    writer = ResultWriter(Path("build"))
    plant = AstaticPlant(args.time_constant, args.order, args.sample_time)
    plant.verify()
    writer.plant(plant)
    controllers = [MultipoleController.design(plant, s) for s in Structure]
    for c in controllers:
        c.verify()
    writer.controllers(controllers)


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
