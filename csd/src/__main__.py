"""Entry point: ``uv run python -m src [--time-constant T] ...``."""

import sys
from pathlib import Path

from .arg_parser import ArgParser
from .controller import MultipoleController, Structure
from .plant import AstaticPlant
from .output import Plotter, ResultWriter, TexWriter
from .simulation import Simulation


def run() -> None:
    """Run every stage for the options given on the command line."""
    args = ArgParser()
    writers = [ResultWriter(Path("build")), Plotter(Path("figures")),
               TexWriter(Path("build/tex"))]
    plant = AstaticPlant(args.time_constant, args.order, args.sample_time)
    controllers = [MultipoleController.design(plant, s) for s in Structure]
    simulations = [Simulation(c, args.horizon, args.disturbance)
                   for c in controllers]
    for component in [plant, *controllers, *simulations]:
        component.verify()
    for w in writers:
        w.plant(plant)
        w.controllers(controllers)
        w.simulations(simulations)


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
