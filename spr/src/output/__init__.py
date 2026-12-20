"""Writers of the components: console, JSON and figures."""

from .base import Writer
from .plots import Plotter
from .results import ResultWriter

__all__ = ["Plotter", "ResultWriter", "Writer"]
