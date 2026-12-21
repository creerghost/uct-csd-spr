"""Writers of the components: console, JSON, figures and LaTeX."""

from .base import Writer
from .plots import Plotter
from .results import ResultWriter
from .tex import TexWriter

__all__ = ["Plotter", "ResultWriter", "TexWriter", "Writer"]
