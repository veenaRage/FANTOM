"""Patterns by how much of the database they cover together. Replaces FuzzyCMine."""

from atfpm.engine.coverage import mineCoverage
from atfpm.learning import shared

coverage = shared("coverage")(mineCoverage)

__all__ = ["coverage"]
