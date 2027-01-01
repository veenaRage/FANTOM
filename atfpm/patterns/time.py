"""Patterns by when they occur. Every algorithm has a file of its own now; this one keeps earlier imports working."""

from atfpm.patterns.partiallyPeriodic import partiallyPeriodic
from atfpm.patterns.periodic import periodic
from atfpm.patterns.segmentPeriodic import segmentPeriodic

__all__ = ["partiallyPeriodic", "periodic", "segmentPeriodic"]
