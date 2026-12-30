"""Patterns by when they occur."""

from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("periodic")
def periodic(database: FuzzyDatabase, minSup, maxPer, **options) -> PatternSet:
    """Fuzzy periodic-frequent patterns: they never stay away longer than maxPer. Replaces FPFPMiner with
    ``termsPerItem=1``."""
    return mine(database, minSup, maxPer=maxPer, **options)


@shared("partiallyPeriodic")
def partiallyPeriodic(database: FuzzyDatabase, minSup, maxIAT, minPS, **options) -> PatternSet:
    """Fuzzy partial periodic-frequent patterns: they return within maxIAT at least minPS times. Replaces FPPFPMiner
    with ``termsPerItem=1``."""
    return mine(database, minSup, maxIAT=maxIAT, minPS=minPS, **options)


@shared("segmentPeriodic")
def segmentPeriodic(database: FuzzyDatabase, minSup, **options) -> PatternSet:
    """Fuzzy partial periodic patterns of multiple time series: sequences of events at fixed positions that recur in
    many segments. Replaces F3PMiner with ``termsPerItem=1``."""
    if database.kind is not Kind.segmented:
        raise ValueError(f"these patterns need a segmented database, but this one is {database.kind}")
    return mine(database, minSup, **options)
