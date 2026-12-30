"""Patterns by where they occur: all items of a pattern are neighbours of each other."""

from atfpm.data.database import FuzzyDatabase
from atfpm.data.neighbours import Neighbours
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("georeferenced")
def georeferenced(database: FuzzyDatabase, neighbours: Neighbours, minSup, **options) -> PatternSet:
    """Fuzzy georeferenced frequent patterns. Replaces FFSPMiner with ``termsPerItem=1``."""
    return mine(database, minSup, neighbours=neighbours, **options)


@shared("georeferencedPeriodic")
def georeferencedPeriodic(database: FuzzyDatabase, neighbours: Neighbours, minSup, maxPer, **options) -> PatternSet:
    """Fuzzy georeferenced periodic-frequent patterns. Replaces FGPFPMiner with ``termsPerItem=1``."""
    return mine(database, minSup, neighbours=neighbours, maxPer=maxPer, **options)
