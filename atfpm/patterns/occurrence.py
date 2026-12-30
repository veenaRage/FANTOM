"""Patterns by how often their labels occur together. Works for every kind of database."""

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("frequent")
def frequent(database: FuzzyDatabase, minSup, **options) -> PatternSet:
    """Fuzzy frequent patterns. Replaces MFFIMiner, and FFIMiner with ``termsPerItem=1``."""
    return mine(database, minSup, **options)


@shared("correlated")
def correlated(database: FuzzyDatabase, minSup, minAllConf, **options) -> PatternSet:
    """Fuzzy correlated patterns. Replaces FCPGrowth with ``termsPerItem=1`` and :data:`atfpm.fuzzify.CLASSIC`."""
    return mine(database, minSup, minAllConf=minAllConf, **options)
