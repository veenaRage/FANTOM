"""Fuzzy periodic-frequent patterns: which items occur together regularly?

The periodicity of a pattern is the longest time without it, including the time before its first and after its last occurrence.
A pattern is periodic if its support reaches ``minSup`` and its periodicity is at most ``maxPer``.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
In addition to the techniques of :mod:`atfpm.patterns.frequent`, a branch ends at the first gap that is longer than ``maxPer``,
since the gaps of a superset are never shorter.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("periodic")
def periodic(database: FuzzyDatabase, minSup, maxPer, **options) -> PatternSet:
    """Fuzzy periodic-frequent patterns: they never stay away longer than maxPer. Replaces FPFPMiner with
    ``termsPerItem=1``.

    The database needs timestamps, and ``maxPer`` is in their unit. ``minSup`` is a sum of degrees (int) or a proportion of the
    rows (float). The ``options`` are those of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase
    >>> rows = [["A.High", "B.High"], ["A.High", "B.High"], ["A.High"], ["A.High", "B.High"]]
    >>> degrees = [[0.5, 1.0], [1.0, 0.5], [1.0], [0.5, 0.5]]
    >>> database = FuzzyDatabase.fromRows(rows, degrees, stamps=[1, 2, 4, 5])
    >>> periodic(database, minSup=1, maxPer=3)["A.High", "B.High"]
    {'support': 1.5, 'periodicity': 3}
    """
    return mine(database, minSup, maxPer=maxPer, **options)
