"""Fuzzy georeferenced periodic-frequent patterns: which nearby places behave alike regularly?

A pattern has to satisfy three conditions: its support reaches ``minSup``, it never stays away longer than ``maxPer``, and all its
items are neighbours of each other.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
It combines the techniques of :mod:`atfpm.patterns.frequent`, :mod:`atfpm.patterns.periodic` and
:mod:`atfpm.patterns.georeferenced` in one search: whichever condition fails first ends the branch.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.data.neighbours import Neighbours
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("georeferencedPeriodic")
def georeferencedPeriodic(database: FuzzyDatabase, neighbours: Neighbours, minSup, maxPer, **options) -> PatternSet:
    """Fuzzy georeferenced periodic-frequent patterns. Replaces FGPFPMiner with ``termsPerItem=1``.

    The database needs timestamps, and ``maxPer`` is in their unit. ``neighbours`` comes from a relation, a file, or the
    distances between coordinates. ``minSup`` is a sum of degrees (int) or a proportion of the rows (float). The ``options`` are
    those of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase, Neighbours
    >>> rows = [["A.High", "B.High", "C.High"]] * 3
    >>> database = FuzzyDatabase.fromRows(rows, [[0.5, 1.0, 1.0]] * 3, stamps=[1, 2, 4])
    >>> found = georeferencedPeriodic(database, Neighbours({"A": ["B"], "B": ["A"]}), minSup=1, maxPer=2)
    >>> found["A.High", "B.High"], len(found)
    ({'support': 1.5, 'periodicity': 2}, 4)
    """
    return mine(database, minSup, neighbours=neighbours, maxPer=maxPer, **options)
