"""Fuzzy georeferenced frequent patterns: which nearby places behave alike at the same time?

A pattern is georeferenced if its support reaches ``minSup`` and all its items are neighbours of each other.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
In addition to the techniques of :mod:`atfpm.patterns.frequent`, the neighbours of every item are kept as bits, and items that
are not neighbours are never joined.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.data.neighbours import Neighbours
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("georeferenced")
def georeferenced(database: FuzzyDatabase, neighbours: Neighbours, minSup, **options) -> PatternSet:
    """Fuzzy georeferenced frequent patterns. Replaces FFSPMiner with ``termsPerItem=1``.

    ``neighbours`` comes from a relation, a file, or the distances between coordinates. ``minSup`` is a sum of degrees (int) or
    a proportion of the rows (float). The ``options`` are those of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase, Neighbours
    >>> database = FuzzyDatabase.fromRows([["A.High", "B.High", "C.High"]] * 2, [[0.5, 1.0, 1.0]] * 2)
    >>> found = georeferenced(database, Neighbours({"A": ["B"], "B": ["A"]}), minSup=1)
    >>> sorted(labels for labels, _ in found if len(labels) > 1)
    [('A.High', 'B.High')]
    """
    return mine(database, minSup, neighbours=neighbours, **options)
