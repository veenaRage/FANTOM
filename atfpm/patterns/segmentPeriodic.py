"""Fuzzy partial periodic patterns of multiple time series: which events happen at the same time of the day, day after day?

The time series are cut into segments of equal length, such as days. An item is an event at a fixed position of a segment, and
a pattern is a combination of such events whose support over the segments reaches ``minSup``.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
Every segment is one row, so that the techniques of :mod:`atfpm.patterns.frequent` apply unchanged.
"""

from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("segmentPeriodic")
def segmentPeriodic(database: FuzzyDatabase, minSup, **options) -> PatternSet:
    """Fuzzy partial periodic patterns of multiple time series: sequences of events at fixed positions that recur in
    many segments. Replaces F3PMiner with ``termsPerItem=1``.

    The database has to be segmented. ``minSup`` is a sum of degrees (int) or a proportion of the segments (float). The
    ``options`` are those of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase
    >>> rows = [["A.High"], ["B.High"], ["A.High"], ["B.High"]]
    >>> hours = FuzzyDatabase.fromRows(rows, [[0.5], [1.0], [1.0], [0.5]], stamps=[1, 2, 3, 4])
    >>> segmentPeriodic(hours.segments(2), minSup=1)["(1,A).High", "(2,B).High"]
    {'support': 1.0}
    """
    if database.kind is not Kind.segmented:
        raise ValueError(f"these patterns need a segmented database, but this one is {database.kind}")
    return mine(database, minSup, **options)
