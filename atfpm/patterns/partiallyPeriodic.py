"""Fuzzy partial periodic-frequent patterns: which are regular for some time, even if absent for long at others?

The periodic support of a pattern is the number of times that it returns within ``maxIAT``. A pattern is partially periodic if
its support reaches ``minSup`` and its periodic support ``minPS``.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
In addition to the techniques of :mod:`atfpm.patterns.frequent`, a branch ends as soon as a pattern returns in time less often
than ``minPS``, since a superset never does so more often. :func:`atfpm.baselines.twoPhase` checks this only afterwards, for
comparison.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("partiallyPeriodic")
def partiallyPeriodic(database: FuzzyDatabase, minSup, maxIAT, minPS, **options) -> PatternSet:
    """Fuzzy partial periodic-frequent patterns: they return within maxIAT at least minPS times. Replaces FPPFPMiner
    with ``termsPerItem=1``.

    The database needs distinct timestamps, and ``maxIAT`` is in their unit. ``minPS`` is a number (int) or a proportion of the
    rows minus one (float), and ``minSup`` a sum of degrees (int) or a proportion of the rows (float). The ``options`` are those
    of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase
    >>> rows = [["A.High", "B.High"]] * 4
    >>> database = FuzzyDatabase.fromRows(rows, [[0.5, 1.0]] * 4, stamps=[1, 2, 3, 50])
    >>> partiallyPeriodic(database, minSup=1, maxIAT=2, minPS=2)["A.High", "B.High"]
    {'support': 2.0, 'periodicSupport': 2}
    """
    return mine(database, minSup, maxIAT=maxIAT, minPS=minPS, **options)
