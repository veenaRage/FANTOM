"""Fuzzy coverage patterns: which few items reach many rows without repeating each other?

The coverage of a pattern is the sum over the rows of the *largest* degree of its labels. With the labels sorted by descending
support, every label needs a support of at least ``minRF`` and may repeat at most the proportion ``maxOR`` of its support in the
union of the labels before it; the coverage has to reach ``minCS``.

The search is ``coverRoots`` in ``atfpm/engine/kernels.py``. It is not the search of the other patterns, since a union grows
with every label, while a co-occurrence shrinks. What makes it fast:

- The mass of a union follows from the overlap alone, so that only the rows of the new label are read, and undone on the way back.
- The overlap is given up as soon as it exceeds ``maxOR``.
- A branch ends if even the largest later labels, without any overlap, could not reach ``minCS``.
- Branches are searched by several threads.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.coverage import mineCoverage
from atfpm.engine.patternSet import PatternSet
from atfpm.learning import shared


@shared("coverage")
def coverage(database: FuzzyDatabase, minRF: float, minCS: float, maxOR: float, **options) -> PatternSet:
    """Fuzzy coverage patterns. Replaces FuzzyCMine.

    All three thresholds are compulsory, proportions in (0, 1]. The ``options`` are those of :func:`atfpm.mineCoverage`;
    ``maxLength`` makes the search much smaller.

    >>> from atfpm import FuzzyDatabase
    >>> database = FuzzyDatabase.fromRows([["A.High"], ["A.High"], ["B.High"]], [[1.0], [0.5], [1.0]])
    >>> coverage(database, minRF=0.3, minCS=0.8, maxOR=0.3)["A.High", "B.High"]
    {'coverage': 2.5}
    """
    return mineCoverage(database, minRF, minCS, maxOR, **options)
