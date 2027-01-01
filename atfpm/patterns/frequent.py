"""Fuzzy frequent patterns: which items occur together often?

The degree of a pattern in a row is the smallest degree of its labels, and its support is the sum over the rows. A pattern is
frequent if its support reaches ``minSup``. A label can be added only if the support stays high enough, since no superset has a
larger support than the pattern itself.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
What makes it fast:

- Rare labels come first, so that the branches stay small.
- A join of two lists ends as soon as the support that is left cannot reach the threshold.
- The *resting bound*: a branch is skipped if the degrees that later labels can still have are too small in its rows.
- The first join of a branch reads the data by row or by column, whichever is estimated to be cheaper, and a join skips ahead
  in a list that is much longer than the other.
- Branches are searched by several threads.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("frequent")
def frequent(database: FuzzyDatabase, minSup, **options) -> PatternSet:
    """Fuzzy frequent patterns. Replaces MFFIMiner, and FFIMiner with ``termsPerItem=1``.

    ``minSup`` is a sum of degrees (int) or a proportion of the rows (float). The ``options`` are those of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase
    >>> rows = [["A.High", "B.High"], ["A.High", "B.High"], ["A.High", "C.High"]]
    >>> database = FuzzyDatabase.fromRows(rows, [[0.9, 0.8], [0.7, 1.0], [0.6, 0.4]])
    >>> frequent(database, minSup=1)["A.High", "B.High"]
    {'support': 1.5}
    """
    return mine(database, minSup, **options)
