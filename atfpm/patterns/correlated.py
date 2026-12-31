"""Fuzzy correlated patterns: which items belong together, also if they are rare?

The all-confidence of a pattern is its support, divided by the largest number of rows in which one of its labels occurs. A
pattern is correlated if its support reaches ``minSup`` and its all-confidence ``minAllConf``.

The search is ``searchRoots`` in ``atfpm/engine/kernels.py``, which all patterns that are based on co-occurrence share.
In addition to the techniques of :mod:`atfpm.patterns.frequent`, each label gets its own support threshold, the larger of
``minSup`` and ``minAllConf`` times its number of rows. A pattern has to reach the largest threshold of its labels, which is
exactly the condition on the all-confidence, so that frequent labels end a branch early.
"""

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import mine
from atfpm.learning import shared


@shared("correlated")
def correlated(database: FuzzyDatabase, minSup, minAllConf, **options) -> PatternSet:
    """Fuzzy correlated patterns. Replaces FCPGrowth with ``termsPerItem=1`` and :data:`atfpm.fuzzify.CLASSIC`.

    ``minSup`` is a sum of degrees (int) or a proportion of the rows (float), and ``minAllConf`` a proportion in (0, 1]. The
    ``options`` are those of :func:`atfpm.mine`.

    >>> from atfpm import FuzzyDatabase
    >>> rows = [["A.High", "B.High"], ["A.High", "B.High"], ["A.High", "C.High"]]
    >>> database = FuzzyDatabase.fromRows(rows, [[0.9, 0.8], [0.7, 1.0], [0.6, 0.4]])
    >>> correlated(database, minSup=1, minAllConf=0.4)["A.High", "B.High"]
    {'support': 1.5, 'allConf': 0.5}
    """
    return mine(database, minSup, minAllConf=minAllConf, **options)
