"""The k strongest patterns, for users who know how many patterns they want but no threshold."""

import functools
import math
import time

import numpy as np

from atfpm.data.database import FuzzyDatabase
from atfpm.engine.energy import Meter
from atfpm.engine.fixedPoint import UNIT
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import MiningStopped, _positive, mine


def mineTopK(database: FuzzyDatabase, k: int, *, minLength: int = 1, timeout: float | None = None,
             maxPatterns: int = 50_000_000, _search=mine, **constraints) -> PatternSet:
    """The k patterns with the largest support among those that have at least ``minLength`` labels and satisfy the
    ``constraints``, which are the optional parameters of :func:`atfpm.mine`. Patterns that tie with the k-th are
    included, so that the result does not depend on any order; fewer are returned only if no more exist.

    The threshold is lowered until k patterns qualify. Every pattern above a threshold is found, so that the result is
    exact whichever thresholds were tried. A threshold that lets through very many patterns is abandoned early.
    """
    meter, began = Meter(), time.perf_counter()
    for name, value in (("k", k), ("minLength", minLength), ("maxPatterns", maxPatterns)):
        _positive(name, value)
    if "minSup" in constraints:
        raise ValueError("top-k mining takes k instead of minSup")
    rows = max(len(database), 1)
    support = np.sort(np.bincount(database.labels, database.degrees, len(database.names)))[::-1] / UNIT / rows
    least = 1 / (rows * UNIT)                        # one unit: at this threshold every pattern is found
    # the k-th strongest label is a threshold that at least k labels reach, unless a constraint excludes them
    start = float(support[min(k, len(support)) - 1] if minLength == 1 else support[0]) if len(support) else 1.0
    share, tooLoose, tooStrict = min(1.0, max(least, start * (1 - 1e-12))), None, 1.0
    cap = min(maxPatterns, 100 * k + 100_000)
    while True:
        left = None if timeout is None else timeout - (time.perf_counter() - began)
        if left is not None and left <= 0:
            raise MiningStopped(f"the search took longer than {timeout} s")
        try:
            found = _search(database, share, timeout=left, maxPatterns=cap, **constraints)
        except MiningStopped as stopped:
            if "patterns" not in str(stopped) or cap == maxPatterns:
                raise
            tooLoose = share
        else:
            wanted = found.longerThan(minLength - 1)
            if len(wanted) >= k or share == least:
                result = wanted.strongest(k)
                result.runtime, result.energy = time.perf_counter() - began, meter.read()       # of all searches
                return result
            tooStrict = share
        if tooLoose is None:
            share = max(least, share / 2)
        elif tooStrict / tooLoose > 1 + 1e-6:
            share = math.sqrt(tooLoose * tooStrict)
        else:                                        # a very large number of patterns has the same support
            share, cap = tooLoose, maxPatterns


def sharing(search):
    """:func:`mineTopK` with another function for its searches, each of which can then be recorded."""
    @functools.wraps(mineTopK)
    def call(database: FuzzyDatabase, k: int, **options) -> PatternSet:
        return mineTopK(database, k, _search=search, **options)
    return call
