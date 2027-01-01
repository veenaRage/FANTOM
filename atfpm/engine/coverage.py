"""The search for coverage patterns, whose measure is a union and not a co-occurrence."""

import time

import numpy as np

from atfpm.data.database import FuzzyDatabase
from atfpm.engine import kernels
from atfpm.engine.energy import Meter
from atfpm.engine.execution import optionalFeatures
from atfpm.engine.fixedPoint import UNIT, amount, ratio
from atfpm.engine.patternSet import PatternSet
from atfpm.engine.search import NO_STAMPS, SMALL, _positive, availableCpus, runInThreads


def mineCoverage(database: FuzzyDatabase, minRF: float, minCS: float, maxOR: float, *, maxLength: int | None = None,
                 workers: int | None = None, timeout: float | None = None, maxPatterns: int = 50_000_000) -> PatternSet:
    """All fuzzy coverage patterns. All three thresholds are compulsory, proportions in (0, 1].

    The coverage of a pattern is the sum over the rows of the *largest* degree of its labels. With the labels sorted by
    descending support, every label must have a support of at least minRF, overlap with the union of the labels before
    it by at most maxOR of its own support, and the coverage must reach minCS. ``maxLength``
    limits the number of labels, which makes the search much smaller.
    """
    meter, began = Meter(), time.perf_counter()
    for name, value in (("maxLength", maxLength), ("workers", workers), ("maxPatterns", maxPatterns)):
        _positive(name, value)
    if timeout is not None and not timeout > 0:
        raise ValueError(f"timeout={timeout} must be positive")
    for name, value in (("minRF", minRF), ("minCS", minCS), ("maxOR", maxOR)):
        if not isinstance(value, float):
            raise ValueError(f"{name}={value!r} must be a float, a proportion in (0, 1]")
    rows = len(database)
    least, mass, overlap = amount("minRF", minRF, rows, UNIT), amount("minCS", minCS, rows, UNIT), ratio("maxOR", maxOR)
    support = kernels.labelStatistics(database.indptr, database.labels, database.degrees, len(database.names),
                                      NO_STAMPS, 0, kernels.OFF)[0]
    chosen = np.flatnonzero(support >= least)
    chosen = chosen[np.argsort(-support[chosen], kind="stable")]
    position = np.full(len(support), -1, np.int32)
    position[chosen] = np.arange(len(chosen))
    colPtr, colRow, colDegree, *_ = kernels.orient(database.indptr, database.labels, database.degrees, position,
                                                  database.itemOf[chosen])
    cap = np.array([int(overlap * x) for x in support[chosen].tolist()], np.int64)
    stop = np.zeros(1, np.int64)
    task = lambda first, end: kernels.coverRoots(first, end, colPtr, colRow, colDegree, support[chosen], cap, mass,
                                                 rows, min(maxLength or len(chosen), len(chosen)), maxPatterns, stop)
    workers = workers or (availableCpus() if len(colRow) > SMALL else 1)
    if len(chosen):
        parent, label, found = runInThreads(task, len(chosen), workers, timeout, stop, maxPatterns)
    else:
        parent, label, found = np.empty(0, np.int32), np.empty(0, np.int32), NO_STAMPS
    return PatternSet(tuple(database.names[x] for x in chosen), parent, label, {"coverage": found}, rows,
                      time.perf_counter() - began, found >= mass,
                      optionalFeatures({"minRF": minRF, "maxLength": maxLength}, {"workers": workers}), {"workers": workers},
                      meter.read())
