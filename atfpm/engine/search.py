"""The complete search for fuzzy patterns: thresholds in, :class:`PatternSet` out.

Only ``minSup`` is compulsory. Every other constraint can be combined freely with the rest, since each of them is
anti-monotone: if a pattern violates it, so does every superset, and the branch is not searched further.
"""

import math
import os
import time
from dataclasses import asdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.data.neighbours import Neighbours
from atfpm.engine import kernels
from atfpm.engine.energy import Meter
from atfpm.engine.execution import JOINS, Execution, optionalFeatures
from atfpm.engine.fixedPoint import UNIT, amount, duration, ratio
from atfpm.engine.patternSet import PatternSet

NO_STAMPS = np.empty(0, np.int64)
SMALL = 200_000                                      # entries below which threads cost more than they save


class MiningStopped(RuntimeError):
    """The search exceeded ``timeout`` or ``maxPatterns``; there is no partial result, as it would be incomplete.
    ``workers`` is the number of threads that were used, if it is known."""

    def __init__(self, message: str, workers: int | None = None):
        super().__init__(message)
        self.workers = workers


def availableCpus() -> int:
    """The number of CPUs that this process may use."""
    count = getattr(os, "process_cpu_count", None)   # Python 3.13 and later
    return (count() if count else len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
            else os.cpu_count()) or 1


def _positive(name, value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"{name}={value!r} must be an int of at least 1")


def strongestTerms(database: FuzzyDatabase, support, periodic, termsPerItem: int) -> np.ndarray:
    """A mask of the labels that are among the ``termsPerItem`` terms with the largest support of their item.

    Ties are broken by the periodic support, if it is used, and then by the first occurrence in the database.
    """
    labels = np.arange(len(support))
    order = np.lexsort((labels, -periodic, -support, database.itemOf))
    items = database.itemOf[order]
    begins = np.flatnonzero(np.r_[True, items[1:] != items[:-1]]) if len(items) else items
    rank = labels - np.repeat(begins, np.diff(np.r_[begins, len(items)]))
    mask = np.zeros(len(support), bool)
    mask[order[rank < termsPerItem]] = True
    return mask


def runInThreads(task: Callable, columns: int, workers: int, timeout: float | None, stop: np.ndarray, limit: int,
                 chunksPerWorker: int = 32):
    """Run ``task(first, end)`` over all columns in small chunks and join the resulting tries."""
    size = max(1, columns // (workers * chunksPerWorker))
    bounds = [(first, min(first + size, columns)) for first in range(0, columns, size)]
    deadline = None if timeout is None else time.monotonic() + timeout
    parts, found = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, first, end) for first, end in bounds]
        try:
            for future in futures:
                part = future.result(None if deadline is None else max(0.0, deadline - time.monotonic()))
                parent = part[0]
                parent[parent >= 0] += found         # record numbers of this chunk -> of the whole result
                found += len(parent)
                parts.append(part)
                if found > limit:
                    stop[0] = 2
                if stop[0] == 2:
                    raise MiningStopped(f"more than {limit:,} patterns; raise a threshold or maxPatterns", workers)
        except TimeoutError:
            stop[0] = 1
            raise MiningStopped(f"the search took longer than {timeout} s", workers) from None
        finally:
            if len(parts) < len(futures):            # also on Ctrl+C: end the running kernels, drop the waiting ones
                stop[0] = stop[0] or 1
                pool.shutdown(wait=False, cancel_futures=True)
    return [np.concatenate(arrays) for arrays in zip(*parts)]


def mine(database: FuzzyDatabase, minSup: int | float, *, minAllConf: float | None = None, maxPer: int | None = None,
         maxIAT: int | None = None, minPS: int | float | None = None, neighbours: Neighbours | None = None,
         termsPerItem: int | None = None, maxLength: int | None = None, workers: int | None = None,
         timeout: float | None = None, maxPatterns: int = 50_000_000,
         execution: Execution = Execution()) -> PatternSet:
    """The complete set of fuzzy patterns that satisfy all given constraints.

    The degree of a pattern in a row is the smallest degree of its labels, and its support is the sum over the rows. A
    pattern contains at most one term of an item.

    Parameters
    ----------
    minSup : int or float
        Compulsory. Minimum support: an int is a sum of degrees, a float in (0, 1] a proportion of the rows.
    minAllConf : float, optional
        Correlation: minimum of support / (largest number of rows in which one of its labels occurs).
    maxPer : int, optional
        Full periodicity, for timestamps: the longest time without the pattern, including the time before its first
        and after its last occurrence, is at most maxPer.
    maxIAT, minPS : int and int or float, optional
        Partial periodicity, for timestamps, always given together: at least minPS inter-arrival times are at most
        maxIAT. A float minPS is a proportion of the number of rows minus one.
    neighbours : Neighbours, optional
        Spatial data: all items of a pattern are neighbours of each other.
    termsPerItem : int, optional
        Keep only this many terms with the largest support for every item, before the search. This is faster but loses
        patterns; by default all terms are kept and the result is complete.
    maxLength : int, optional
        Largest number of labels in a pattern.
    workers : int, optional
        Threads; by default one for a small database and one per available CPU otherwise.
    timeout, maxPatterns : optional
        Limits after which :class:`MiningStopped` is raised.
    execution : Execution, optional
        Settings that change the runtime and the memory only; ``workers`` above takes precedence over its own.
    """
    meter, began = Meter(), time.perf_counter()
    for name, value in (("termsPerItem", termsPerItem), ("maxLength", maxLength), ("workers", workers),
                        ("maxPatterns", maxPatterns)):
        _positive(name, value)
    if timeout is not None and not timeout > 0:
        raise ValueError(f"timeout={timeout} must be positive")
    rows = len(database)
    least = amount("minSup", minSup, rows, UNIT)
    if (maxIAT is None) != (minPS is None):
        raise ValueError("maxIAT and minPS define partial periodicity together; give both or neither")
    timed = maxPer is not None or maxIAT is not None
    if timed and database.kind is not Kind.temporal:
        raise ValueError(f"maxPer, maxIAT and minPS need timestamps, but the database is {database.kind}")
    per = kernels.OFF if maxPer is None else duration("maxPer", maxPer)
    iat = kernels.OFF if maxIAT is None else duration("maxIAT", maxIAT)
    ps = 0 if minPS is None else amount("minPS", minPS, max(rows - 1, 0))
    if maxIAT is not None and rows > 1 and (np.diff(database.stamps) == 0).any():
        raise ValueError("partial periodicity needs distinct timestamps, but two rows have the same one")
    correlation = None if minAllConf is None else ratio("minAllConf", minAllConf)
    stamps = database.stamps if timed and rows else NO_STAMPS

    support, count, period, periodic = kernels.labelStatistics(
        database.indptr, database.labels, database.degrees, len(database.names), stamps, database.start, iat)
    need = np.full(len(support), least, np.int64)
    if correlation is not None:
        # support >= minAllConf * max(count) holds exactly if it holds for every label of the pattern
        asked = {c: math.ceil(correlation * c * UNIT) for c in np.unique(count).tolist()}
        need = np.maximum(need, np.fromiter((asked[c] for c in count.tolist()), np.int64, len(count)))
    keep = (support >= need) & (periodic >= ps)
    if maxPer is not None:
        keep &= period <= per
    if termsPerItem is not None:
        keep &= strongestTerms(database, support, periodic, termsPerItem)
    chosen = np.flatnonzero(keep)
    rarity = support if execution.order == "support" else count
    chosen = chosen[np.argsort(rarity[chosen], kind="stable")]       # rare labels first: small branches first
    position = np.full(len(support), -1, np.int32)
    position[chosen] = np.arange(len(chosen))
    itemOf = database.itemOf[chosen]
    near = np.empty((0, 0), np.uint64) if neighbours is None else neighbours.bits(database.itemNames)
    oriented = kernels.orient(database.indptr, database.labels, database.degrees, position, itemOf)

    workers = workers or execution.workers
    if workers is None:
        workers = availableCpus() if len(oriented[1]) > SMALL else 1
    stop = np.zeros(1, np.int64)
    task = lambda first, end: kernels.searchRoots(
        first, end, *oriented, support[chosen], need[chosen], itemOf, near, stamps, database.start, per, iat, ps,
        kernels.OFF if maxLength is None else maxLength, maxPatterns, stop, JOINS.index(execution.join),
        float(execution.rowCost), execution.gallop, execution.restingBound)
    if len(chosen):
        parent, label, supports, periods, periodics = runInThreads(task, len(chosen), workers, timeout, stop, maxPatterns,
                                                                  execution.chunksPerWorker)
    else:
        parent, label = np.empty(0, np.int32), np.empty(0, np.int32)
        supports = periods = periodics = NO_STAMPS
    measures = {"support": supports}
    if correlation is not None:
        measures["allConf"] = count[chosen]          # completed by PatternSet, which knows the labels of a pattern
    if maxPer is not None:
        measures["periodicity"] = periods
    if maxIAT is not None:
        measures["periodicSupport"] = periodics
    optional = optionalFeatures({"minAllConf": minAllConf, "maxPer": maxPer, "maxIAT": maxIAT, "neighbours": neighbours,
                                 "termsPerItem": termsPerItem, "maxLength": maxLength},
                                asdict(execution) | {"workers": workers})
    return PatternSet(tuple(database.names[x] for x in chosen), parent, label, measures, rows,
                      time.perf_counter() - began, optional=optional,
                      execution=asdict(execution) | {"workers": workers}, energy=meter.read())
