"""Meta-features: a database, a mining task and a computer as numbers that a model can compare.

They are aggregates only: no labels, no rows, no file names and no host name.
"""

import math
import os

import numpy as np

from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.engine import kernels
from atfpm.engine.fixedPoint import UNIT
from atfpm.engine.search import MiningStopped, availableCpus, mine

NAMES = ("rows", "labels", "items", "entries", "termsPerItem", "rowLength", "rowLengthCv", "density", "supportGini",
         "supportEntropy", "supportSkew", "meanDegree", "relativeMinSup", "keptLabels", "keptEntries", "keptRowLength",
         "pairWork", "columnWork", "frequentPairs", "periodic", "partial", "correlated", "spatial", "neighbours", "coverage",
         "maxLength", "termLimit", "cpus", "load", "memoryGB")


def _log(x) -> float:
    return math.log10(max(float(x), 1e-9))


def hardware() -> dict[str, float]:
    """The number of CPUs, their load and the memory of this computer."""
    cpus = availableCpus()
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, OSError, ValueError):    # Windows
        memory = 0.0
    return {"cpus": float(cpus), "load": round(_load() / cpus, 3), "memoryGB": round(memory, 1)}


def _load() -> float:
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):                # Windows
        return 0.0


def freeCpus() -> int:
    """CPUs that other programs leave free at the moment; at least one."""
    return max(1, round(availableCpus() - _load()))


def sampleRows(database: FuzzyDatabase, parameters: dict, rows: int) -> tuple[FuzzyDatabase, dict]:
    """A part of the rows with thresholds of the same meaning: consecutive rows if time matters, else random ones."""
    total = len(database)
    if rows >= total:
        return database, dict(parameters)
    if database.kind is Kind.temporal:
        chosen = np.arange(rows) + (total - rows) // 2
    else:
        chosen = np.sort(np.random.default_rng(7).choice(total, rows, replace=False))
    lengths = np.diff(database.indptr)
    keep = np.repeat(np.isin(np.arange(total), chosen), lengths)
    stamps = None if database.stamps is None else database.stamps[chosen]
    start = database.start if stamps is None else int(stamps[0])
    part = FuzzyDatabase(database.kind, database.names, np.r_[0, np.cumsum(lengths[chosen])], database.labels[keep],
                         database.degrees[keep], stamps, start)
    scale = lambda name, value: value if not isinstance(value, int) or name not in ("minSup", "minPS") else max(
        1, round(value * rows / total))
    return part, {name: scale(name, value) for name, value in parameters.items()}


def pairSupports(database: FuzzyDatabase, family: str, parameters: dict, neighbours=None, rows: int = 500) -> np.ndarray:
    """The relative supports, ascending, of the pairs of labels that satisfy the constraints on a sample of the rows."""
    if family == "coverage":
        return np.empty(0)
    part, scaled = sampleRows(database, parameters, rows)
    scaled["maxLength"] = min(2, scaled.get("maxLength") or 2)
    try:
        found = mine(part, **scaled, neighbours=neighbours, workers=1, timeout=2, maxPatterns=2_000_000)
    except MiningStopped:
        return np.empty(0)
    return np.sort([values["support"] for labels, values in found if len(labels) == 2]) / max(len(part), 1)


def features(database: FuzzyDatabase, family: str, parameters: dict, neighbours=None, pairs=None) -> dict[str, float]:
    """Needs one scan of the entries, one of the rows, and the pairs of a sample (:func:`pairSupports`)."""
    rows = max(len(database), 1)
    support, count, *_ = kernels.labelStatistics(database.indptr, database.labels, database.degrees,
                                                 len(database.names), np.empty(0, np.int64), 0, kernels.OFF)
    lengths = np.diff(database.indptr)
    total = max(float(support.sum()), 1.0)
    share = np.sort(support / total)
    n = max(len(share), 1)
    limit = parameters.get("minRF") if family == "coverage" else parameters.get("minSup")
    limit = 0.0 if limit is None else float(limit) if isinstance(limit, float) else limit / rows
    kept = support >= limit * rows * UNIT
    keptEntries = np.add.reduceat(np.r_[kept[database.labels], False], database.indptr[:-1]) if len(database) and len(
        database.labels) else np.zeros(1)
    keptEntries = np.where(lengths > 0, keptEntries, 0) if len(database) else keptEntries
    spread = support.std() if len(support) else 0
    if pairs is None:
        pairs = pairSupports(database, family, parameters, neighbours)
    frequentPairs = len(pairs) - np.searchsorted(pairs, limit)
    found = {
        "rows": _log(rows), "labels": _log(n), "items": _log(len(database.itemNames)), "entries": _log(len(database.labels)),
        "termsPerItem": len(database.names) / max(len(database.itemNames), 1),
        "rowLength": _log(lengths.mean() if len(lengths) else 0),
        "rowLengthCv": float(lengths.std() / max(lengths.mean(), 1e-9)) if len(lengths) else 0.0,
        "density": len(database.labels) / (rows * n),
        "supportGini": float(2 * (np.arange(1, n + 1) * share).sum() / n - (n + 1) / n) if len(share) else 0.0,
        "supportEntropy": float(-(share[share > 0] * np.log(share[share > 0])).sum() / max(math.log(n), 1e-9)),
        "supportSkew": float(((support - support.mean()) ** 3).mean() / spread**3) if spread else 0.0,
        "meanDegree": total / UNIT / max(len(database.labels), 1), "relativeMinSup": _log(limit),
        "keptLabels": _log(kept.sum()), "keptEntries": _log(count[kept].sum()), "keptRowLength": _log(keptEntries.mean()),
        "pairWork": _log((keptEntries.astype(float) ** 2).sum() / 2),
        "columnWork": _log(float(kept.sum()) * float(count[kept].sum()) / 2),
        "frequentPairs": math.log10(1 + frequentPairs),
        "periodic": float(parameters.get("maxPer") is not None), "partial": float(parameters.get("maxIAT") is not None),
        "correlated": float(parameters.get("minAllConf") is not None), "spatial": float(neighbours is not None),
        "neighbours": float(np.mean([len(x) for x in neighbours.relation.values()] or [0])) if neighbours else 0.0,
        "coverage": float(family == "coverage"), "maxLength": float(parameters.get("maxLength") or 0),
        "termLimit": float(parameters.get("termsPerItem") or 0), **hardware()}
    return {name: round(float(found[name]), 6) for name in NAMES}


