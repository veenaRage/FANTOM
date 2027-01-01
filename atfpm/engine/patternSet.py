"""The result of a search, stored as a trie: a few numbers per pattern, whatever its length."""

import copy
import hashlib
import heapq
import itertools
import os
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from atfpm.engine.energy import Energy
from atfpm.engine.fixedPoint import UNIT

_ODD = np.uint64(0x9E3779B97F4A7C15)


class Pattern(NamedTuple):
    """The labels of a pattern, sorted, and its measures by name."""

    labels: tuple[str, ...]                          # sorted
    measures: dict[str, float]

    @property
    def support(self) -> float:
        """The first measure: the support, or the coverage of a coverage pattern."""
        return next(iter(self.measures.values()))


class Rule(NamedTuple):
    """``antecedent -> consequent``. The confidence is support(both) / support(antecedent), and the lift is the confidence
    divided by the share of the rows that the consequent has on its own."""

    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    support: float
    confidence: float
    lift: float


class PatternSet:
    """Patterns with their measures. It is iterable, has a length, and ``result["a.Low", "b.High"]`` finds a pattern.
    ``optional`` tells which optional features of the search were on, ``execution`` its settings, ``runtime`` its seconds, and
    ``energy`` its joules (see :class:`atfpm.engine.energy.Energy`)."""

    def __init__(self, names, parent, label, measures, rows, runtime, valid=None, optional=None, execution=None,
                 energy=None):
        self.rows, self.runtime, self.optional = rows, runtime, optional or {}
        self.execution, self.energy = execution or {}, energy or Energy()
        self._names, self._parent, self._label = names, parent, label
        self._records = np.arange(len(parent)) if valid is None else np.flatnonzero(valid)
        if "allConf" in measures:
            largest = measures["allConf"][label]
            for record in np.flatnonzero(parent >= 0).tolist():      # a parent comes before its children
                largest[record] = max(largest[record], largest[parent[record]])
            measures["allConf"] = measures["support"] / UNIT / np.maximum(largest, 1)
        self._measures = {name: values / UNIT if name in ("support", "coverage") else values
                          for name, values in measures.items()}
        self._index = None

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        energy = "" if self.energy.joules is None else f", {self.energy}"
        return f"PatternSet({len(self):,} patterns, measures: {', '.join(self._measures)}, {self.runtime:.3f} s{energy})"

    @property
    def measures(self) -> tuple[str, ...]:
        """The names of the measures."""
        return tuple(self._measures)

    def _labels(self, record: int) -> tuple[str, ...]:
        found = []
        while record >= 0:
            found.append(self._names[self._label[record]])
            record = self._parent[record]
        return tuple(sorted(found))

    def _pattern(self, record: int) -> Pattern:
        return Pattern(self._labels(record), {name: values[record].item() for name, values in self._measures.items()})

    def __iter__(self) -> Iterator[Pattern]:
        return map(self._pattern, self._records.tolist())

    def __getitem__(self, labels: str | tuple[str, ...]) -> dict[str, float]:
        if self._index is None:
            self._index = {self._labels(record): record for record in self._records.tolist()}
        key = (labels,) if isinstance(labels, str) else tuple(sorted(labels))
        return self._pattern(self._index[key]).measures

    def _along(self, values: np.ndarray) -> np.ndarray:
        """For every record the sum of ``values`` over the labels of its pattern."""
        found, at = values[self._label], self._parent.copy()
        while (open_ := np.flatnonzero(at >= 0)).size:
            found[open_] += values[self._label[at[open_]]]
            at[open_] = self._parent[at[open_]]
        return found

    def lengths(self) -> dict[int, int]:
        """{number of labels: number of patterns}"""
        size = self._along(np.ones(len(self._names), np.int64))
        values, counts = np.unique(size[self._records], return_counts=True)
        return dict(zip(values.tolist(), counts.tolist()))

    def _subset(self, chosen: np.ndarray) -> "PatternSet":
        found = copy.copy(self)
        found._records, found._index = self._records[chosen], None
        return found

    def longerThan(self, length: int) -> "PatternSet":
        """The patterns with more than ``length`` labels."""
        return self._subset(self._along(np.ones(len(self._names), np.int64))[self._records] > length)

    def atLeast(self, support: float) -> "PatternSet":
        """The patterns with at least this support (or coverage)."""
        return self._subset(next(iter(self._measures.values()))[self._records] >= support)

    def strongest(self, count: int) -> "PatternSet":
        """The ``count`` patterns with the largest support (or coverage), and all that tie with the last of them."""
        values = next(iter(self._measures.values()))[self._records]
        if len(values) <= count:
            return self
        return self._subset(values >= np.partition(values, -count)[-count])

    def _keys(self) -> np.ndarray:
        return np.array([int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest()) for x in self._names],
                        np.uint64)

    def _extended(self, sameSupport: bool) -> np.ndarray:
        """Which patterns are part of a pattern in this set with one more label (and the same support)."""
        if "support" not in self._measures:
            raise ValueError("closed and maximal patterns are defined for supports, not for coverage")
        names, support = self._keys(), self._measures["support"]
        whole = self._along(names)                   # the key of a set of labels is the sum of their 64-bit keys
        mine = whole[self._records]
        order = np.argsort(mine)
        ordered, extended = mine[order], np.zeros(len(mine), bool)
        record, at = self._records, self._records.copy()
        while len(record):
            part = whole[record] - names[self._label[at]]                  # the pattern without one of its labels
            place = np.minimum(np.searchsorted(ordered, part), len(ordered) - 1)
            hit = ordered[place] == part
            if sameSupport:
                hit &= support[self._records[order[place]]] == support[record]
            extended[order[place[hit]]] = True
            at = self._parent[at]
            record, at = record[at >= 0], at[at >= 0]
        return extended

    def closed(self) -> "PatternSet":
        """The patterns without an extension of the same support in this set. The supports of all patterns follow from
        them, so that nothing is lost."""
        return self._subset(~self._extended(True))

    def maximal(self) -> "PatternSet":
        """The patterns without any extension in this set. All patterns follow from them, but not the supports."""
        return self._subset(~self._extended(False))

    def rules(self, minConf: float, minLift: float = 0.0) -> list[Rule]:
        """The fuzzy association rules of the patterns, by descending confidence. The set must be complete, that is,
        neither closed nor maximal, since a rule needs the supports of its parts."""
        if "support" not in self._measures:
            raise ValueError("rules are defined for supports, not for coverage")
        if not 0 < minConf <= 1:
            raise ValueError(f"minConf={minConf} must be in (0, 1]")
        support, found = {p.labels: p.support for p in self}, []
        try:
            for labels, both in support.items():
                for size in range(1, len(labels)):
                    for left in itertools.combinations(labels, size):
                        if both < minConf * support[left]:
                            continue
                        right = tuple(x for x in labels if x not in left)
                        confidence = both / support[left]
                        lift = confidence * self.rows / support[right]
                        if lift >= minLift:
                            found.append(Rule(left, right, both, confidence, lift))
        except KeyError as error:
            raise ValueError(f"the set is not complete: {error} is missing") from None
        return sorted(found, key=lambda r: (-r.confidence, -r.support, r.antecedent, r.consequent))

    def digest(self) -> str:
        """A checksum of the patterns and their first measure that does not depend on their order."""
        key = self._along(self._keys())[self._records]
        key ^= np.rint(next(iter(self._measures.values()))[self._records] * UNIT).astype(np.uint64) * _ODD
        for shift in (30, 27, 31):                   # mix, so that sums of keys do not cancel
            key = (key ^ (key >> np.uint64(shift))) * _ODD
        return f"{len(key)}-{int(key.sum(dtype=np.uint64)):016x}"

    def top(self, count: int, minLength: int = 1) -> list[Pattern]:
        """The patterns with the largest support (or coverage) and at least ``minLength`` labels."""
        return heapq.nsmallest(count, (p for p in self if len(p.labels) >= minLength), lambda p: (-p.support, p.labels))

    def toDataFrame(self):
        """A pandas data frame with one row per pattern."""
        import pandas as pd
        return pd.DataFrame([{"pattern": p.labels, **p.measures} for p in self], columns=["pattern", *self._measures])

    def save(self, path: str | os.PathLike, sep: str = "\t") -> None:
        """One pattern per line: ``label<sep>label:measure:measure``."""
        with open(path, "w", encoding="utf-8") as out:
            for labels, measures in self:
                out.write(f"{sep.join(labels)}:{':'.join(f'{x:.12g}' for x in measures.values())}\n")
