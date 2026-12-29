"""Random fuzzy databases with a chosen number of items per row, timestamps and places.

==================================================  ==========  ======
generator                                           timestamps  places
==================================================  ==========  ======
:class:`FuzzyTransactionalDatabase`                 no          no
:class:`FuzzyTemporalDatabase`                      yes         no
:class:`FuzzyGeoReferentialTransactionalDatabase`   no          yes
:class:`FuzzyGeoReferentialTemporalDatabase`        yes         yes
==================================================  ==========  ======

They are ported from ``PAMI.extras.syntheticDataGenerator`` (https://github.com/UdayLab/PAMI, AGPL-3.0-or-later), where the
first one is called ``FuzzyDatabase``. The same parameters and seed give the same database as there. The degrees are
independent and uniform, and the items have no terms; :func:`atfpm.data.synthetic.familyDatabase` makes data with structure
and terms.
"""

import os
from operator import index
from random import Random

from atfpm.data.database import FuzzyDatabase
from atfpm.data.neighbours import Neighbours


class FuzzyTransactionalDatabase:
    """Transactions of distinct random items with random degrees.

    ``databaseSize`` transactions are drawn over the items ``1`` to ``numItems``. The length of a transaction is uniform in
    1 to ``maxItemsPerTransaction``, and a degree is uniform in 0.001, 0.002, ..., 1. With a ``seed``, :meth:`create`
    returns the same database every time.

    >>> generator = FuzzyTransactionalDatabase(3, 5, 3, seed=7)
    >>> generator.create()
    FuzzyDatabase(transactional, 3 rows, 4 items, 4 labels, 5 entries)
    """

    def __init__(self, databaseSize: int, numItems: int, maxItemsPerTransaction: int, seed: int | None = None):
        if databaseSize < 0:
            raise ValueError("databaseSize must not be negative")
        if not 1 <= maxItemsPerTransaction <= numItems:
            raise ValueError("maxItemsPerTransaction must be between 1 and numItems")
        self.databaseSize = databaseSize
        self.numItems = numItems
        self.maxItemsPerTransaction = maxItemsPerTransaction
        self.seed = seed
        self._database = None

    def create(self) -> FuzzyDatabase:
        """Draw the database and return it."""
        rng = Random(self.seed)
        rows, degrees = [], []
        for _ in range(self.databaseSize):
            row = rng.sample(range(1, self.numItems + 1), rng.randint(1, self.maxItemsPerTransaction))
            rows.append(row)
            degrees.append([rng.randint(1, 1000) / 1000 for _ in row])
        # places and timestamps have their own random numbers, so that all generators draw the same transactions
        places, times = Random(rng.getrandbits(64)), Random(rng.getrandbits(64))
        names = self._names(places)
        self._database = FuzzyDatabase.fromRows([[names[item] for item in row] for row in rows], degrees, self._stamps(times))
        return self._database

    def _names(self, rng: Random) -> dict[int, str]:
        return {item: str(item) for item in range(1, self.numItems + 1)}

    def _stamps(self, rng: Random) -> list[int] | None:
        return None

    def _created(self) -> FuzzyDatabase:
        if self._database is None:
            raise ValueError("call create() first")
        return self._database

    def save(self, filename: str | os.PathLike) -> None:
        """Write the created database to a file that :meth:`FuzzyDatabase.fromFile` reads."""
        self._created().save(filename)


class _Timestamps:
    """Adds timestamps to the generator that follows it in the list of base classes."""

    def __init__(self, *arguments, occurrenceProbabilityOfSameTimestamp: float,
                 occurrenceProbabilityToSkipSubsequentTimestamp: float, seed: int | None):
        super().__init__(*arguments, seed=seed)
        self.occurrenceProbabilityOfSameTimestamp = occurrenceProbabilityOfSameTimestamp
        self.occurrenceProbabilityToSkipSubsequentTimestamp = occurrenceProbabilityToSkipSubsequentTimestamp
        for name in ("occurrenceProbabilityOfSameTimestamp", "occurrenceProbabilityToSkipSubsequentTimestamp"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def _stamps(self, rng):
        stamps = [1][:self.databaseSize]
        for _ in range(self.databaseSize - 1):
            if rng.random() < self.occurrenceProbabilityOfSameTimestamp:
                stamps.append(stamps[-1])
            else:
                stamps.append(stamps[-1] + (2 if rng.random() < self.occurrenceProbabilityToSkipSubsequentTimestamp else 1))
        return stamps


class FuzzyTemporalDatabase(_Timestamps, FuzzyTransactionalDatabase):
    """The transactions of :class:`FuzzyTransactionalDatabase` with timestamps.

    The first timestamp is 1. A transaction has the timestamp of the previous one with the probability
    ``occurrenceProbabilityOfSameTimestamp``. Otherwise the timestamp grows by 2 with the probability
    ``occurrenceProbabilityToSkipSubsequentTimestamp``, and else by 1.
    """

    def __init__(self, databaseSize: int, numItems: int, maxItemsPerTransaction: int,
                 occurrenceProbabilityOfSameTimestamp: float = 0.1,
                 occurrenceProbabilityToSkipSubsequentTimestamp: float = 0.1, seed: int | None = None):
        super().__init__(databaseSize, numItems, maxItemsPerTransaction, seed=seed,
                         occurrenceProbabilityOfSameTimestamp=occurrenceProbabilityOfSameTimestamp,
                         occurrenceProbabilityToSkipSubsequentTimestamp=occurrenceProbabilityToSkipSubsequentTimestamp)


class FuzzyGeoReferentialTransactionalDatabase(FuzzyTransactionalDatabase):
    """The transactions of :class:`FuzzyTransactionalDatabase` with places as items.

    Every item is a different point ``(x, y)`` of the integer grid with ``x1 <= x < x2`` and ``y1 <= y < y2``.
    ``itemPoint`` maps the numbers of the items to their points after :meth:`create`.
    """

    def __init__(self, databaseSize: int, numItems: int, maxItemsPerTransaction: int, x1: int, y1: int, x2: int, y2: int,
                 seed: int | None = None):
        super().__init__(databaseSize, numItems, maxItemsPerTransaction, seed)
        self.x1, self.y1, self.x2, self.y2 = map(index, (x1, y1, x2, y2))
        if x2 <= x1 or y2 <= y1 or numItems > (x2 - x1) * (y2 - y1):
            raise ValueError("the grid needs x1 < x2, y1 < y2 and at least numItems points, (x2 - x1) * (y2 - y1)")
        self.itemPoint: dict[int, tuple[int, int]] = {}

    def _names(self, rng):
        width = self.x2 - self.x1
        cells = rng.sample(range(width * (self.y2 - self.y1)), self.numItems)
        self.itemPoint = {item: (self.x1 + cell % width, self.y1 + cell // width) for item, cell in enumerate(cells, 1)}
        return {item: str(point) for item, point in self.itemPoint.items()}

    def createNeighbours(self, maxDist: float) -> Neighbours:
        """Places are neighbours if their straight distance on the grid is at most ``maxDist``, in units of the grid.
        (:meth:`Neighbours.fromCoordinates` would read the points as longitude and latitude, and measure kilometres.)"""
        self._created()
        if not maxDist >= 0:
            raise ValueError("maxDist must not be negative")
        points = list(self.itemPoint.values())
        return Neighbours({str(p): [str(q) for q in points if q != p and
                                    (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 <= maxDist * maxDist] for p in points})

    def saveNeighbours(self, filename: str | os.PathLike, maxDist: float) -> None:
        """Write a place and its neighbours per line, for :meth:`Neighbours.fromFile`."""
        relation = self.createNeighbours(maxDist).relation
        names = [str(point) for point in self.itemPoint.values()]
        with open(filename, "w", encoding="utf-8") as out:
            for name in names:
                out.write("\t".join([name, *(other for other in names if other in relation[name])]) + "\n")


class FuzzyGeoReferentialTemporalDatabase(_Timestamps, FuzzyGeoReferentialTransactionalDatabase):
    """The transactions of :class:`FuzzyGeoReferentialTransactionalDatabase` with the timestamps of
    :class:`FuzzyTemporalDatabase`."""

    def __init__(self, databaseSize: int, numItems: int, maxItemsPerTransaction: int, x1: int, y1: int, x2: int, y2: int,
                 occurrenceProbabilityOfSameTimestamp: float = 0.1,
                 occurrenceProbabilityToSkipSubsequentTimestamp: float = 0.1, seed: int | None = None):
        super().__init__(databaseSize, numItems, maxItemsPerTransaction, x1, y1, x2, y2, seed=seed,
                         occurrenceProbabilityOfSameTimestamp=occurrenceProbabilityOfSameTimestamp,
                         occurrenceProbabilityToSkipSubsequentTimestamp=occurrenceProbabilityToSkipSubsequentTimestamp)
