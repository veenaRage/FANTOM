"""The random generators against the recorded databases of PAMI (see benchmarks/pami_generators.py)."""

import doctest
import json
from pathlib import Path

import numpy as np
import pytest

from atfpm import FuzzyDatabase, Neighbours, mine
from atfpm.data import generators
from atfpm.data.generators import (FuzzyGeoReferentialTemporalDatabase, FuzzyGeoReferentialTransactionalDatabase,
                                   FuzzyTemporalDatabase, FuzzyTransactionalDatabase)

RECORDED = json.loads((Path(__file__).parent / "data" / "pami_generators.json").read_text())
GRID = (0, 0, 10, 10)


def rows(database):
    return [{database.names[x]: units / 1e9 for x, units in zip(database.labels[a:b].tolist(), database.degrees[a:b].tolist())}
            for a, b in zip(database.indptr, database.indptr[1:])]


@pytest.mark.parametrize("case", RECORDED, ids=lambda case: f"{case['generator']}-{case['arguments'][0]}-{case['seed']}")
def test_same_database_as_pami(case, tmp_path):
    generator = getattr(generators, case["generator"])(*case["arguments"], seed=case["seed"])
    database = generator.create()
    assert rows(database) == case["rows"]
    assert (None if database.stamps is None else database.stamps.tolist()) == case["stamps"]
    generator.save(tmp_path / "db.txt")
    if len(database):
        read = FuzzyDatabase.fromFile(tmp_path / "db.txt")
        assert read.kind == database.kind and rows(read) == case["rows"]
    if "neighbours" in case:
        relation = {place: set(near) for place, near in case["neighbours"].items()}
        assert generator.createNeighbours(2.5).relation == relation
        generator.saveNeighbours(tmp_path / "near.txt", 2.5)
        assert Neighbours.fromFile(tmp_path / "near.txt").relation == relation


def test_properties():
    plain = FuzzyTransactionalDatabase(400, 30, 6, seed=1).create()
    lengths = np.diff(plain.indptr)
    assert lengths.min() == 1 and lengths.max() == 6 and len(plain.itemNames) == 30
    timed = FuzzyTemporalDatabase(400, 30, 6, 0.3, 0.5, seed=1).create()
    assert rows(timed) == rows(plain) and set(np.diff(timed.stamps).tolist()) == {0, 1, 2}
    assert FuzzyTemporalDatabase(5, 3, 2, 0, 0).create().stamps.tolist() == [1, 2, 3, 4, 5]
    assert FuzzyTemporalDatabase(4, 3, 2, 1).create().stamps.tolist() == [1, 1, 1, 1]
    assert len(FuzzyGeoReferentialTemporalDatabase(0, 3, 2, *GRID).create()) == 0


def test_neighbours_limit_the_patterns():
    generator = FuzzyGeoReferentialTemporalDatabase(300, 12, 8, *GRID, seed=3)
    database, near = generator.create(), generator.createNeighbours(4)
    everything = {frozenset(p.labels) for p in mine(database, 0.05)}
    nearby = {frozenset(p.labels) for p in mine(database, 0.05, neighbours=near)}
    expected = {p for p in everything if all(b in near.relation[a] for a in p for b in p if a != b)}
    assert nearby == expected and 12 < len(nearby) < len(everything)
    assert generator.createNeighbours(0).relation == {str(point): set() for point in generator.itemPoint.values()}


@pytest.mark.parametrize("build", [
    lambda: FuzzyTransactionalDatabase(-1, 3, 2), lambda: FuzzyTransactionalDatabase(5, 3, 4),
    lambda: FuzzyTransactionalDatabase(5, 3, 0), lambda: FuzzyTemporalDatabase(5, 3, 2, 1.5),
    lambda: FuzzyTemporalDatabase(5, 3, 2, 0.1, -0.1), lambda: FuzzyGeoReferentialTransactionalDatabase(5, 5, 2, 0, 0, 2, 2),
    lambda: FuzzyGeoReferentialTransactionalDatabase(5, 3, 2, 4, 0, 0, 4),
    lambda: FuzzyTransactionalDatabase(5, 3, 2).save("never.txt"),
    lambda: FuzzyGeoReferentialTransactionalDatabase(5, 3, 2, *GRID).createNeighbours(1)])
def test_wrong_use_is_refused(build):
    with pytest.raises(ValueError):
        build()


def test_example_of_the_documentation():
    assert doctest.testmod(generators).failed == 0
