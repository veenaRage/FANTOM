"""The energy of a search: measured with counters, estimated from a stated power, or unknown."""

import json

import pytest

import atfpm
from atfpm import patterns
from atfpm.__main__ import main
from atfpm.agent.experience import Experience
from atfpm.agent.sharing import anonymous, valid
from atfpm.data.neighbours import Neighbours
from atfpm.data.synthetic import randomDatabase
from atfpm.engine import energy
from atfpm.engine.energy import WATTS, Energy, Meter, busySeconds, counters, difference

DATABASE = randomDatabase(60, 5, temporal=True, seed=1)
SEGMENTED = randomDatabase(60, 4, seed=1)
object.__setattr__(SEGMENTED, "kind", atfpm.Kind.segmented)
NEAR = Neighbours({item: set(DATABASE.itemNames) - {item} for item in DATABASE.itemNames})
CALLS = {
    "mine": lambda: atfpm.mine(DATABASE, 0.1), "mineTopK": lambda: atfpm.mineTopK(DATABASE, 5),
    "mineCoverage": lambda: atfpm.mineCoverage(DATABASE, 0.2, 0.3, 0.5, maxLength=2),
    "frequent": lambda: patterns.frequent(DATABASE, 0.1), "correlated": lambda: patterns.correlated(DATABASE, 0.1, 0.2),
    "periodic": lambda: patterns.periodic(DATABASE, 0.1, 100),
    "partiallyPeriodic": lambda: patterns.partiallyPeriodic(DATABASE, 0.1, 5, 3),
    "segmentPeriodic": lambda: patterns.segmentPeriodic(SEGMENTED, 0.1),
    "georeferenced": lambda: patterns.georeferenced(DATABASE, NEAR, 0.1),
    "georeferencedPeriodic": lambda: patterns.georeferencedPeriodic(DATABASE, NEAR, 0.1, 100),
    "coverage": lambda: patterns.coverage(DATABASE, 0.2, 0.3, 0.5, maxLength=2)}


@pytest.fixture(autouse=True)
def noCounters(monkeypatch):
    """The computer of the tests may have counters or not."""
    monkeypatch.delenv(WATTS, raising=False)
    monkeypatch.setattr(energy, "counters", dict)


def fake(monkeypatch, joules, busy, own):
    """Counters that advance by ``joules`` while all programs use ``busy`` and this one ``own`` seconds."""
    readings = {"n": 0}

    def read():
        readings["n"] += 1
        return {"p": (int(readings["n"] * joules * 1e6), 10**15)}
    times = lambda step: (step * n for n in range(10**6))
    everyone, mine = times(busy), times(own)
    monkeypatch.setattr(energy, "counters", read)
    monkeypatch.setattr(energy, "busySeconds", lambda: next(everyone))
    monkeypatch.setattr(energy.time, "process_time", lambda: next(mine))


def test_the_algorithms_here_are_all():
    assert set(patterns.__all__) <= set(CALLS)


@pytest.mark.parametrize("name", CALLS)
def test_every_algorithm_tells_its_energy(name, monkeypatch):
    assert CALLS[name]().energy == Energy()
    monkeypatch.setenv(WATTS, "300")
    found = CALLS[name]()
    assert found.energy.source == "estimated" and found.energy.joules >= 0 and found.energy.measured is None
    fake(monkeypatch, joules=10, busy=4, own=1)
    found = CALLS[name]()
    assert found.energy.source == "measured" and found.energy.measured > 0        # which wins over the estimate
    assert found.energy.joules < found.energy.processorJoules
    assert str(found.energy) in repr(found) and found.longerThan(1).energy == found.energy


def test_a_run_gets_its_part_of_the_processors(monkeypatch):
    fake(monkeypatch, joules=10, busy=4, own=1)
    assert Meter().read() == Energy(2.5, "measured", 10)
    fake(monkeypatch, joules=10, busy=0.5, own=1)       # the clocks differ in their resolution
    assert Meter().read() == Energy(10, "measured", 10)
    monkeypatch.setattr(energy, "busySeconds", lambda: None)
    assert Meter().read() == Energy(10, "measured", 10)


@pytest.mark.parametrize("text, joules", [("200", 2.0), ("0", None), ("-5", None), ("many", None), ("nan", None), ("", None)])
def test_the_estimate_needs_a_power(monkeypatch, text, joules):
    fake(monkeypatch, 0, 0, own=1)
    monkeypatch.setattr(energy, "counters", dict)
    monkeypatch.setattr(energy.os, "cpu_count", lambda: 100)
    monkeypatch.setenv(WATTS, text)
    assert Meter().read() == (Energy() if joules is None else Energy(joules, "estimated"))


def test_counters(tmp_path):
    assert counters(tmp_path) == {} and difference({}, {}) is None
    for folder, name in (("intel-rapl:0", "package-0"), ("intel-rapl:0:0", "core"), ("intel-rapl:1", "package-1")):
        (tmp_path / folder).mkdir()
        for file, text in (("name", name), ("energy_uj", "900"), ("max_energy_range_uj", "999")):
            (tmp_path / folder / file).write_text(text)
    before = counters(tmp_path)
    assert len(before) == 2                          # the cores are part of their processor
    (tmp_path / "intel-rapl:0" / "energy_uj").write_text("100")      # started again
    (tmp_path / "intel-rapl:1" / "energy_uj").write_text("950")
    assert difference(before, counters(tmp_path)) == pytest.approx(250 / 1e6)
    (tmp_path / "intel-rapl:1" / "energy_uj").unlink()               # a part of the energy would be wrong
    assert counters(tmp_path) == {}


def test_busy_time(tmp_path):
    path = tmp_path / "stat"
    path.write_text("cpu  100 20 30 9999 8888 4 6 0 0 0\ncpu0 1 2 3\n")
    assert busySeconds(path) == 160 / energy.os.sysconf("SC_CLK_TCK")
    path.write_text("nothing")
    assert busySeconds(path) is None and busySeconds(tmp_path / "missing") is None


def test_only_measured_energy_is_recorded(monkeypatch):
    atfpm.setTransferLearning("available", "local")
    monkeypatch.setenv(WATTS, "300")
    atfpm.mine(DATABASE, 0.1)
    fake(monkeypatch, joules=10, busy=4, own=1)
    found = patterns.periodic(DATABASE, 0.1, 100)
    runs = Experience().runs(packaged=False)
    assert [run["energyJoule"] for run in runs] == [None, found.energy.joules]
    assert valid(json.loads(json.dumps(anonymous(runs[1], "salt"))))


def test_the_command_tells_the_energy(tmp_path, monkeypatch, capsys):
    path = str(tmp_path / "database.txt")
    DATABASE.save(path)
    assert main([path, "--minSup", "0.1"]) == 0 and "Energy: unknown" in capsys.readouterr().out
    monkeypatch.setenv(WATTS, "300")
    assert main([path, "--minSup", "0.1"]) == 0 and "Energy: about " in capsys.readouterr().out
