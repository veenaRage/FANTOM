"""The tuning on random databases: what is drawn, which tasks are run, and what the models learn from them."""

import csv
import io
import json
import random
import sys

import numpy as np
import pytest

import atfpm
from atfpm import FuzzyDatabase, Kind, Neighbours, conf, tuning
from atfpm.agent.experience import Experience, home
from atfpm.agent.schema import taskProblems
from atfpm.agent.transfer import reference
from atfpm.data.synthetic import FAMILIES
from atfpm.progress import Progress
from atfpm.tuning import ALGORITHMS, TYPES, Dataset, Options, check, describe, draw, effects, main, segmented, tasks, tune

SMALL = dict(minTransactions=200, maxTransactions=600, minItems=6, maxItems=15, settings=2, patterns=(30,), workers=2, seconds=20)
quiet = lambda text: None


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    monkeypatch.setenv("ATFPM_UPLOAD", "off")


def test_the_default_databases_keep_the_limits_and_mix_types_and_structures():
    found = describe(Options())
    assert len(found) == 24 and found == describe(Options()) != describe(Options(seed=2))
    assert {(x.type, x.structure) for x in found} == {(a, b) for a in TYPES for b in FAMILIES}
    assert all(1000 <= x.transactions <= 1_000_000 and 2 <= x.items <= 500 for x in found)
    assert all(x.transactions * x.length * 1.4 <= 10_000_001 for x in found)
    assert max(x.transactions for x in found) > 500_000 and max(x.items for x in found) > 300
    assert set(ALGORITHMS) == set(atfpm.patterns.__all__)


@pytest.mark.parametrize("structure", FAMILIES)
@pytest.mark.parametrize("kind", TYPES)
def test_databases_have_the_described_size_and_type(kind, structure, monkeypatch):
    monkeypatch.setattr(tuning, "CELLS", 5000)       # drawn in several blocks
    dataset = Dataset("x", kind, structure, 2000, 20, 20.0 if structure == "dense" else 6.0, 3)
    database, neighbours = draw(dataset)
    assert len(database) == 2000 and len(database.itemNames) == 20
    assert database.kind is (Kind.temporal if "emporal" in kind else Kind.transactional)
    if database.stamps is not None:
        assert (np.diff(database.stamps) > 0).all()
    assert (neighbours is not None) == kind.startswith("georeferenced")
    if neighbours is not None:
        assert all(name.startswith("Point(") for name in database.itemNames) and any(neighbours.relation.values())
    items = len(np.unique(np.repeat(np.arange(2000), np.diff(database.indptr)) * 20 + database.itemOf[database.labels]))
    assert items / 2000 == pytest.approx(dataset.length, rel=0.15)
    again, _ = draw(dataset)
    assert np.array_equal(again.labels, database.labels) and np.array_equal(again.degrees, database.degrees)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_gets_valid_tasks(algorithm):
    kind = next(kind for kind, names in TYPES.items() if algorithm in names)
    database, neighbours = draw(Dataset("x", kind, "groups", 800, 12, 6.0, 5))
    data = segmented(database) if algorithm == "segmentPeriodic" else database
    found = tasks(data, neighbours, algorithm, Options(patterns=(20, 200)), random.Random(1))
    assert found
    for task in found:
        assert taskProblems(algorithm, task | ({} if neighbours is None else {"neighbours": True}), data) == ([], [])
        patterns = getattr(atfpm.patterns, algorithm)(data, *([neighbours] if neighbours else []), **task)
        assert len(patterns) > 0


def test_own_thresholds_replace_the_chosen_ones():
    database, _ = draw(Dataset("x", "temporal", "groups", 300, 8, 5.0, 5))
    options = Options(thresholds={"minSup": [0.2, 0.1], "maxPer": [50], "maxLength": [3]})
    assert tasks(database, None, "periodic", options, random.Random(1)) == [
        {"minSup": value, "maxPer": 50, "maxLength": 3} for value in (0.2, 0.1)]


@pytest.mark.parametrize("wrong", [dict(datasets=0), dict(minTransactions=10, maxTransactions=5), dict(types=("x",)),
                                   dict(algorithms=("x",)), dict(patterns=()), dict(seconds=0), dict(workers=0),
                                   dict(thresholds={"x": [1]}), dict(types=("temporal",), algorithms=("frequent",))])
def test_wrong_options(wrong):
    with pytest.raises(ValueError):
        Options(**wrong)


def interrupted(original):
    calls = []

    def run(*arguments):
        calls.append(1)
        return original(*arguments) if len(calls) == 1 else False
    return run


def test_a_tuning_records_all_types_goes_on_and_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "SHORT", 0)          # these databases are tiny
    monkeypatch.setattr("atfpm.agent.experience.allPackaged", lambda: [])    # which makes the training short
    options, output = Options(datasets=4, **SMALL), tmp_path / "runs.csv"
    with monkeypatch.context() as patch:             # the time is over after the first algorithm
        patch.setattr(tuning._Miner, "_algorithm", interrupted(tuning._Miner._algorithm))
        first = tune(Options(datasets=4, minutes=60, **SMALL), test=False, say=quiet)
    assert not first["complete"] and 0 < first["newRuns"]
    second = tune(options, keep=tmp_path / "data", output=output, say=quiet)
    assert second["complete"] and second["datasets"] == 4 and second["runs"] == first["runs"] + second["newRuns"]
    runs = Experience().runs(packaged=False)
    assert {run["family"] for run in runs} == set(ALGORITHMS) == {run["algorithmName"] for run in runs}
    assert all(set(run["chosenBy"].values()) == {"experiment"} for run in runs)
    assert tune(options, say=quiet)["newRuns"] == 0 and second["check"]["best"] >= second["check"]["after"] > 0
    with open(output, encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert len(table) == len(runs) and len({row["dataset"] for row in table}) == 4
    stem = next((tmp_path / "data").glob("*georeferencedTransactional*.neighbours.txt"))
    database = FuzzyDatabase.fromFile(str(stem).replace(".neighbours", ""))
    assert len(atfpm.patterns.georeferenced(database, Neighbours.fromFile(stem), 0.05))
    assert (home() / "execution.npz").exists()
    assert atfpm.recommend(database, minSup=0.1)["constraints"] == {}        # what was only tried is nobody's habit


def _run(source, setting, seconds, status="ok"):
    from atfpm.agent.features import NAMES
    features = dict.fromkeys(NAMES, 0.0) | {"rows": 3 + source % 7 / 7, "density": source % 5 / 5}
    return {"task": f"t{source}", "source": f"s{source}", "status": status, "seconds": seconds, "searchMemoryMB": 1.0, "patterns": 5,
            "execution": reference() | setting, "features": features, "algorithm": "atfpm", "validation": None}


def test_effects_and_check_find_what_helps():
    runs = [_run(k, setting, seconds) for k in range(24) for setting, seconds in (
        ({}, 1.0), ({"workers": 4, "chunksPerWorker": 32}, 0.5), ({"join": "column", "rowCost": None}, 2.0),
        ({"order": "count"}, 1.0))]
    found = effects(runs)
    assert found["workers=4"] == pytest.approx(2) and found["join=column"] == pytest.approx(0.5)
    assert found["order=count"] == pytest.approx(1)
    verdict = check(runs, runs)
    assert verdict["before"] == pytest.approx(1) and verdict["after"] == pytest.approx(2) == verdict["best"]
    assert verdict["worse"] == 0 and verdict["tasks"] == 24
    assert effects([run | {"seconds": run["seconds"] / 1000} for run in runs]) == {}          # too short to tell


def test_the_command_line(capsys):
    assert main(["--plan", "--datasets", "3", "--maxTransactions", "5000"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3 and not list(home().glob("tuning/*"))
    assert main(["--datasets", "0"]) == 1 and "at least 1" in capsys.readouterr().err
    conf.change(conf.permanentPath(home()), {("client", "statistics"): "none"})
    assert main(["--datasets", "1"]) == 1 and "statistics=local" in capsys.readouterr().err
    assert json.dumps(Options().thresholds) == "null"


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_one_bar_for_the_creation_and_one_for_each_database(monkeypatch):
    monkeypatch.setattr("atfpm.agent.experience.allPackaged", lambda: [])
    screen = Terminal()
    monkeypatch.setattr("sys.stderr", screen)
    tune(Options(datasets=2, **SMALL), test=False, say=quiet)
    lines = screen.getvalue().split("\n")
    assert [line.split("\r")[-1].split(" |")[0] for line in lines[:-1]] == ["Creating databases", "Mining [1/2]", "Mining [2/2]"]
    assert all("100%" in line.split("\r")[-1] for line in lines[:-1]) and "periodic" in lines[2]


def test_a_bar_is_drawn_only_where_it_can_move(monkeypatch):
    monkeypatch.delitem(sys.modules, "ipykernel", raising=False)
    file, screen = io.StringIO(), Terminal()
    for stream in (file, screen):
        with Progress("Work", 4, stream=stream) as bar:
            bar.advance(1, "a long note")
            assert " 25%" in bar.text() and "left" in bar.text() and "a long note" in bar.text()
            bar.clear()
            bar.advance(3, "")
    assert file.getvalue() == "" and screen.getvalue().endswith("\n") and "100%" in screen.getvalue()
    assert "100%" in Progress("Nothing", 0, shown=False).text()
    monkeypatch.setenv("COLUMNS", "30")              # a narrow terminal
    narrow = Terminal()
    Progress("A very long title of a bar", 4, stream=narrow)
    assert len(narrow.getvalue().strip("\r")) == 29
