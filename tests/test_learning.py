"""What is recorded of every run, how the models learn from several users, and how they are kept."""

import csv
import json
import sqlite3

import numpy as np
import pytest

from atfpm import mine, mineCoverage
from atfpm.__main__ import main as atfpm
from atfpm.agent import AtfpmAgent, Policy
from atfpm.agent.agents import ConfigurationAgent
from atfpm.agent.collect import main as collect
from atfpm.agent.experience import COLUMNS, Experience
from atfpm.agent.sharing import FIELDS, anonymous, valid
from atfpm.agent.tools import updateLearningRepository
from atfpm.agent.train import train
from atfpm.agent.transfer import Forest, ThresholdTransfer, reference, usable
from atfpm.agent.worker import energyCounters, energyJoule
from atfpm.data.synthetic import familyDatabase
from atfpm.feedback import FORM, feedbackLink

DATABASE = familyDatabase("groups", 400, 14, 1)
COVERAGE = {"minRF": 0.05, "minCS": 0.2, "maxOR": 0.6, "maxLength": 3}


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    monkeypatch.setenv("ATFPM_UPLOAD", "off")


def agentFor(folder, answer=True, user="A", **policy):
    return AtfpmAgent(policy=Policy(**{"maxWorkers": 2} | policy), approve=lambda q: answer, folder=folder, user=user)


def last(agent):
    return agent.experience.runs(packaged=False)[-1]


def test_a_run_records_who_chose_what_and_the_verdict(tmp_path):
    agent = agentFor(tmp_path)
    result = agent.mine(DATABASE, 0.1, maxPer=100)
    run = last(agent)
    assert run["user"] == "A" and run["accepted"] is True and run["validation"] == "validated"
    assert run["chosenBy"] == {"minSup": "user", "maxPer": "user", "execution": "agent"}
    assert run["recommended"]["execution"] == run["execution"] and run["limits"]["memoryMB"] == 4096
    assert run["peakMemoryMB"] > 0 and run["communicationMB"] == 0
    assert run["optional"]["periodicity"] and not run["optional"]["correlation"]
    assert result.optional == run["optional"] and "Optional features on: periodicity" in result.summary()
    assert "Optional features on: periodicity" in result.report.read_text()
    result = agent.run(DATABASE, family="frequent", targetPatterns=(20, 200))
    run = last(agent)
    assert run["chosenBy"]["minSup"] == "agent" and run["recommended"]["parameters"] == {"minSup": run["parameters"]["minSup"]}


def test_a_rejected_recommendation_is_recorded_and_not_repeated(tmp_path):
    agent = agentFor(tmp_path, answer=False)
    assert agent.mine(DATABASE, 0.1).state == "CANCELLED"
    run = last(agent)
    assert run["status"] == "declined" and run["accepted"] is False and valid(anonymous(run, "salt"))
    agent = agentFor(tmp_path, answer={"execution": {"workers": 2, "join": "row"}})
    result = agent.mine(DATABASE, 0.1)
    assert result.state == "COMPLETED", result.reason
    run = last(agent)
    assert run["accepted"] is False and run["chosenBy"]["execution"] == "user" and run["execution"]["join"] == "row"
    proposed = run["recommended"]["execution"]
    assert agent.configuration.declined(run["source"], "A") == [proposed]
    assert agent.configuration.declined(run["source"], "B") == []
    if proposed != reference():
        assert agentFor(tmp_path).recommend(DATABASE, parameters={"minSup": 0.1}).recommendation["execution"] != proposed
    assert agentFor(tmp_path, answer={"execution": {"magic": 1}}).mine(DATABASE, 0.1).state == "FAILED"


@pytest.mark.parametrize("family, parameters", [
    ("frequent", {"minSup": 0.1}), ("correlated", {"minSup": 0.1, "minAllConf": 0.2}), ("periodic", {"minSup": 0.1, "maxPer": 90}),
    ("partiallyPeriodic", {"minSup": 0.1, "maxIAT": 5, "minPS": 0.05}), ("coverage", COVERAGE)])
def test_every_algorithm_sends_the_same_fields(tmp_path, family, parameters):
    agent = agentFor(tmp_path)
    assert agent.learn(DATABASE, parameters, family, runs=2)["failed"] == 0
    for run in agent.experience.runs(packaged=False):
        record = anonymous(run, "salt")
        assert record.keys() == {*FIELDS, "algorithmName"} and valid(record) and "user" not in record
        assert record["optional"] and all(record[name] is not None for name in (
            "features", "execution", "seconds", "searchMemoryMB", "peakMemoryMB", "patterns", "communicationMB", "limits"))


def test_coverage_settings_are_learned(tmp_path):
    agent = agentFor(tmp_path)
    result = agent.run(DATABASE, family="coverage", parameters=COVERAGE)
    assert result.recommendation["origin"] == "default" and result.state == "COMPLETED", result.reason
    assert max(map(len, result.patterns())) <= 3
    fast = reference() | {"workers": 2, "chunksPerWorker": 32}
    for seed in range(12):                           # two threads are clearly faster
        other = familyDatabase("groups", 300 + 20 * seed, 12, seed)
        for setting, seconds in ((reference(), 4.0), (fast, 2.0)):
            updateLearningRepository(agent, other, "coverage", COVERAGE, setting, {
                "status": "ok", "patterns": 9, "seconds": seconds, "searchMemoryMB": 5.0})
    plan = agent.recommend(DATABASE, family="coverage", parameters=COVERAGE).recommendation
    assert plan["origin"].startswith("transfer") and plan["execution"] == fast, plan


def test_direct_calls_tell_their_optional_features(tmp_path, capsys):
    found = mine(DATABASE, 0.1, maxPer=100, workers=1)
    assert found.optional["periodicity"] and not found.optional["multithreading"] and not found.optional["partialPeriodicity"]
    assert mineCoverage(DATABASE, 0.1, 0.3, 0.5).optional == {"lengthLimit": False, "multithreading": False}
    path = tmp_path / "d.txt"
    path.write_text("a\tb:0.5\t0.6\nb:0.7\n")
    assert atfpm([str(path), "--minSup", "0.5"]) == 0
    assert "Optional features on:" in capsys.readouterr().out


# -- five users ---------------------------------------------------------------------------------------------------------
USERS = {"A": ("dense", 200, 10, 1), "B": ("independent", 900, 40, 1), "C": ("dense", 700, 12, 2), "D": ("skewed", 400, 20, 1),
         "E": ("bursts", 500, 16, 2)}


def test_five_users_teach_one_local_model(tmp_path, capsys):
    files = []
    for number, (user, (kind, rows, items, workers)) in enumerate(USERS.items()):
        agent = agentFor(tmp_path / user, user=user, maxWorkers=workers, autonomy="full")
        for minSup in (0.3, 0.2) if user == "D" else (0.2,):
            result = agent.mine(familyDatabase(kind, rows, items, number), minSup)
            assert result.state == "COMPLETED", result.reason
        files.append(agent.experience.path)
    before = files[0].read_bytes()
    said = []
    agent = train(tmp_path / "company", files, test=True, say=said.append)
    assert files[0].read_bytes() == before
    users = agent.experience.users()
    assert users.keys() == set(USERS) and users["D"]["runs"] >= 2 and all(x["failed"] == 0 for x in users.values())
    assert any("check on 5 databases" in line for line in said)
    count = len(agent.experience.runs(packaged=False))
    again = train(tmp_path / "company", files, say=said.append)
    assert len(again.experience.runs(packaged=False)) == count           # merged only once
    assert sorted(p.name for p in (tmp_path / "company").glob("*.npz")) == ["execution.npz", "thresholds.npz"]


def test_models_are_kept_and_renewed(tmp_path, monkeypatch):
    agent = agentFor(tmp_path)
    first = agent.configuration.thresholds
    monkeypatch.setattr(ThresholdTransfer, "__init__", lambda *_: pytest.fail("trained again"))
    second = ConfigurationAgent(Experience(tmp_path / "experience.sqlite")).thresholds
    x = first.similarity.vectors[:50]
    assert np.array_equal(first.model.each(x), second.model.each(x))
    assert first.similarity.novelty(x[3] * 1.1) == second.similarity.novelty(x[3] * 1.1)
    monkeypatch.undo()
    monkeypatch.setenv("ATFPM_UPLOAD", "off")
    stamp = (tmp_path / "thresholds.npz").stat().st_mtime_ns
    agent.learn(DATABASE, {"minSup": 0.1}, runs=1)
    assert agent.configuration.thresholds is not first and (tmp_path / "thresholds.npz").stat().st_mtime_ns != stamp
    (tmp_path / "thresholds.npz").write_bytes(b"damaged")
    assert ConfigurationAgent(agent.experience).thresholds.ready


def test_the_stored_forest_equals_the_trained_one():
    from sklearn.ensemble import ExtraTreesRegressor
    rng = np.random.default_rng(0)
    x = rng.random((300, 5)).astype(np.float32)
    model = ExtraTreesRegressor(20, random_state=0).fit(x, x[:, 0] + x[:, 1] ** 2)
    new = rng.random((100, 5)).astype(np.float32)
    assert np.allclose(Forest.of(model).each(new).mean(0), model.predict(new), rtol=1e-12)


def test_refuted_and_foreign_runs_do_not_teach(tmp_path):
    agent = agentFor(tmp_path)
    run = {"status": "ok", "patterns": 5, "seconds": 1.5, "communicationMB": 12.5, "energyJoule": 80.0}
    updateLearningRepository(agent, DATABASE, "partiallyPeriodic", {"minSup": 0.1, "maxIAT": 5, "minPS": 2},
                             {"partitions": 8, "workers": 4}, run, algorithm="ADFP-growth", optional={"compression": True})
    found = last(agent)
    assert found["communicationMB"] == 12.5 and not usable(found) and valid(anonymous(found, "salt"))
    assert agent.configuration.execution.ready
    agent.learn(DATABASE, {"minSup": 0.1}, runs=1)
    number = agent.experience.numbered()[-1][0]
    agent.experience.judge(number, "failed")
    assert not usable(last(agent))


def test_merge_reads_files_of_earlier_versions(tmp_path):
    agent = agentFor(tmp_path / "a", user=None)
    agent.learn(DATABASE, {"minSup": 0.1}, runs=0)
    old = [c for c in COLUMNS[:COLUMNS.index("algorithm")]]
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE runs (id INTEGER PRIMARY KEY, {', '.join(old)})")
        run = last(agent)
        connection.execute(f"INSERT INTO runs ({', '.join(old)}) VALUES ({', '.join('?' * len(old))})", [
            json.dumps(run[c]) if isinstance(run[c], dict) else run[c] for c in old])
    target = Experience(tmp_path / "all.sqlite")
    assert target.merge(path, "B") == 1 and target.merge(path, "B") == 0
    assert target.runs(packaged=False)[0]["user"] == "B"
    with pytest.raises(sqlite3.Error):
        target.merge(tmp_path / "absent.sqlite")
    assert not (tmp_path / "absent.sqlite").exists()


def test_collect_writes_features_and_labels(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ATFPM_HOME", str(tmp_path / "home"))
    paths = []
    for seed in range(2):
        paths.append(str(tmp_path / f"d{seed}.txt"))
        familyDatabase("groups", 200, 10, seed).save(paths[-1])
    out = tmp_path / "runs.csv"
    assert collect([*paths, "--minSup", "0.3", "0.2", "--workers", "1", "2", "--random", "1", "--output", str(out)]) == 0
    with open(out, newline="") as file:
        table = list(csv.DictReader(file))
    assert len(table) == 2 * 2 * 3 and sum(row["optimal"] == "True" for row in table) == 4
    row = table[0]
    lengths = np.diff(familyDatabase("groups", 200, 10, 0).indptr)
    assert row["transactions"] == "200" and float(row["averageLength"]) == pytest.approx(lengths.mean(), abs=1e-3)
    assert float(row["lengthVariance"]) == pytest.approx(lengths.var(), abs=1e-3)
    assert row["optionalOn"] and "periodicity" in row["optionalOff"] and row["success"] == "True"
    assert float(row["efficiency"]) == pytest.approx(float(row["speedup"]) / int(row["workers"]), abs=1e-3)
    assert collect([str(tmp_path / "absent"), "--minSup", "1"]) == 1


def test_hardware_holds_capacities_and_no_names(tmp_path):
    import platform
    from atfpm.agent.hardware import FIELDS as HARDWARE
    from atfpm.agent.hardware import hardware
    found = hardware()
    assert found.keys() == set(HARDWARE) and found["memoryGB"] >= found["availableMemoryGB"] > 0 and found["threads"] >= 1
    assert platform.node() not in json.dumps(found)
    empty = hardware(str(tmp_path))                  # a computer that tells nothing
    assert empty["memoryGB"] is None and empty["cacheMB"] is None and empty["gpus"] == []
    agent = agentFor(tmp_path)
    agent.learn(DATABASE, {"minSup": 0.1}, runs=0)
    record = anonymous(last(agent), "salt")
    assert record["hardware"]["processor"] == found["processor"] and valid(record)
    for bad in ({"hostname": "x"}, record["hardware"] | {"processor": "<script>"}, record["hardware"] | {"gpus": [1]}):
        assert not valid(record | {"hardware": bad})


def test_energy_counters(tmp_path):
    assert energyCounters(tmp_path) == {} and energyJoule({}, {}) is None
    folder = tmp_path / "intel-rapl:0"
    folder.mkdir()
    for name, text in (("name", "package-0"), ("energy_uj", "900"), ("max_energy_range_uj", "999")):
        (folder / name).write_text(text)
    before = energyCounters(tmp_path)
    (folder / "energy_uj").write_text("100")
    assert energyJoule(before, energyCounters(tmp_path)) == pytest.approx(200 / 1e6, abs=1e-3)


def test_feedback_only_opens_a_form(monkeypatch, capsys):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    link = feedbackLink("clear & short", 4)
    assert link.startswith(FORM + "?template=feedback.yml") and "clear+%26+short" in link and "4+-+good" in link
    assert atfpm(["feedback", "--no-browser"]) == 0 and not opened
    assert atfpm(["feedback", "--rating", "5"]) == 0 and len(opened) == 1
    with pytest.raises(ValueError):
        feedbackLink(rating=9)
