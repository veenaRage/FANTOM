"""The agents end to end: what they do, what they ask, and what they refuse."""

import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from atfpm import Partition, mine
from atfpm.agent import AtfpmAgent, LocalProvider, ModelProvider, Policy, ProviderError
from atfpm.agent.agents import MonitoringAgent, RequirementAgent
from atfpm.agent.execution import Session
from atfpm.agent.experience import PACKAGED, Experience
from atfpm.agent.features import NAMES, features
from atfpm.agent.reporting import checkNumbers, explain
from atfpm.agent.schema import candidates, canonical, taskProblems, toExecution
from atfpm.agent.state import Ledger, Memory
from atfpm.agent.tools import updateLearningRepository
from atfpm.agent.transfer import (AttributeProfile, PartitionTransfer, Similarity, expectedImprovement, pareto, reference,
                                   residual, searchThreshold)
from atfpm.data.synthetic import familyDatabase, randomDatabase

DATABASE = familyDatabase("groups", 800, 16, 1)


def agentFor(tmp_path, answer=True, model=None, **policy):
    asked = []

    def approve(question):
        asked.append(question)
        return answer(question) if callable(answer) else answer
    return AtfpmAgent(model, Policy(maxWorkers=2, **policy), approve, tmp_path), asked


def expected(database, **parameters):
    return {tuple(sorted(labels)): measures for labels, measures in mine(database, **parameters)}


# -- the whole experiment -----------------------------------------------------------------------------------------------
def test_run_is_approved_exact_validated_and_recorded(tmp_path):
    agent, asked = agentFor(tmp_path)
    result = agent.mine(DATABASE, 0.05, maxPer=200)
    assert result.state == "COMPLETED", result.reason
    assert result.specification == {"family": "periodic", "parameters": {"minSup": 0.05, "maxPer": 200}}
    assert result.patterns() == expected(DATABASE, minSup=0.05, maxPer=200)
    assert result.validation["certificate"] == "exact"
    assert [q["kind"] for q in asked] == ["run"]
    report, ledger = result.report.read_text(), Ledger(result.folder / "ledger.jsonl")
    assert ledger.verify() and "[L" in report and "+09:00" in ledger.entries[0]["time"]
    lines = (result.folder / "ledger.jsonl").read_text().splitlines()
    entry = json.loads(lines[3])
    lines[3] = json.dumps(entry | {"agent": "someone"})
    (result.folder / "ledger.jsonl").write_text("\n".join(lines) + "\n")
    assert not Ledger(result.folder / "ledger.jsonl").verify()


def test_nothing_runs_without_approval(tmp_path):
    agent, asked = agentFor(tmp_path, answer=False)
    result = agent.mine(DATABASE, 0.05)
    assert result.state == "CANCELLED" and result.run is None and not (result.folder / "patterns.jsonl").exists()
    manual, asked = agentFor(tmp_path, answer=False, autonomy="manual")
    result = manual.mine(DATABASE)
    assert result.state == "CANCELLED" and [q["kind"] for q in asked] == ["trials"]
    assert {run["status"] for run in manual.experience.runs(packaged=False)} <= {"declined"}


def test_missing_minSup_is_advised_and_other_thresholds_are_asked_for(tmp_path):
    agent, _ = agentFor(tmp_path, autonomy="full")
    result = agent.mine(DATABASE, targetPatterns=(100, 150))
    assert result.state == "COMPLETED", result.reason
    assert 100 <= result.run["patterns"] <= 150 and result.advice["trail"]
    result = agent.mine(DATABASE, 0.05, maxIAT=5)
    assert result.state == "REQUIRES_USER_INPUT" and "minPS" in result.reason
    assert agent.mine(DATABASE, 0.05, targetPatterns=(1, 5)).state == "REQUIRES_USER_INPUT"
    plain = randomDatabase(50, 4, seed=0)
    assert "timestamps" in agent.mine(plain, 0.1, maxPer=3).reason


def test_recommendation_and_learning_modes(tmp_path):
    agent, asked = agentFor(tmp_path)
    result = agent.recommend(DATABASE, parameters={"minSup": 0.05})
    assert result.state == "RECOMMENDED" and result.run is None and not asked
    learned = agent.learn(DATABASE, {"minSup": 0.05}, runs=5)
    assert learned["runs"] == 6 and learned["failed"] == 0 and len(agent.experience.runs(packaged=False)) == 6
    assert agent.recommend(DATABASE, parameters={"minSup": 0.05}).recommendation["origin"] == "memory"


def test_runs_are_stored_with_their_family_and_thresholds(tmp_path):
    agent, _ = agentFor(tmp_path)
    agent.mine(DATABASE, 0.05, maxPer=200)
    run = agent.experience.runs(packaged=False)[-1]
    assert (run["family"], run["parameters"]) == ("periodic", {"maxPer": 200, "minSup": 0.05})
    updateLearningRepository(agent, DATABASE, "correlated", {"minSup": 9, "minAllConf": 0.2}, reference(), {"status": "ok"})
    run = agent.experience.runs(packaged=False)[-1]
    assert (run["family"], run["parameters"]) == ("correlated", {"minSup": 9, "minAllConf": 0.2})
    assert agent.experience.export(tmp_path / "runs.gz")
    with gzip.open(tmp_path / "runs.gz", "rt") as file:
        assert json.loads(file.readlines()[-1])["parameters"] == run["parameters"]


def test_experience_of_an_earlier_version_is_kept(tmp_path):
    old = ("task", "source", "features", "execution", "status", "seconds", "cpuSeconds", "searchMemoryMB", "patterns",
           "digest", "message", "version", "time")
    connection = sqlite3.connect(tmp_path / "old.sqlite")
    connection.execute(f"CREATE TABLE runs (id INTEGER PRIMARY KEY, {', '.join(old)})")
    connection.execute("INSERT INTO runs (task, features, execution, patterns) VALUES ('t', '{}', '{}', 7)")
    connection.commit()
    connection.close()
    experience = Experience(tmp_path / "old.sqlite")
    experience.add("u", "s", "georeferenced", {"minSup": 3, "neighbours": object()}, {}, {}, {"patterns": 8})
    first, second = Experience(tmp_path / "old.sqlite").runs(packaged=False)
    assert (first["patterns"], first["family"], first["parameters"]) == (7, None, None)
    assert (second["patterns"], second["family"], second["parameters"]) == (8, "georeferenced", {"minSup": 3})


def test_failures_have_a_reason_and_are_learned(tmp_path):
    agent, _ = agentFor(tmp_path, autonomy="full", maxPatterns=10)
    result = agent.mine(DATABASE, 0.01)
    assert result.state == "FAILED" and "raise" in result.reason
    assert agent.experience.runs(packaged=False)[-1]["status"] == "patterns"
    assert agent.mine("no such file", 0.1).state == "FAILED"
    assert agent.run(None).state == "REQUIRES_USER_INPUT"
    many = canonical({**reference(), "workers": 4, "chunksPerWorker": 32})
    judge = MonitoringAgent.judge
    assert judge({"status": "memory", "message": ""}, many, 1)["execution"]["workers"] == 1
    assert judge({"status": "memory", "message": ""}, reference(), 1)["action"] == "stop"
    assert judge({"status": "error", "message": "the process ended without a result"}, many, 1)["class"] == "infrastructure"


def test_wrong_result_is_not_completed(tmp_path, monkeypatch):
    agent, _ = agentFor(tmp_path)
    original = Session.run

    def damaged(self, *args, output=None, **more):
        run = original(self, *args, output=output, **more)
        if output:
            lines = Path(output).read_text().splitlines()
            entry = json.loads(lines[-1])
            entry["values"]["support"] += 1
            Path(output).write_text("\n".join([*lines[:-1], json.dumps(entry)]) + "\n")
        return run
    monkeypatch.setattr(Session, "run", damaged)
    result = agent.mine(DATABASE, 0.05)
    assert result.state == "VALIDATION_FAILED" and "do not use" in result.reason


# -- tables and the transfer of membership functions ------------------------------------------------------------------------
def test_membership_functions_transfer_only_what_a_person_approved(tmp_path):
    rng = np.random.default_rng(0)
    first, second = {"pm": rng.gamma(4, 5, 400)}, {"pm east": rng.gamma(4, 5.2, 400)}
    own = Partition(("Good", "Fair", "Bad"), (15, 30), (2, 2))
    full, _ = agentFor(tmp_path, autonomy="full")
    result = full.run(first, units="ug", parameters={"minSup": 0.05})
    assert "NOT approved" in result.partitions["pm"][1] and not full.knowledge.entries
    agent, asked = agentFor(tmp_path, answer=lambda q: own if q["kind"] == "partition" else True)
    result = agent.run(first, units="ug", parameters={"minSup": 0.05})
    assert result.partitions["pm"][0] == own
    again, asked = agentFor(tmp_path)
    result = again.run(second, units="ug", parameters={"minSup": 0.05})
    assert result.state == "COMPLETED", result.reason
    assert asked[0]["details"]["origin"] == "transfer" and result.partitions["pm east"][0] == own


def test_partition_transfer_abstains_and_rescales():
    rng = np.random.default_rng(1)
    knowledge, values = PartitionTransfer(), rng.normal(20, 5, 2000)
    knowledge.learn(AttributeProfile.of("t", values, "C"), Partition(("L", "H"), (20,), (2,)))
    moved, _, _ = knowledge.propose(AttributeProfile.of("f", values * 1.8 + 32, "F"))
    assert moved.bounds[0] == pytest.approx(68, abs=0.5) and moved.widths[0] == pytest.approx(3.6, abs=0.4)
    assert knowledge.propose(AttributeProfile.of("t2", values + 40, "C")) is None
    assert knowledge.propose(AttributeProfile.of("x", rng.pareto(1, 2000))) is None


# -- transfer of thresholds and settings ----------------------------------------------------------------------------------
@pytest.mark.parametrize("curve", [None, "right", "wrong"])
def test_threshold_search_is_right_even_with_a_wrong_curve(curve):
    count = lambda x: int(1e6 / x**1.5)
    grid = np.unique(np.geomspace(1, 5000, 30).astype(int))
    prediction = {None: None, "right": np.log10(1 + 1e6 / grid**1.5), "wrong": np.linspace(1, 0, len(grid))}[curve]
    value, trail = searchThreshold(lambda x: count(x) if x > 3 else None, 1, 5000, (900, 1100), grid, prediction, 20)
    assert 900 <= count(value) <= 1100
    assert curve != "right" or len(trail) <= 2


def test_adaptation_corrects_the_prior_and_novelty_is_noticed():
    options = candidates(2)
    truth = np.array([-0.5 if s["workers"] == 2 else 0.0 for s in options])
    observed = [(options[i], truth[i]) for i in range(0, len(options), len(options) // 6)]
    prior = np.zeros(len(options))
    mean, _ = residual(options, prior, prior + 0.3, observed, np.zeros(len(observed)))
    assert np.abs(mean - truth).mean() < np.abs(prior - truth).mean()
    assert (expectedImprovement(mean, np.full(len(mean), 0.1), 0.0) >= 0).all()
    known = Similarity(np.column_stack([np.random.default_rng(0).random((50, 3)), np.zeros(50)]))
    assert known.knows([0.5, 0.5, 0.5, 0]) and not known.knows([9, 9, 9, 0]) and not known.knows([0.5, 0.5, 0.5, 1])
    assert pareto([[1, 3], [2, 2], [3, 3], [3, 1]]) == [0, 1, 3]


def test_the_pareto_front_equals_the_comparison_of_all_pairs():
    rng = np.random.default_rng(0)
    for size in (0, 1, 2, 30, 300):
        costs = rng.integers(0, 12, (size, 2)) / 10         # with many ties and equal points
        assert pareto(costs) == [i for i, c in enumerate(costs) if not ((costs <= c).all(1) & (costs < c).any(1)).any()]


def test_every_setting_gives_the_same_patterns():
    options = candidates(4)
    chosen = [options[i] for i in np.random.default_rng(0).choice(len(options), 60, replace=False)]
    assert len({mine(DATABASE, 0.03, maxPer=300, execution=toExecution(s)).digest() for s in chosen}) == 1
    assert mine(DATABASE, 0.03).digest() != mine(DATABASE, 0.04).digest()


@pytest.mark.skipif(not PACKAGED.exists(), reason="no packaged experience")
def test_packaged_experience_is_used(tmp_path):
    agent, _ = agentFor(tmp_path)
    assert {r["execution"]["workers"] for r in agent.configuration.runs} >= {1, 2, 4}
    assert all(r["features"].keys() == set(NAMES) for r in agent.configuration.runs)
    result = agent.recommend(DATABASE, parameters={})
    assert result.state == "RECOMMENDED" and "transferred" in result.advice["reason"]
    assert result.recommendation["predictedSeconds"] is not None


# -- language ---------------------------------------------------------------------------------------------------------------
class Script(ModelProvider):
    name, remote = "script", False

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, system=None, maxTokens=4096):
        self.seen.append(json.dumps(messages))
        return self.replies.pop(0)


def specification(**more):
    return json.dumps({"family": "periodic", "parameters": [{"name": "minSup", "value": 0.05}, {
        "name": "maxPer", "value": 200}], "minPatterns": None, "maxPatterns": None, "objective": "runtime",
        "maxRuntime": None, "maxMemory": None, "previous": False} | more)


def test_model_reads_the_request_but_sees_no_rows(tmp_path):
    model = Script("no json", specification(), "The pair covers 99999 rows.")
    agent, _ = agentFor(tmp_path, model=model)
    result = agent.run(DATABASE, "periodic patterns, minSup 5%, back within 200 hours")
    assert result.state == "COMPLETED", result.reason
    assert result.specification["parameters"] == {"minSup": 0.05, "maxPer": 200}
    assert "discarded" in result.explanationNote and "99999" not in result.explanation
    assert not any(name in model.seen[0] for name in DATABASE.names)
    invented = Script(specification())
    result = agentFor(tmp_path, model=invented)[0].run(DATABASE, "periodic patterns with minSup 0.05")
    assert result.state == "FAILED" and "maxPer=200, which the request does not state" in result.reason


def test_remote_models_need_permission(tmp_path):
    assert LocalProvider("http://192.0.2.1:80").remote and not LocalProvider("http://127.0.0.1:1").remote
    with pytest.raises(PermissionError):
        AtfpmAgent(LocalProvider("http://192.0.2.1:80"), folder=tmp_path)
    with pytest.raises(ProviderError):
        LocalProvider("http://127.0.0.1:1").chat([{"role": "user", "content": "x"}])


def test_claude_provider_sends_the_documented_request():
    from types import SimpleNamespace as N
    from atfpm.agent import AnthropicProvider
    sent = {}

    def create(**request):
        sent.update(request)
        return N(stop_reason=reason, content=[N(type="thinking"), N(type="text", text='{"a": 1}')])
    client = N(beta=N(messages=N(create=create)))
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    reason = "end_turn"
    assert AnthropicProvider(client=client).structured([{"role": "user", "content": "x"}], schema) == {"a": 1}
    assert sent["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}
    reason = "refusal"
    with pytest.raises(ProviderError):
        AnthropicProvider(client=client).chat([{"role": "user", "content": "x"}])


@pytest.mark.parametrize("text, family, parameters, target", [
    ("frequent patterns with minSup 5%", "frequent", {"minSup": 0.05}, None),
    ("Partially periodic patterns, minSup=10, maxIAT 3 and minPS 0.2", "partiallyPeriodic",
     {"minSup": 10, "maxIAT": 3, "minPS": 0.2}, None),
    ("about 100 correlated patterns with minAllConf 0.4", "correlated", {"minAllConf": 0.4}, (70, 140)),
    ("georeferenced periodic, at most 50 patterns", "georeferencedPeriodic", {}, (1, 50)),
    ("200 to 300 patterns using little memory", "frequent", {}, (200, 300))])
def test_rules_read_simple_requests(text, family, parameters, target):
    found = RequirementAgent.rules(text)
    assert (found.family, found.parameters, found.targetPatterns) == (family, parameters, target)


def test_experiments_are_listed_by_time(tmp_path):
    memory = Memory(tmp_path)
    started = [memory.new(str(k)).id for k in range(20)]
    assert [entry["id"] for entry in memory.entries()] == started


def test_requests_can_refer_to_the_last_experiment(tmp_path):
    agent, _ = agentFor(tmp_path)
    assert agent.run(DATABASE, "same as last time").state == "REQUIRES_USER_INPUT"
    agent.mine(DATABASE, 0.05, maxPer=200)
    result = agent.run(DATABASE, "same as last time but minSup 0.1")
    assert result.specification == {"family": "periodic", "parameters": {"minSup": 0.1, "maxPer": 200}}
    entries = agent.memory.entries()
    assert entries[1]["objective"] == "periodic patterns with {'maxPer': 200, 'minSup': 0.05}"
    agent.memory.delete(entries[0]["id"])
    assert len(agent.memory.entries()) == len(entries) - 1
    with pytest.raises(KeyError):
        agent.memory.delete("../..")


def test_numbers_in_explanations_and_schema():
    assert checkNumbers("12.5 of 1,000 rows", "support 12.5, 1000 rows") == []
    assert checkNumbers("about 13 rows", "12.5") == ["13"]
    assert "co-occurrence" in explain([(("a.Low", "b.High"), {"support": 3.0})], 10)[0]
    assert taskProblems("nonsense", {})[1] and taskProblems("coverage", {"minSup": 1})[1]
    assert features(DATABASE, "frequent", {"minSup": 0.1}).keys() == set(NAMES)
