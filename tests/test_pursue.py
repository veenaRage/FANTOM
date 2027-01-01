"""The planner: it goes on after a failure, asks before it changes a threshold, and stops."""

import json

from atfpm.agent import AtfpmAgent, ModelProvider, Policy
from atfpm.agent.agents import OptimizationAgent
from atfpm.agent.features import features
from atfpm.agent.state import Ledger
from atfpm.data.synthetic import familyDatabase

DATABASE = familyDatabase("groups", 800, 16, 1)
NOTHING = "frequent patterns with minSup 790"        # no pattern reaches it


def agentFor(folder, answer=True, model=None, **policy):
    asked = []
    return AtfpmAgent(model, Policy(maxWorkers=1, **policy), lambda q: asked.append(q) or answer, folder), asked


class Script(ModelProvider):
    name, remote = "script", False

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def structured(self, messages, schema, system=None, maxTokens=4096):
        self.seen.append(messages[-1]["content"])
        return self.replies.pop(0)

    def chat(self, messages, system=None, maxTokens=4096):
        raise RuntimeError


REQUEST = {"family": "frequent", "parameters": [{"name": "minSup", "value": 790}], "minPatterns": None, "maxPatterns": None,
           "objective": "runtime", "maxRuntime": None, "maxMemory": None, "previous": False}
DECISION = {"action": "finish", "reason": "done", "minPatterns": None, "maxPatterns": None, "parameters": []}


def test_a_goal_that_is_reached_needs_one_step(tmp_path):
    agent, _ = agentFor(tmp_path)
    found = agent.pursue(DATABASE, "frequent patterns with minSup 0.1")
    assert found.state == "REACHED" and len(found.steps) == 1 and found.result.validation["status"] == "validated"


def test_no_patterns_lead_to_a_search_after_approval(tmp_path):
    agent, asked = agentFor(tmp_path, autonomy="full")
    found = agent.pursue(DATABASE, NOTHING, maxSteps=3)
    assert found.state == "REACHED" and [d.action for _, d in found.steps] == ["searchThreshold", "finish"], found.summary()
    assert [q["kind"] for q in asked] == ["revise"] and 100 <= found.result.run["patterns"] <= 10_000
    first = Ledger(found.steps[0][0].folder / "ledger.jsonl")
    assert first.verify() and [e["action"] for e in first.entries[-2:]] == ["decide", "approval"]
    assert "searchThreshold" in found.summary()


def test_the_thresholds_of_the_user_stay_without_approval(tmp_path):
    agent, _ = agentFor(tmp_path, answer=False, autonomy="full")
    found = agent.pursue(DATABASE, NOTHING)
    assert found.state == "REQUIRES_USER_INPUT" and len(found.steps) == 1 and "not approved" in found.reason


def test_a_model_decides_but_cannot_skip_the_approval(tmp_path):
    change = DECISION | {"action": "changeThresholds", "parameters": [{"name": "minSup", "value": 100}], "reason": "none of 12345"}
    model = Script(REQUEST, change, DECISION)
    agent, asked = agentFor(tmp_path, model=model, autonomy="full")
    found = agent.pursue(DATABASE, NOTHING)
    assert found.state == "REACHED" and found.result.specification["parameters"] == {"minSup": 100}
    assert [q["kind"] for q in asked] == ["revise"] and "12345" not in found.summary()
    assert not any(label in text for text in model.seen for label in DATABASE.names)


def test_a_useless_model_is_replaced_by_the_rules_and_repetitions_stop(tmp_path):
    agent, _ = agentFor(tmp_path / "a", model=Script(REQUEST, {"action": "dance"}, DECISION), autonomy="full")
    assert agent.pursue(DATABASE, NOTHING).steps[0][1].action == "searchThreshold"
    same = DECISION | {"action": "changeThresholds", "parameters": [{"name": "minSup", "value": 790}]}
    agent, _ = agentFor(tmp_path / "b", model=Script(REQUEST, same), autonomy="full")
    assert "repeat" in agent.pursue(DATABASE, NOTHING).reason
    agent, _ = agentFor(tmp_path / "c", autonomy="full")
    assert "in 1 steps" in agent.pursue(DATABASE, NOTHING, maxSteps=1).reason


def test_a_model_chooses_only_among_good_settings(tmp_path):
    agent, _ = agentFor(tmp_path)
    task = features(familyDatabase("groups", 5000, 40, 1), "frequent", {"minSup": 0.05})
    plain = OptimizationAgent(agent.configuration).choose(task, "runtime", 4)
    if plain["origin"] == "default":                 # nothing to choose
        return
    model = Script({"choice": 1, "reason": "less memory"}, {"choice": 99, "reason": "invented"})
    chooser = OptimizationAgent(agent.configuration, payback=0, model=model)
    chosen = chooser.choose(task, "runtime", 4)
    table = json.loads(model.seen[0])["settings"]
    assert chosen["origin"] == "language model" and chosen["execution"] == table[1]["execution"]
    assert chosen["predictedSeconds"] <= 1.6 * plain["predictedSeconds"]
    assert chooser.choose(task, "runtime", 4)["execution"] == plain["execution"]
    short = OptimizationAgent(agent.configuration, payback=1e9, model=Script())      # a short run is not worth a question
    assert short.choose(task, "runtime", 4) == plain
