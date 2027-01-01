"""The Planner: it pursues a goal over several experiments. After each one it observes the outcome, decides what to do next, and
acts, until the goal is reached, a person is needed, or the steps are used up.

A language model, if there is one, takes the decisions; else a few rules do. Both have the same few actions, and neither can
skip a limit, the independent check, or an approval. A threshold that the user gave defines the result, so that it is only
changed after a person has agreed, whatever the autonomy.
"""

import json
from dataclasses import dataclass, field

from atfpm.agent.reporting import checkNumbers
from atfpm.agent.schema import COOCCURRENCE, REQUIRED, WHOLE
from atfpm.agent.state import Ledger

ACTIONS = ("finish", "searchThreshold", "changeThresholds", "askUser")
SYSTEM = """You are the planner of fuzzy pattern-mining experiments. You get the goal of the user and what was tried, with the \
outcome of every experiment, and decide the next action:
"finish" if the goal is reached or cannot be reached; "searchThreshold" to look for a minSup that gives minPatterns to \
maxPatterns patterns; "changeThresholds" to run again with the changed "parameters"; "askUser" if only the user can decide.
A changed threshold changes the meaning of the result, so change as little as possible, and never repeat an experiment. \
Fewer patterns need a higher minSup. An int is an absolute amount and a float a proportion. Give a short reason; use only numbers \
that you were given or that are part of your action."""


def decisionSchema() -> dict:
    """The JSON Schema of a decision."""
    optional = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    names = sorted({*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"})
    properties = {"action": {"type": "string", "enum": list(ACTIONS)}, "reason": {"type": "string"},
                  "minPatterns": optional, "maxPatterns": optional, "parameters": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["name", "value"],
                      "properties": {"name": {"type": "string", "enum": names}, "value": {"type": "number"}}}}}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


@dataclass
class Decision:
    """The next action, its reason, and who decided."""

    action: str
    reason: str
    parameters: dict = field(default_factory=dict)
    targetPatterns: tuple | None = None
    by: str = "rules"


@dataclass
class Pursuit:
    """``steps`` holds (result, decision) pairs in their order. ``state`` is REACHED, STOPPED or REQUIRES_USER_INPUT."""

    goal: str
    steps: list = field(default_factory=list)
    state: str = ""
    reason: str = ""

    @property
    def result(self):
        """The last completed experiment, or the last one if none was completed."""
        results = [result for result, _ in self.steps]
        return next((r for r in reversed(results) if r.state == "COMPLETED"), results[-1] if results else None)

    def summary(self) -> str:
        """What was tried, what came out, and why the next step was taken."""
        lines = [f"Goal: {self.goal}", f"{self.state}: {self.reason}"]
        for number, (result, decision) in enumerate(self.steps, 1):
            outcome = f"{result.run['patterns']} patterns" if result.run and result.run["status"] == "ok" else result.reason
            task = f"{result.specification['family']} {result.specification['parameters']}" if result.specification else "no task"
            lines.append(f"{number}. {task}: {result.state}, {outcome} -> {decision.action} ({decision.by}): {decision.reason}")
        return "\n".join(lines)


def observe(result) -> dict:
    """The outcome of an experiment as aggregates: no rows, labels or patterns."""
    run = result.run or {}
    return {"state": result.state, "reason": result.reason, "task": result.specification,
            "status": run.get("status"), "patterns": run.get("patterns"), "seconds": run.get("seconds"),
            "patternsByLength": run.get("lengths"), "validation": (result.validation or {}).get("status"),
            "thresholdSearch": (result.advice or {}).get("trail")}


class Planner:
    """Decides the next action from the outcomes so far."""

    def __init__(self, model=None, targetPatterns=(100, 10_000)):
        self.model, self.targetPatterns = model, tuple(targetPatterns)

    def decide(self, goal: str, results: list) -> Decision:
        """The decision of the language model if it gives a valid one, else that of the rules."""
        last = results[-1]
        if last.state in ("CANCELLED", "REQUIRES_USER_INPUT"):           # a person has spoken, or must
            return Decision("askUser", last.reason)
        if last.state == "VALIDATION_FAILED":
            return Decision("askUser", "the independent check refuted the result; do not use it")
        if self.model is None or not last.specification:
            return self.rules(last)
        seen = {"goal": goal, "experiments": [observe(result) for result in results]}
        try:
            answer = self.model.structured([{"role": "user", "content": json.dumps(seen)}], decisionSchema(), system=SYSTEM)
            return self._checked(answer, json.dumps(seen))
        except Exception as error:                   # noqa: BLE001 - the pursuit must not depend on a model
            found = self.rules(last)
            found.reason += f" (the language model gave no valid decision: {type(error).__name__})"
            return found

    @staticmethod
    def _checked(answer: dict, facts: str) -> Decision:
        action, target = answer["action"], None
        parameters = {p["name"]: int(p["value"]) if p["name"] in WHOLE or p["value"] > 1 else float(p["value"])
                      for p in answer["parameters"]}
        if action == "searchThreshold":
            target = answer["minPatterns"], answer["maxPatterns"]
            if None in target or not 1 <= target[0] <= target[1]:
                raise ValueError("a search needs a range of numbers of patterns")
        if action == "changeThresholds" and not parameters:
            raise ValueError("no threshold was changed")
        reason = " ".join(answer["reason"].split())[:400]
        if checkNumbers(reason, facts + json.dumps(answer | {"reason": ""})):
            reason = "(its reason was left out, since it contained numbers that were not computed)"
        return Decision(action, reason, parameters if action == "changeThresholds" else {}, target, "language model")

    def rules(self, last) -> Decision:
        """What to do without a language model."""
        run, family = last.run or {}, (last.specification or {}).get("family")
        if last.state == "COMPLETED" and run["patterns"]:
            return Decision("finish", f"{run['patterns']} patterns were found"
                            + (", and the independent check found no error" if last.validation else ""))
        why = {"ok": "no pattern reaches the thresholds", "timeout": "the thresholds need more time than allowed",
               "memory": "the thresholds need more memory than allowed", "patterns": "the thresholds let through too many patterns"}
        if last.specification and run.get("status") in why and not last.advice:
            if family == "coverage":
                return Decision("askUser", f"{why[run['status']]}; for coverage patterns only you can choose others")
            return Decision("searchThreshold", why[run["status"]], targetPatterns=self.targetPatterns)
        return Decision("askUser", last.reason or "the same search would give the same result")


def pursue(agent, database, goal: str, *, maxSteps: int = 5, **options) -> Pursuit:
    """See :meth:`atfpm.agent.AtfpmAgent.pursue`."""
    if not isinstance(maxSteps, int) or maxSteps < 1:
        raise ValueError(f"maxSteps={maxSteps!r} must be an int of at least 1")
    planner = Planner(agent.model, options.get("targetPatterns") or agent.policy.targetPatterns)
    pursuit, results, tried = Pursuit(goal), [], set()
    result = agent.run(database, goal, **options)
    fixed = {name: value for name, value in options.items() if name not in ("family", "parameters", "targetPatterns")}
    while True:
        results.append(result)
        if result.specification:
            tried.add(json.dumps(result.specification, sort_keys=True))
        decision = planner.decide(goal, results)
        pursuit.steps.append((result, decision))
        ledger = Ledger(result.folder / "ledger.jsonl")
        ledger.record("planner", "decide", {"goal": goal, "step": len(results), "by": decision.by}, {
            "action": decision.action, "reason": decision.reason, "parameters": decision.parameters,
            "targetPatterns": decision.targetPatterns})
        if decision.action == "finish":
            reached = result.state == "COMPLETED"
            pursuit.state, pursuit.reason = "REACHED" if reached else "STOPPED", decision.reason
            return pursuit
        if decision.action == "askUser":
            pursuit.state, pursuit.reason = "REQUIRES_USER_INPUT", decision.reason
            return pursuit
        if len(results) == maxSteps:
            pursuit.state, pursuit.reason = "STOPPED", f"the goal was not reached in {maxSteps} steps"
            return pursuit
        spec = result.specification
        parameters = {k: v for k, v in (spec["parameters"] | decision.parameters).items()
                      if k != "minSup" or decision.action != "searchThreshold"}
        if json.dumps({"family": spec["family"], "parameters": parameters}, sort_keys=True) in tried:
            pursuit.state, pursuit.reason = "STOPPED", "the next step would repeat an experiment"
            return pursuit
        change = (f"look for a minSup that gives {decision.targetPatterns[0]} to {decision.targetPatterns[1]} patterns instead of "
                  f"minSup={spec['parameters'].get('minSup')}" if decision.targetPatterns else
                  "change " + ", ".join(f"{k} from {spec['parameters'].get(k)} to {v}" for k, v in decision.parameters.items()))
        advised = result.advice is not None and (decision.targetPatterns or set(decision.parameters) == {"minSup"})
        answer = True if advised else agent.approve({
            "kind": "revise", "summary": f"After step {len(results)}: {decision.reason}. Proposal: {change}. This changes which "
            "patterns are found.", "details": {"parameters": parameters, "targetPatterns": decision.targetPatterns}})
        ledger.record("policy" if advised else "user", "approval", {"kind": "revise", "change": change}, {"approved": bool(answer)})
        if not answer:
            pursuit.state, pursuit.reason = "REQUIRES_USER_INPUT", f"not approved: {change}"
            return pursuit
        result = agent.run(database, family=spec["family"], parameters=parameters, targetPatterns=decision.targetPatterns, **fixed)
