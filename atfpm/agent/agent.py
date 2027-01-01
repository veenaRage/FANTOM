"""The orchestrator: it calls the agents in a fixed order, asks for approval, and records every step."""

import getpass
import math
import os
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from atfpm import asking
from atfpm.agent import features as meta
from atfpm.agent import reporting, validation
from atfpm.agent.agents import (ConfigurationAgent, DatasetAgent, LearningAgent, MonitoringAgent, OptimizationAgent,
                                 RequirementAgent, Specification, taskId)
from atfpm.agent.execution import ExecutionError, Session
from atfpm.agent.experience import Experience, home
from atfpm.agent.schema import canonical, taskProblems, toExecution
from atfpm.agent.state import Memory
from atfpm.agent.transfer import AttributeProfile, PartitionTransfer, reference, searchThreshold
from atfpm.data.database import FuzzyDatabase
from atfpm.data.neighbours import Neighbours
from atfpm.engine.execution import describeOptional, optionalFeatures
from atfpm.fuzzify import Partition, fuzzifyTable

AUTONOMY = ("manual", "semi", "full")


@dataclass
class Policy:
    """What the agents may do without asking.

    autonomy : ``semi`` (default) asks before the full run, ``full`` starts runs within the limits by itself, and
        ``manual`` also asks before the trial runs. Membership functions that the user did not give define the
        meaning of the result; they are asked for except in ``full``, where the report marks them as not approved.
    maxSeconds, maxMemoryMB, maxPatterns : limits of the full run; None sets no limit.
    trialSeconds, trialRows : limits of a trial run, which looks for a threshold or an execution setting.
    maxTrials : the largest number of trial runs for the threshold, and half of it for the execution setting.
    maxWorkers : threads; by default the CPUs that other programs leave free.
    targetPatterns : the number of patterns that is aimed at if no minSup is given.
    validate, validateSeconds : check the result independently of the engine.
    allowRemote : a remote language model may receive the request and aggregates (never rows).
    """

    autonomy: str = "semi"
    maxSeconds: float | None = 300
    maxMemoryMB: float | None = 4096
    maxPatterns: int | None = 5_000_000
    trialSeconds: float = 10
    trialRows: int = 5000
    maxTrials: int = 12
    maxWorkers: int | None = None
    targetPatterns: tuple[int, int] = (100, 10_000)
    validate: bool = True
    validateSeconds: float | None = 60
    allowRemote: bool = False

    def __post_init__(self):
        if self.autonomy not in AUTONOMY:
            raise ValueError(f"autonomy={self.autonomy!r} must be one of {', '.join(AUTONOMY)}")
        for name in ("maxSeconds", "maxMemoryMB", "maxPatterns", "trialSeconds", "trialRows", "maxTrials", "maxWorkers",
                     "validateSeconds"):
            value = getattr(self, name)
            if value is None and name not in ("trialSeconds", "trialRows", "maxTrials"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{name}={value!r} must be a number greater than 0")
        low, high = self.targetPatterns
        if not 1 <= low <= high:
            raise ValueError(f"targetPatterns={self.targetPatterns} must be (low, high) with 1 <= low <= high")


def currentUser() -> str:
    """``$ATFPM_USER``, or the login name."""
    try:
        return os.environ.get("ATFPM_USER") or getpass.getuser()
    except (OSError, KeyError):                      # e.g. in a container without users
        return "unknown"


def terminalApproval(question: dict) -> bool:
    """Ask in the terminal; if nobody can answer, the answer is no."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print("\n" + question["summary"])
    if question["kind"] == "run":
        answer = input("Approve? [y/N, or another number of threads] ").strip().lower()
        if answer.isdecimal() and int(answer):
            return {"execution": {"workers": int(answer)}}
        return answer in ("y", "yes")
    return input("Approve? [y/N] ").strip().lower() in ("y", "yes")


@dataclass
class Result:
    """``state`` is COMPLETED, RECOMMENDED, REQUIRES_USER_INPUT, CANCELLED, VALIDATION_FAILED or FAILED, and ``reason``
    says why it is not COMPLETED."""

    id: str
    folder: Path
    state: str = ""
    reason: str = ""
    specification: dict | None = None
    partitions: dict = field(default_factory=dict)   # attribute -> (Partition, reason)
    advice: dict | None = None                       # how minSup was found, if it was not given
    recommendation: dict | None = None               # the execution setting, its origin and the reason
    run: dict | None = None
    validation: dict | None = None
    optional: dict = field(default_factory=dict)     # which optional features were on
    explanation: str = ""
    explanationNote: str = ""
    report: Path | None = None

    def patterns(self) -> dict[tuple[str, ...], dict]:
        """The patterns of the full run with their measures; empty if there was none."""
        path = self.folder / "patterns.jsonl"
        return validation.readPatterns(path) if self.run and path.exists() else {}

    def summary(self) -> str:
        """A few lines on the task, the plan, the result and its validation."""
        lines = [f"Experiment {self.id}: {self.state}" + (f" ({self.reason})" if self.reason else "")]
        if self.specification:
            lines.append(f"Task: {self.specification['family']} patterns with {self.specification['parameters']}")
        if self.advice:
            lines.append(f"minSup was advised after {len(self.advice['trail'])} trial runs; the start was {self.advice['reason']}")
        if self.recommendation:
            lines.append(f"Execution ({self.recommendation['origin']}): {self.recommendation['reason']}")
        if self.optional:
            lines.append(f"Optional features {describeOptional(self.optional)}")
        if self.run and self.run["status"] == "ok":
            lines.append(f"Patterns: {self.run['patterns']} in {self.run['seconds']:.3f} s, peak memory "
                         f"{self.run['peakMemoryMB']} MB"
                         + ("" if self.run.get("energyJoule") is None else f", energy {self.run['energyJoule']:.3g} J"))
            lines.append("Validation: " + ("disabled" if self.validation is None else
                                           f"{self.validation['status']}, certificate {self.validation['certificate']}"))
        if self.report:
            lines.append(f"Report: {self.report}")
        return "\n".join(lines)


class _Stop(Exception):
    def __init__(self, state, reason):
        super().__init__(reason)
        self.state = state


class AtfpmAgent:
    """
    model : optional language model (see :mod:`atfpm.agent.providers`).
    policy : what may happen without approval.
    approve : ``approve({"kind", "summary", "details"})`` returns True or False; for membership functions
        (kind ``partition``) it may also return a corrected :class:`Partition`. By default the terminal is asked.
        For the run (kind ``run``) it may also return ``{"execution": {"workers": 4}}`` to replace settings.
    user : the name that is stored with the runs, only on this computer; by default ``$ATFPM_USER`` or the login name.
    folder : where the experiments, the experience and the knowledge are kept; by default ``~/.cache/atfpm``.
    """

    def __init__(self, model=None, policy: Policy | None = None, approve: Callable | None = None, folder=None, user: str | None = None):
        root = Path(folder) if folder else home()
        self.model, self.policy, self.approve = model, policy or Policy(), approve or terminalApproval
        self.memory = Memory(root / "experiments")
        self.experience = Experience(root / "experience.sqlite")
        self.knowledge = PartitionTransfer(root / "partitions.json")
        if model is not None and getattr(model, "remote", True) and not self.policy.allowRemote:
            raise PermissionError(f"the model {model.name} is remote: requests and aggregates of the data (never rows) "
                                  "would leave this computer; allow it with Policy(allowRemote=True)")
        self.dataset = DatasetAgent(self.knowledge, model)
        self.requirement = RequirementAgent(model)
        self.configuration = ConfigurationAgent(self.experience)
        self.optimization = OptimizationAgent(self.configuration, model=model)
        self.monitoring = MonitoringAgent()
        self.learning = LearningAgent(self.experience, self.knowledge, user or currentUser())

    # -- the interface -------------------------------------------------------------------------------------------------
    def mine(self, database, minSup=None, family: str | None = None, **more) -> Result:
        """The short form: ``agent.mine("data.txt", 0.05, maxPer=100, maxRuntime=60)``."""
        names = ("request", "partitions", "units", "groups", "stamps", "sep", "neighbours", "targetPatterns", "objective",
                 "maxRuntime", "maxMemory")
        options = {name: more.pop(name) for name in names if name in more}
        parameters = {name: value for name, value in (more | {"minSup": minSup}).items() if value is not None}
        return self.run(database, family=family, parameters=parameters, **options)

    def recommend(self, database, **options) -> Result:
        """Everything but the full run: the thresholds, the execution setting and the expected runtime."""
        return self.run(database, _recommendOnly=True, **options)

    def pursue(self, database, goal: str, *, maxSteps: int = 5, **options):
        """Pursue a goal over up to ``maxSteps`` experiments: observe each outcome, decide, and act again if the goal was not
        reached, e.g. because the thresholds gave no patterns or needed too much time. The language model decides, if there is
        one, else rules. Thresholds that you gave are only changed after your approval (kind ``revise``), whatever the
        autonomy. ``options`` are those of :meth:`run`. Returns a :class:`atfpm.agent.pursue.Pursuit`."""
        from atfpm.agent.pursue import pursue
        return pursue(self, database, goal, maxSteps=maxSteps, **options)

    def run(self, database=None, request: str | None = None, *, family: str | None = None, parameters: dict | None = None,
            neighbours=None, targetPatterns: tuple[int, int] | None = None, objective: str | None = None,
            maxRuntime: float | None = None, maxMemory: float | None = None, partitions: Mapping | None = None,
            units: Mapping | str | None = None, groups: Mapping | None = None, stamps=None, sep: str = "\t",
            _recommendOnly: bool = False) -> Result:
        """Run an experiment. An error ends the experiment, and the result gives the reason.

        Parameters
        ----------
        database : FuzzyDatabase, path of a fuzzy database, or a table of numbers (data frame or mapping of columns)
        request : the task in words; what the other arguments state takes precedence over it.
        family, parameters : the task, e.g. ``"periodic", {"minSup": 0.05, "maxPer": 100}``. Without minSup, one is
            advised that gives ``targetPatterns``.
        neighbours : :class:`Neighbours`, a file of them, or a distance in kilometres for items named ``Point(lon lat)``.
        objective : runtime (default), memory or balanced.
        maxRuntime, maxMemory : seconds and MB; they replace the limits of the policy.
        partitions, units, groups, stamps : for a table: the :class:`Partition` of an attribute (or group), its unit,
            the group whose attributes share a partition (such as all sensors of one quantity), and the timestamps.
        """
        experiment = self.memory.new(request or f"{family or 'frequent'} patterns with {parameters or {}}")
        result = Result(experiment.id, experiment.folder)
        log = experiment.ledger.record
        try:
            log("user", "request", {"request": request, "family": family, "parameters": parameters,
                                    "policy": asdict(self.policy)})
            given = {"family": family, "parameters": parameters or {}, "targetPatterns": targetPatterns,
                     "objective": objective, "maxRuntime": maxRuntime, "maxMemory": maxMemory}
            self._run(experiment, result, database, request, given, neighbours, partitions, units, groups, stamps, sep,
                      _recommendOnly)
        except _Stop as stop:
            result.state, result.reason = stop.state, str(stop)
        except KeyboardInterrupt:
            log("orchestrator", "interrupted")
            experiment.move("CANCELLED", "interrupted")
            raise
        except Exception as error:                   # noqa: BLE001 - every error ends the experiment with its reason
            result.state, result.reason = "FAILED", f"{type(error).__name__}: {error}"
        log("orchestrator", "end", {"state": result.state}, {"reason": result.reason})
        experiment.move(result.state, result.reason)
        self._share()
        return result

    def _share(self):
        """Exchange runs with the server, if there is one; see :mod:`atfpm.agent.client`."""
        from atfpm.agent.client import Client        # here, so that the client can also run as a program
        try:
            client = Client(self.experience.path.parent, timeout=10)
        except (OSError, ValueError):                # e.g. the settings belong to another user of a common folder
            return
        if client.afterExperiment():
            self.configuration.refresh()
        asking.done()

    # -- the steps -------------------------------------------------------------------------------------------------------
    def _gate(self, experiment, kind, summary, details, automatic=False):
        """Ask the user; ``automatic`` steps are only recorded in full autonomy."""
        entry = experiment.ledger.record("orchestrator", "approvalRequest", {"kind": kind, "summary": summary})
        if self.policy.autonomy == "full" or automatic and self.policy.autonomy == "semi":
            experiment.ledger.record("policy", "approval", {"request": entry}, {"approved": "by the policy"})
            return True
        answer = self.approve({"kind": kind, "summary": summary, "details": details})
        experiment.ledger.record("user", "approval", {"request": entry}, {"approved": answer})
        return answer

    def _load(self, experiment, result, entries, data, partitions, units, groups, stamps, sep) -> FuzzyDatabase:
        if isinstance(data, FuzzyDatabase):
            return data
        if isinstance(data, (str, os.PathLike)):
            return FuzzyDatabase.fromFile(data, sep)
        if not hasattr(data, "keys"):
            raise TypeError("the database must be a FuzzyDatabase, a path, or a table of numbers")
        columns = {str(name): np.asarray(data[name], float) for name in data.keys()}
        group = {name: str((groups or {}).get(name, name)) for name in columns}
        partitions, chosen, learned = dict(partitions or {}), {}, []
        for name in dict.fromkeys(group.values()):
            members = [column for column in columns if group[column] == name]
            unit = units if isinstance(units, str) else (units or {}).get(name, (units or {}).get(members[0], ""))
            attribute = AttributeProfile.of(name, np.concatenate([columns[m] for m in members]), unit)
            if name in partitions:
                chosen[name] = partitions[name], "given by the user"
                learned.append((attribute, partitions[name]))
                continue
            partition, origin, reason = self.dataset.proposePartition(attribute)
            text = ", ".join(f"{t}" for t in partition.terms)
            answer = self._gate(experiment, "partition", f"Membership functions of {name}: {text}, with boundaries at "
                                f"{', '.join(f'{b:.4g}' for b in partition.bounds)} {unit} and half-widths of "
                                f"{', '.join(f'{w:.4g}' for w in partition.widths)}; {reason}.",
                                {"name": name, "partition": partition, "origin": origin})
            if isinstance(answer, Partition):
                partition, reason = answer, "corrected by the user"
            elif not answer:
                raise _Stop("CANCELLED", f"the membership functions of {name} were not approved")
            if self.policy.autonomy == "full":
                reason += "; NOT approved by a person"
            else:                                    # only what a person approved becomes knowledge
                learned.append((attribute, partition))
            chosen[name] = partition, reason
        for attribute, partition in learned:
            self.knowledge.learn(attribute, partition)
        result.partitions = chosen
        entries["partitions"] = experiment.ledger.record("dataset", "fuzzify", {"columns": len(columns)}, {
            name: {"partition": asdict(p), "reason": reason} for name, (p, reason) in chosen.items()})
        return fuzzifyTable(columns, {column: chosen[group[column]][0] for column in columns}, stamps)

    def _specify(self, experiment, request, given, description) -> Specification:
        found, origin = Specification(), "arguments"
        if request:
            last = self.memory.recall()
            last = last.get("specification") if last else None
            found, origin = self.requirement.read(request, description, last)
            if found.previous:
                if last is None:
                    raise _Stop("REQUIRES_USER_INPUT", "the request refers to an earlier experiment, but there is none")
                kept = {k: v for k, v in last["parameters"].items() if k != "minSup" or not found.targetPatterns}
                found.family, found.parameters = last["family"], kept | found.parameters
        found.parameters |= {k: v for k, v in given["parameters"].items() if v is not None}
        for name in ("family", "targetPatterns", "objective", "maxRuntime", "maxMemory"):
            if given[name] is not None:
                setattr(found, name, given[name])
        if given["family"] is None and not request:
            p = found.parameters                      # the constraints say which family is meant
            found.family = ("coverage" if "minRF" in p else "partiallyPeriodic" if "maxIAT" in p else
                            "periodic" if "maxPer" in p else "correlated" if "minAllConf" in p else "frequent")
        experiment.ledger.record("requirement", "specification", {"origin": origin}, asdict(found))
        return found

    def _run(self, experiment, result, data, request, given, neighbours, partitions, units, groups, stamps, sep, only):
        policy, log, entries = self.policy, experiment.ledger.record, {}
        if data is None:
            raise _Stop("REQUIRES_USER_INPUT", "no database was given")
        database = self._load(experiment, result, entries, data, partitions, units, groups, stamps, sep)
        if not len(database.labels):
            raise _Stop("REQUIRES_USER_INPUT", "the database is empty")
        if neighbours is not None and not isinstance(neighbours, Neighbours):
            neighbours = (Neighbours.fromCoordinates(database.itemNames, neighbours) if isinstance(neighbours, (int, float))
                          else Neighbours.fromFile(neighbours, sep))
        description = self.dataset.describe(database)
        entries["profile"] = log("dataset", "profile", None, description)
        experiment.move("PROFILED")

        spec = self._specify(experiment, request, given, description)
        if neighbours is not None and spec.family in ("frequent", "periodic"):
            spec.family = {"frequent": "georeferenced", "periodic": "georeferencedPeriodic"}[spec.family]
        parameters = spec.parameters
        if not request:                              # only now is the family known
            experiment.objective = f"{spec.family} patterns with {parameters}"
            experiment.save()
        missing, problems = taskProblems(spec.family, parameters | ({} if neighbours is None else {"neighbours": True}),
                                         database)
        if problems:
            raise _Stop("REQUIRES_USER_INPUT", "; ".join(problems))
        advise = "minSup" in missing
        if spec.targetPatterns and "minSup" in parameters:
            raise _Stop("REQUIRES_USER_INPUT", "minSup and a number of patterns exclude each other; give one of them")
        if others := [name for name in missing if name != "minSup"]:
            raise _Stop("REQUIRES_USER_INPUT", f"{spec.family} patterns need {', '.join(others)}, which only you can choose")
        limits = {"timeout": spec.maxRuntime or policy.maxSeconds, "memoryMB": spec.maxMemory or policy.maxMemoryMB,
                  "maxPatterns": policy.maxPatterns}
        workers = policy.maxWorkers or meta.freeCpus()

        with tempfile.TemporaryDirectory(prefix="atfpm-") as folder:
            path = os.path.join(folder, "database.npz")
            database.saveBinary(path)
            with Session(path, neighbours) as session:
                trialLimits = limits | {"timeout": min(policy.trialSeconds, limits["timeout"] or math.inf)}
                if advise:
                    result.advice = self._advise(experiment, session, database, spec, neighbours, trialLimits)
                    entries["advice"] = log("configuration", "threshold", None, result.advice)
                    parameters["minSup"] = result.advice["minSup"]
                result.specification = {"family": spec.family, "parameters": dict(parameters)}
                experiment.save(specification=result.specification)
                task = taskId(database, spec.family, parameters, neighbours)
                found = meta.features(database, spec.family, parameters, neighbours)
                plan = self._plan(experiment, folder, database, spec, parameters, neighbours, found, task, workers,
                                  trialLimits)
                result.recommendation = plan
                entries["plan"] = log("optimization", "choose", {"task": task, "features": found}, plan)
                experiment.move("PLANNED")
                if only:
                    result.state = "RECOMMENDED"
                    return
                summary = (f"Mine {spec.family} patterns with {parameters} in {len(database)} rows and {len(database.names)} "
                           f"labels, with {plan['execution']['workers']} thread(s) ({plan['origin']})"
                           + (f"; expected runtime about {plan['predictedSeconds']:.2g} s" if plan["predictedSeconds"] else "")
                           + f"; limits: {limits['timeout']} s, {limits['memoryMB']} MB.")
                experiment.move("AWAITING_APPROVAL")
                summary += "\nOptional features " + describeOptional(self._optional(spec, parameters, plan["execution"])) + "."
                answer = self._gate(experiment, "run", summary, {"parameters": parameters, "plan": plan})
                facts = {"limits": limits, "accepted": None if self.policy.autonomy == "full" else answer is True,
                         "chosenBy": dict.fromkeys(parameters, "user") | ({"minSup": "agent"} if advise else {}) | {
                             "execution": "agent"},
                         "recommended": {"parameters": {"minSup": parameters["minSup"]} if advise else {},
                                         "execution": plan["execution"], "origin": plan["origin"]}}
                if isinstance(answer, dict):
                    plan = result.recommendation = self._replace(plan, answer["execution"])
                    if plan["origin"] == "user":
                        facts["chosenBy"]["execution"] = "user"
                    else:                            # the answer agrees with the plan
                        facts["accepted"] = True
                    entries["plan"] = log("user", "replace", {"plan": entries["plan"]}, plan)
                elif not answer:
                    self.learning.record(task, self._source(database), spec.family, parameters, found, plan["execution"],
                                         {"status": "declined"}, **facts)
                    raise _Stop("CANCELLED", "the plan was not approved")
                experiment.move("EXECUTING")
                self._execute(experiment, session, path, neighbours, spec, parameters, plan, limits, task,
                              self._source(database), found, result, entries, facts)
        self._check(experiment, result, database, spec, parameters, neighbours, description, entries)

    def _advise(self, experiment, session, database, spec, neighbours, limits) -> dict:
        """Find a minSup by transfer and trial runs on the whole database."""
        target = tuple(spec.targetPatterns or self.policy.targetPatterns)
        if not self._gate(experiment, "trials", f"Up to {self.policy.maxTrials} trial runs of at most {limits['timeout']} s "
                          f"to find a minSup that gives {target[0]} to {target[1]} patterns.", {}, automatic=True):
            raise _Stop("CANCELLED", "the trial runs were not approved")
        grid, curve, reason = self.configuration.curve(database, spec.family, spec.parameters, neighbours)

        def measure(value):
            parameters = spec.parameters | {"minSup": int(value)}
            run = session.run(spec.family, parameters, reference(), **limits | {"maxPatterns": max(1000, 20 * target[1])})
            experiment.ledger.record("execution", "trial", {"minSup": int(value)}, run)
            if run["status"] == "error":
                raise RuntimeError(run["message"])
            self.learning.record(taskId(database, spec.family, parameters, neighbours), self._source(database),
                                 spec.family, parameters, meta.features(database, spec.family, parameters, neighbours),
                                 reference(), run, limits=limits,
                                 chosenBy=dict.fromkeys(parameters, "user") | {"minSup": "experiment", "execution": "experiment"})
            return run["patterns"] if run["status"] == "ok" else None

        support = np.bincount(database.labels, database.degrees, len(database.names)) / 10**9
        value, trail = searchThreshold(measure, 1, max(1, int(support.max())), target, grid, curve, self.policy.maxTrials)
        trail = [{"minSup": int(v), "patterns": n} for v, n in trail]
        self.configuration.refresh()
        if value is None:
            raise _Stop("REQUIRES_USER_INPUT", f"no minSup with {target[0]} to {target[1]} patterns was found; tried {trail}")
        return {"minSup": int(value), "target": target, "trail": trail, "reason": reason if curve is not None else f"not transferred, since {reason}"}

    @staticmethod
    def _source(database) -> str:
        return "user-" + taskId(database, "", {})

    def _plan(self, experiment, folder, database, spec, parameters, neighbours, found, task, workers, limits) -> dict:
        declined = self.configuration.declined(self._source(database), self.learning.user)
        if best := self.configuration.remembered(task, workers, declined):
            return {"execution": best["execution"], "origin": "memory", "trials": [], "predictedSeconds": best["seconds"],
                    "reason": "the fastest setting of earlier runs of this very task"}
        if spec.family == "coverage" and not self.configuration.execution.knows(found):
            choice = next((x for x in reversed([reference(), *(canonical(reference() | {"workers": n, "chunksPerWorker": 32})
                                                              for n in range(2, workers + 1))]) if x not in declined), reference())
            return {"execution": choice, "origin": "default", "trials": [], "predictedSeconds": None,
                    "reason": "there are too few runs with coverage patterns to learn from; all free threads are used"}
        part, scaled = meta.sampleRows(database, parameters, self.policy.trialRows)
        sessions = []

        def trial(setting):
            if not sessions:
                path = os.path.join(folder, "sample.npz")
                part.saveBinary(path)
                sessions.append(Session(path, neighbours))
            run = sessions[0].run(spec.family, scaled, setting, **limits)
            experiment.ledger.record("execution", "trial", {"execution": setting, "rows": len(part)}, run)
            if run["status"] != "error":
                self.learning.record(taskId(part, spec.family, scaled, neighbours), self._source(database),
                                     spec.family, scaled, meta.features(part, spec.family, scaled, neighbours), setting, run,
                                     limits=limits, chosenBy=dict.fromkeys(scaled, "user") | {"execution": "experiment"})
            return run if run["status"] == "ok" else None

        allowed = self.policy.autonomy != "manual" or self._gate(
            experiment, "trials", f"Trial runs on {len(part)} rows to choose the execution setting.", {})
        try:
            return self.optimization.choose(found, spec.objective, workers, trial if allowed else None,
                                            self.policy.maxTrials // 2, family=spec.family, without=declined)
        finally:
            for session in sessions:
                session.close()

    def _execute(self, experiment, session, path, neighbours, spec, parameters, plan, limits, task, source, found, result,
                 entries, facts):
        execution, own = plan["execution"], None
        try:
            for attempt in range(1, 4):
                try:
                    run = (own or session).run(spec.family, parameters, execution, output=experiment.folder / "patterns.jsonl",
                                               **limits)
                except (ExecutionError, OSError) as error:
                    run = {"status": "error", "message": f"the process ended without a result: {error}"}
                    if own:
                        own.close()
                    own = Session(path, neighbours)
                entries["run"] = experiment.ledger.record("execution", "run", {
                    "family": spec.family, "parameters": parameters, "execution": execution, **limits}, run)
                entries["_number"] = self.learning.record(task, source, spec.family, parameters, found, execution, run, **facts)
                verdict = self.monitoring.judge(run, execution, attempt)
                experiment.ledger.record("monitoring", "judge", {"run": entries["run"]}, verdict)
                if verdict["action"] != "retry":
                    break
                execution = verdict["execution"]
                facts = facts | {"chosenBy": facts["chosenBy"] | {"execution": "agent"}}
        finally:
            if own:
                own.close()
        self.configuration.refresh()
        result.run, result.optional = run, self._optional(spec, parameters, execution)
        if run["status"] != "ok":
            raise _Stop("FAILED", f"{run['message']}; {verdict['why']}")

    @staticmethod
    def _optional(spec, parameters, execution) -> dict[str, bool]:
        return optionalFeatures(parameters | ({"neighbours": True} if spec.family.startswith("georef") else {}), execution)

    @staticmethod
    def _replace(plan, wanted) -> dict:
        """The plan with the settings that the user wants instead."""
        if unknown := wanted.keys() - plan["execution"].keys():
            raise ValueError(f"unknown execution settings: {', '.join(sorted(unknown))}")
        defaults = reference() | {"chunksPerWorker": 32}
        full = {name: defaults[name] if value is None else value for name, value in (plan["execution"] | wanted).items()}
        execution = canonical(toExecution(full))
        return plan if execution == plan["execution"] else plan | {
            "execution": execution, "origin": "user", "reason": "chosen by the user", "predictedSeconds": None}

    def _check(self, experiment, result, database, spec, parameters, neighbours, description, entries):
        rows, patterns = len(database), result.patterns()
        if len(patterns) != result.run["patterns"]:
            raise RuntimeError(f"{len(patterns)} patterns were stored, but {result.run['patterns']} were found")
        if self.policy.validate:
            experiment.move("VALIDATING")
            result.validation = validation.validate(database, spec.family, parameters, patterns, neighbours,
                                                    self.policy.validateSeconds)
            if entries.get("_number"):
                self.experience.judge(entries["_number"], result.validation["status"])
                self.configuration.refresh()
            entries["validation"] = experiment.ledger.record("validation", "validate", None, result.validation)
        measure = "coverage" if spec.family == "coverage" else "support"
        size = min(2, max(map(len, patterns), default=1))
        top = sorted((x for x in patterns.items() if len(x[0]) >= size), key=lambda x: (-x[1][measure], x[0]))[:5]
        failed = result.validation is not None and result.validation["status"] == "failed"
        result.explanation, result.explanationNote = reporting.explain(top, rows, None if failed else self.model)
        result.report = reporting.write(experiment, result, description, entries, self.model)
        result.state = "VALIDATION_FAILED" if failed else "COMPLETED"
        if failed:
            result.reason = "the independent check refuted the result; do not use it"

    # -- learning mode -----------------------------------------------------------------------------------------------------
    def learn(self, database, parameters: dict, family: str = "frequent", *, neighbours=None, runs: int = 12,
              seed: int = 0, sep: str = "\t", settings: list[dict] | None = None) -> dict:
        """The learning mode: run a task with the default and with ``runs`` random settings to enlarge the experience.

        ``settings`` replaces the random ones. Every setting must give the same patterns; a difference is an error
        of the engine and raises."""
        import random
        database = database if isinstance(database, FuzzyDatabase) else FuzzyDatabase.fromFile(database, sep)
        missing, problems = taskProblems(family, parameters | ({} if neighbours is None else {"neighbours": True}), database)
        if missing or problems:
            raise ValueError("; ".join([*problems, *(f"{name} is missing" for name in missing)]))
        options = self.configuration.settings(self.policy.maxWorkers or meta.freeCpus(), family)
        if settings is not None:
            options, runs = [x for x in map(canonical, settings) if x != reference()], len(settings)
        chosen = [reference(), *random.Random(seed).sample(options, min(runs, len(options)))]
        limits = {"timeout": self.policy.maxSeconds, "memoryMB": self.policy.maxMemoryMB, "maxPatterns": self.policy.maxPatterns}
        task, found = taskId(database, family, parameters, neighbours), meta.features(database, family, parameters, neighbours)
        results = []
        with tempfile.TemporaryDirectory(prefix="atfpm-") as folder:
            path = os.path.join(folder, "database.npz")
            database.saveBinary(path)
            with Session(path, neighbours) as session:
                for setting in chosen:
                    run = session.run(family, parameters, setting, self.policy.maxSeconds, self.policy.maxMemoryMB,
                                      maxPatterns=self.policy.maxPatterns)
                    self.learning.record(task, self._source(database), family, parameters, found, setting, run,
                                         limits=limits, chosenBy=dict.fromkeys(parameters, "user") | {"execution": "experiment"})
                    results.append((setting, run))
        if len({run["digest"] for _, run in results if run["status"] == "ok"}) > 1:
            raise RuntimeError("two execution settings gave different patterns")
        self.configuration.refresh()
        self._share()
        good = [(run["seconds"], setting) for setting, run in results if run["status"] == "ok"]
        return {"task": task, "runs": len(results), "failed": len(results) - len(good),
                "best": min(good, key=lambda x: x[0], default=None)}
