"""The agents. Each has one task and a fixed set of tools; none runs code that a language model wrote.

A language model, if there is one, reads the request and words the explanation. It sees the request and aggregates, but
never rows, and no number that it writes is used unless the user approved it or a computed result confirms it.
"""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from atfpm.agent import features as meta
from atfpm.agent.experience import Experience
from atfpm.agent.schema import COOCCURRENCE, DESCRIPTIONS, REQUIRED, WHOLE, candidates, canonical
from atfpm.agent.sharing import readSettings
from atfpm.agent.transfer import (AttributeProfile, ExecutionTransfer, PartitionTransfer, ThresholdTransfer,
                                   expectedImprovement, pareto, reference, usable, vector)
from atfpm.data.database import FuzzyDatabase
from atfpm.data.profile import profile
from atfpm.engine.fixedPoint import UNIT
from atfpm.fuzzify.partition import Partition

MODELS = 2                                           # changes whenever the models learn in another way
SMALL_GAIN = 0.05                                    # a setting must promise 5% to replace the reference


def taskId(database: FuzzyDatabase, family: str, parameters: dict, neighbours=None) -> str:
    """A checksum of the data and the thresholds: the same task has the same patterns."""
    digest = hashlib.sha256(json.dumps([str(database.kind), database.names, family, parameters, database.start,
                                        None if neighbours is None else sorted(
                                            (k, sorted(v)) for k, v in neighbours.relation.items())],
                                       sort_keys=True).encode())
    for array in (database.indptr, database.labels, database.degrees, database.stamps):
        if array is not None:
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:20]


# -- 1. the Dataset agent -------------------------------------------------------------------------------------------------
class DatasetAgent:
    """Describes the data, and turns a table of numbers into a fuzzy database."""

    def __init__(self, knowledge: PartitionTransfer, model=None):
        self.knowledge, self.model = knowledge, model

    def describe(self, database: FuzzyDatabase) -> dict:
        """The profile of a database, without its rows."""
        found = asdict(profile(database))
        return found | {"kind": str(database.kind), "terms": dict(list(found["terms"].items())[:12])}

    def proposePartition(self, attribute: AttributeProfile) -> tuple[Partition, str, str]:
        """(partition, origin, reason): transferred, else from the language model, else from the quantiles."""
        if found := self.knowledge.propose(attribute):
            partition, source, gap = found
            how = "the same unit, so that the boundaries are kept" if attribute.unit and attribute.unit == source.unit \
                else "the boundaries are moved to the same quantiles"
            return partition, "transfer", f"transferred from {source.name} (distance {gap:.3f}; {how})"
        note = "no earlier attribute is similar enough"
        if self.model is not None:
            try:
                answer = self.model.structured([{"role": "user", "content": json.dumps({
                    "name": attribute.name, "unit": attribute.unit, "missing": attribute.missing,
                    "quantiles at 0, 5, ..., 100%": attribute.quantiles})}], PARTITION_SCHEMA, system=PARTITION_SYSTEM)
                return (Partition(answer["terms"], answer["bounds"], answer["widths"]), "language model",
                        "proposed by the language model, not checked against a source: " + answer["reason"])
            except Exception as error:               # noqa: BLE001 - mining must not depend on a model
                note += f"; the language model gave no valid partition ({type(error).__name__})"
        low, high = np.interp([1 / 3, 2 / 3], np.linspace(0, 1, len(attribute.quantiles)), attribute.quantiles)
        if low == high:
            raise ValueError(f"the terciles of {attribute.name} are equal; give a partition for it")
        width = 0.25 * (high - low)
        return Partition(("Low", "Medium", "High"), (low, high), (width, width)), "quantiles", \
            f"terms with a third of the values each, since {note}"


PARTITION_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["terms", "bounds", "widths", "reason"],
    "properties": {"terms": {"type": "array", "items": {"type": "string"}},
                   "bounds": {"type": "array", "items": {"type": "number"}},
                   "widths": {"type": "array", "items": {"type": "number"}}, "reason": {"type": "string"}}}
PARTITION_SYSTEM = """You propose a fuzzy partition of one numeric attribute. n ascending boundaries separate n + 1 \
ordered terms, and widths are the half-widths of the linear transitions around the boundaries, which must not overlap: \
bounds[k] + widths[k] <= bounds[k+1] - widths[k+1]. Name in "reason" the standard that the boundaries come from, or say \
that they follow the quantiles only."""


# -- 2. the Requirement agent ---------------------------------------------------------------------------------------------
@dataclass
class Specification:
    """A task: the pattern family, its thresholds, and the wishes for the run."""

    family: str = "frequent"
    parameters: dict = field(default_factory=dict)
    targetPatterns: tuple | None = None              # (low, high): the agent looks for a minSup that gives them
    objective: str = "runtime"                       # or memory, or balanced
    maxRuntime: float | None = None
    maxMemory: float | None = None
    previous: bool = False


REQUEST_SYSTEM = """You turn a request into the specification of a fuzzy pattern-mining task for the ATFPM library. \
Choose the family that the request asks for. Put into "parameters" only thresholds that the user states; an int is an \
absolute amount and a float a proportion. Never invent a threshold: missing ones are handled later. minPatterns and \
maxPatterns are the wanted number of patterns, or null; "about 100" means 70 to 140. "objective" is memory if the user \
wants to save memory, balanced if both matter, else runtime. maxRuntime is in seconds and maxMemory in MB, or null. \
"previous" is true only if the request refers to the last experiment, such as "the same, but ..."; then give only what \
changes."""


def requestSchema() -> dict:
    """The JSON Schema of the answer of a language model to a request."""
    optional = lambda kind: {"anyOf": [{"type": kind}, {"type": "null"}]}
    names = sorted({*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"})
    properties = {
        "family": {"type": "string", "enum": list(REQUIRED)},
        "parameters": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "value"],
            "properties": {"name": {"type": "string", "enum": names}, "value": {"type": "number"}}}},
        "minPatterns": optional("integer"), "maxPatterns": optional("integer"),
        "objective": {"type": "string", "enum": ["runtime", "memory", "balanced"]},
        "maxRuntime": optional("number"), "maxMemory": optional("number"), "previous": {"type": "boolean"}}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class RequirementAgent:
    """Turns a request into a :class:`Specification`: with the language model, or else with a few rules in English."""

    def __init__(self, model=None):
        self.model = model

    def read(self, request: str, description: dict, last: dict | None = None) -> tuple[Specification, str]:
        """The specification that a request asks for, and whether rules or a model found it."""
        if self.model is None:
            return self.rules(request), "rules"
        context = {"families": DESCRIPTIONS, "database": {k: description[k] for k in (
            "kind", "rows", "items", "density", "termsPerItem")}, "lastExperiment": last, "request": request}
        answer = self.model.structured([{"role": "user", "content": json.dumps(context)}], requestSchema(),
                                       system=REQUEST_SYSTEM)
        parameters = {}
        for entry in answer["parameters"]:
            name, value = entry["name"], entry["value"]
            if not self._stated(value, request):
                raise ValueError(f"the language model gave {name}={value}, which the request does not state")
            parameters[name] = int(value) if name in WHOLE or value > 1 else float(value)
        target = None
        if answer["minPatterns"] is not None or answer["maxPatterns"] is not None:
            low = answer["minPatterns"] or 1
            target = (low, answer["maxPatterns"] or 100 * low)
        return Specification(answer["family"], parameters, target, answer["objective"], answer["maxRuntime"],
                             answer["maxMemory"], answer["previous"]), "language model"

    @staticmethod
    def _stated(value, request) -> bool:
        """Whether the number occurs in the request, possibly as a percentage."""
        numbers = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*(?:[eE]-?\d+)?", request)]
        return any(math.isclose(value, x) or math.isclose(value, x / 100) for x in numbers)

    @staticmethod
    def rules(request: str) -> Specification:
        """Read a request without a language model, by its keywords and numbers."""
        text = request.lower()
        has = lambda *words: any(word in text for word in words)
        spatial, periodic = has("georef", "spatial", "neighbour", "neighbor", "location"), has("periodic", "regular")
        family = ("coverage" if has("coverage", "cover ") else "segmentPeriodic" if has("segment") else
                  "partiallyPeriodic" if periodic and has("partial") else
                  "georeferencedPeriodic" if spatial and periodic else "georeferenced" if spatial else
                  "periodic" if periodic else "correlated" if has("correlat") else "frequent")
        found = Specification(family)
        for name in sorted({*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"}):
            if match := re.search(rf"\b{name}\s*(?:=|of|is|:)?\s*(\d+(?:\.\d+)?)\s*(%?)", request, re.I):
                value = match[1]
                found.parameters[name] = float(value) / 100 if match[2] else float(value) if "." in value else int(value)
        if match := re.search(r"(\d[\d,]*)\s*(?:to|-)\s*(\d[\d,]*)\s+(?:[a-z-]+\s+){0,3}patterns", text):
            found.targetPatterns = tuple(int(x.replace(",", "")) for x in match.groups())
        elif match := re.search(r"(at most|at least|about|around)?\s*(\d[\d,]*)\s+(?:[a-z-]+\s+){0,3}patterns", text):
            number = int(match[2].replace(",", ""))
            found.targetPatterns = {"at most": (1, number), "at least": (number, 100 * number)}.get(
                match[1], (max(1, round(0.7 * number)), math.ceil(1.4 * number)))
        if match := re.search(r"(?:within|under|less than|at most)\s*(\d+(?:\.\d+)?)\s*(s|sec\w*|min\w*)\b", text):
            found.maxRuntime = float(match[1]) * (60 if match[2].startswith("m") else 1)
        if match := re.search(r"(\d+(?:\.\d+)?)\s*(gb|mb)\b", text):
            found.maxMemory = float(match[1]) * (1024 if match[2] == "gb" else 1)
        if has("little memory", "low memory", "save memory", "less memory"):
            found.objective = "memory"
        found.previous = has("same as", "as before", "last time", "the same but", "the same, but")
        return found


# -- 3. the Configuration agent: what transfer learning proposes -----------------------------------------------------------
class ConfigurationAgent:
    """Transfers thresholds and execution settings from the experience to the new task."""

    def __init__(self, experience: Experience):
        self.experience = experience
        self.refresh()

    def refresh(self) -> None:
        """Read the experience again; the models are trained when they are needed."""
        self.runs, self.members = self.experience.runs(), self.experience.members()
        self._thresholds = self._execution = None

    def _model(self, kind, name: str, force: bool = False):
        """The stored model if it was trained from exactly these runs; else a new one, which is stored."""
        path = self.experience.path.with_name(name)
        used = [[run["task"], run["source"], run["status"], run["patterns"], run["seconds"], run["searchMemoryMB"],
                 run["execution"], run["features"]] for run in self.runs if usable(run)]
        fingerprint = hashlib.sha256(json.dumps([MODELS, used], sort_keys=True).encode()).hexdigest()
        if not force and (model := kind.load(path, fingerprint)):
            return model
        model = kind(self.runs)
        try:
            model.save(path, fingerprint)
        except OSError:                              # e.g. a full disk, or a folder that others own
            pass
        return model

    def train(self) -> None:
        """Read the experience, train both models now, and store them."""
        self.refresh()
        self._model(ThresholdTransfer, "thresholds.npz", True)
        self._model(ExecutionTransfer, "execution.npz", True)

    def declined(self, source: str, user: str | None) -> list[dict]:
        """The execution settings that this user replaced by others on this database."""
        return [run["recommended"]["execution"] for run in self.runs
                if run["source"] == source and run["user"] == user and run["accepted"] is False
                and run["status"] != "declined" and run["recommended"]]

    @property
    def thresholds(self) -> ThresholdTransfer:
        """The model of the number of patterns."""
        if self._thresholds is None:
            self._thresholds = self._model(ThresholdTransfer, "thresholds.npz")
            self._thresholds.members = [m for m in self.members if m.kind == "thresholds"]
        return self._thresholds

    @property
    def execution(self) -> ExecutionTransfer:
        """The model of the runtime and memory."""
        if self._execution is None:
            self._execution = self._model(ExecutionTransfer, "execution.npz")
            self._execution.members = [m for m in self.members if m.kind == "execution"]
        return self._execution

    def settings(self, maxWorkers: int, family: str = "frequent") -> list[dict]:
        """The settings that may be chosen: no more threads than allowed, nor than the experience covers."""
        known = max([run["execution"]["workers"] for run in self.runs if usable(run)], default=1)
        found = candidates(max(1, min(maxWorkers, known)))
        if family == "coverage":                     # its search has no other settings than the threads
            plain = reference()
            found = [x for x in found if x == canonical(plain | {"workers": x["workers"], "chunksPerWorker": 32})]
        return found

    def curve(self, database: FuzzyDatabase, family: str, parameters: dict, neighbours=None):
        """(grid of thresholds, predicted log10 numbers of patterns, reason); the curve is None if nothing is similar."""
        rows = len(database)
        if not self.thresholds.ready:
            return None, None, "there is too little experience"
        support = np.bincount(database.labels, database.degrees, len(database.names)) / UNIT
        top = max(int(support.max(initial=1)), 2)
        grid = np.unique(np.geomspace(max(1, rows // 2000), top, 32).round().astype(int))
        # the shape of the curve comes from relative quantities, so that a part of a large database is enough
        part, scaled = meta.sampleRows(database, parameters, 5000)
        at = lambda x: scaled | {"minSup": min(1.0, float(x / rows))}
        pairs = meta.pairSupports(part, family, at(grid[0]), neighbours)
        tasks = [meta.features(part, family, at(x), neighbours, pairs) for x in grid]
        novelty = min(self.thresholds.novelty(vector(task)) for task in tasks)
        if novelty > self.thresholds.similarity.limit:
            return None, None, f"no earlier dataset is similar enough (novelty {novelty:.1f})"
        curve, _ = self.thresholds.curve(tasks)
        return grid, curve, f"transferred from {len({r['task'] for r in self.runs})} earlier tasks (novelty {novelty:.1f})"

    def remembered(self, task: str, maxWorkers: int, without=()) -> dict | None:
        """The fastest setting of this very task, if it was run with several settings before."""
        runs = [r for r in self.runs if r["task"] == task and r["status"] == "ok" and usable(r)
                and r["execution"]["workers"] <= maxWorkers]
        if len({json.dumps(r["execution"], sort_keys=True) for r in runs}) < 4:
            return None
        return min((r for r in runs if r["execution"] not in without), key=lambda r: r["seconds"], default=None)


# -- 4. the Optimization agent: adaptation to the target ----------------------------------------------------------------------
class OptimizationAgent:
    """Chooses the execution setting: transferred, then adapted by a few trial runs on a sample if that can pay off."""

    def __init__(self, configuration: ConfigurationAgent, payback: float = 10.0, model=None):
        self.configuration, self.payback, self.model = configuration, payback, model

    def score(self, seconds, memory, objective: str):
        """The cost to be minimised for an objective."""
        return {"runtime": seconds, "memory": memory}.get(objective, (seconds + memory) / 2)

    def choose(self, found: dict, objective: str, maxWorkers: int, trial=None, trials: int = 6,
               maxMemory: float | None = None, family: str = "frequent", without=(), shortest: float = 0) -> dict:
        """``trial(setting)`` runs a sample and returns its measurements, or None if it did not end in time. A task that is
        predicted to take less than ``shortest`` seconds keeps the default settings, since choosing would take longer."""
        transfer = self.configuration.execution
        safe = dict(reference())
        if not transfer.knows(found):
            return {"execution": safe, "origin": "default", "reason": "the experience has no similar task, so that the "
                    "default settings with one thread are used", "trials": [], "predictedSeconds": None}
        base = transfer.referenceSeconds(found)
        if base < shortest:
            return {"execution": safe, "origin": "default", "trials": [], "predictedSeconds": base,
                    "reason": "the run is too short for choosing settings to pay off"}
        options = [x for x in self.configuration.settings(maxWorkers, family) if x not in without] or [safe]
        seconds, spread = transfer.predict(found, options)
        memory, _ = transfer.predict(found, options, "searchMemoryMB")
        observed, log, origin = [], [], "transfer"
        if trial is not None and base > self.payback:                  # a trial must be cheap compared with the run
            anchor = trial(safe)
            if anchor:
                log.append({"execution": safe, "seconds": anchor["seconds"]})
                tried = {json.dumps(safe)}
                for _ in range(trials):
                    mean, deviation = transfer.adapt(found, options, observed)
                    best = min([0.0, *(value for _, value in observed)])
                    gain = expectedImprovement(mean, deviation, best)
                    order = [i for i in np.argsort(-gain) if json.dumps(options[i]) not in tried]
                    if not order or gain[order[0]] < 0.01:
                        break
                    setting = options[order[0]]
                    tried.add(json.dumps(setting))
                    result = trial(setting)
                    value = math.log(result["seconds"] / anchor["seconds"]) if result else math.log(3)
                    observed.append((setting, value))
                    log.append({"execution": setting, "seconds": result["seconds"] if result else None})
                seconds, spread = transfer.adapt(found, options, observed)
                origin = "transfer and trial runs"
        value = self.score(seconds, memory, objective)
        best = int(np.argmin(value + (0.5 * spread if objective != "memory" else 0)))
        front = pareto(np.column_stack([seconds, memory]).round(3)) if len(options) < 5000 else []
        if value[best] > math.log(1 - SMALL_GAIN):
            return {"execution": safe, "origin": "default", "trials": log, "predictedSeconds": base,
                    "reason": "no setting promises a gain of 5% over the default settings"}
        # a language model takes seconds, so that it is asked only if the run is long enough
        reviewed = self._review(found, objective, options, value, seconds, memory, spread, best, front) \
            if base > self.payback else None
        if reviewed is not None:
            best, why = reviewed
            return {"execution": options[best], "origin": "language model", "trials": log,
                    "predictedSeconds": base * math.exp(float(seconds[best])),
                    "reason": "chosen by the language model among the settings that transfer learning proposes: " + why}
        return {"execution": options[best], "origin": origin, "trials": log,
                "predictedSeconds": base * math.exp(float(seconds[best])),
                "reason": f"predicted: {math.exp(-float(seconds[best])):.2f} times as fast as the default settings with one thread, and "
                          f"{math.exp(float(memory[best])):.2f} times their search memory",
                "paretoFront": [{"execution": options[i], "relativeSeconds": round(math.exp(float(seconds[i])), 3),
                                 "relativeMemory": round(math.exp(float(memory[i])), 3)} for i in front[:10]]}


    def _review(self, found, objective, options, value, seconds, memory, spread, best, front):
        """Let the language model choose among the best settings. It cannot invent one, nor take one that is predicted to be
        much worse than the best; (index, reason), or None to keep the best."""
        if self.model is None:
            return None
        order = dict.fromkeys([best, *(i for i in front if value[i] <= value[best] + TOLERANCE),
                               *(int(i) for i in np.argsort(value)[:4])])
        short = [i for i in order if value[i] <= value[best] + TOLERANCE][:8]
        if len(short) < 2:
            return None
        table = [{"choice": n, "execution": options[i], "relativeSeconds": round(math.exp(float(seconds[i])), 3),
                  "relativeMemory": round(math.exp(float(memory[i])), 3), "uncertainty": round(float(spread[i]), 3)}
                 for n, i in enumerate(short)]
        try:
            answer = self.model.structured([{"role": "user", "content": json.dumps({
                "objective": objective, "task": found, "settings": table})}], REVIEW_SCHEMA, system=REVIEW_SYSTEM)
            if not 0 <= answer["choice"] < len(short):
                return None
            return short[answer["choice"]], " ".join(answer["reason"].split())[:300]
        except Exception:                            # noqa: BLE001 - the choice must not depend on a model
            return None


TOLERANCE = math.log(1.15)                           # a language model may prefer a setting that is up to 15% worse
REVIEW_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["choice", "reason"],
                 "properties": {"choice": {"type": "integer"}, "reason": {"type": "string"}}}
REVIEW_SYSTEM = """You choose the execution setting of a fuzzy pattern-mining run. The settings change the runtime and the \
memory, never the patterns. "task" describes the data, the thresholds and the computer; sizes are decimal logarithms. Every \
setting has a predicted runtime and memory relative to the default, and the uncertainty of the logarithm of the runtime. \
Answer with the number of one setting and a short reason that uses only facts that are given."""


# -- 5. the Monitoring agent ----------------------------------------------------------------------------------------------
class MonitoringAgent:
    """Classifies a failed run and proposes what to do. The thresholds are never changed here."""

    @staticmethod
    def judge(result: dict, execution: dict, attempt: int) -> dict:
        """Classify the outcome of a run, and decide whether and how to repeat it."""
        status = result["status"]
        if status == "ok":
            return {"class": "success", "action": "continue"}
        if status == "memory" and execution["workers"] > 1 and attempt < 3:
            return {"class": "algorithmic", "action": "retry", "execution": canonical(
                execution | {"workers": 1, "chunksPerWorker": 32}), "why": "one thread needs less memory"}
        if status == "error" and "process ended without a result" in result["message"] and attempt < 2:
            return {"class": "infrastructure", "action": "retry", "execution": execution,
                    "why": "the process was ended from outside"}
        advice = {"timeout": "allow more time or raise minSup", "memory": "allow more memory or raise minSup",
                  "patterns": "raise minSup", "error": "see the message"}[status]
        return {"class": "invalid" if status == "error" else "algorithmic", "action": "stop", "why": advice}


# -- 6. the Learning agent ------------------------------------------------------------------------------------------------
class LearningAgent:
    """Writes every run into the experience, and approved partitions into the knowledge."""

    def __init__(self, experience: Experience, knowledge: PartitionTransfer, user: str | None = None):
        self.experience, self.knowledge, self.user = experience, knowledge, user

    def record(self, task, source, family, parameters, found, execution, result, **more) -> int | None:
        """Store a run and return its number, unless it says nothing about the setting."""
        if "process ended without a result" in (result.get("message") or ""):
            return None                              # says nothing about the setting
        if readSettings(self.experience.path.parent)["record"] is False:
            return None                              # the user wants no statistics
        return self.experience.add(task, source, family, parameters, found, execution, result, **{"user": self.user, "algorithmName": "agent"} | more)

