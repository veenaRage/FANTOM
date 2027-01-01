"""Tuning: teach the transfer model on random databases which optional settings pay off, and which do not.

    python -m atfpm.tuning                           24 databases of four types, with up to 1,000,000 transactions
    python -m atfpm.tuning --datasets 8 --maxTransactions 20000 --minutes 10          a short tuning
    python -m atfpm.tuning --minSup 0.1 0.05 --algorithms frequent periodic           your own thresholds
    python -m atfpm.tuning --plan                    only show the databases that would be made

It draws fuzzy transactional, temporal, georeferenced transactional and georeferenced temporal databases of random sizes, runs
the algorithms that suit each of them at several thresholds, with and without optional constraints, and repeats every task with
different execution settings. All runs are stored in the experience, from which the transfer models are trained. Afterwards

    atfpm.recommend(database, minSup=0.1)            tells which settings to use for your data, and
    atfpm.mine(database, 0.1, execution="auto")      uses them.

The settings change the runtime and the memory, never the patterns. An optional *constraint*, such as ``maxLength``, does change
the patterns; it is varied to learn from, but it is never set for you. A tuning that was interrupted goes on where it stopped if it
is started again with the same options.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from atfpm import asking
from atfpm.conf.files import writeSafely
from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.data.neighbours import Neighbours
from atfpm.data.synthetic import FAMILIES
from atfpm.engine import kernels
from atfpm.engine.fixedPoint import UNIT
from atfpm.engine.search import MiningStopped, mine
from atfpm.fuzzify import Partition
from atfpm.fuzzify.convert import fuzzify
from atfpm.progress import Progress

TYPES = {                                            # type of database -> the algorithms that suit it
    "transactional": ("frequent", "correlated", "coverage"),
    "temporal": ("periodic", "partiallyPeriodic", "segmentPeriodic"),      # the last one cuts the time into segments
    "georeferencedTransactional": ("georeferenced",),
    "georeferencedTemporal": ("georeferencedPeriodic",)}
ALGORITHMS = tuple(name for names in TYPES.values() for name in names)
THRESHOLDS = ("minSup", "minAllConf", "maxPer", "maxIAT", "minPS", "minRF", "minCS", "maxOR", "termsPerItem", "maxLength")
TERMS = Partition(("Low", "Medium", "High"), (0.35, 0.65), (0.12, 0.12))
CELLS = 4_000_000                                    # values that are drawn at once
SAMPLE = 10_000                                        # rows on which the thresholds are looked for
SHORT = 0.02                                         # seconds; what is shorter varies too much by itself to judge a setting


@dataclass(frozen=True)
class Options:
    """What a tuning does; every value can be replaced.

    datasets, types : how many databases are drawn, in turn from these types.
    minTransactions, maxTransactions, minItems, maxItems : the sizes are random between these, evenly on a logarithmic scale.
    maxEntries : about the largest number of fuzzy items in a database, which limits the length of the rows of a large one.
    algorithms : those that are run, each on the types that suit it.
    patterns : minSup is chosen so that about so many patterns are found; one threshold for each number.
    thresholds : your own values, such as ``{"minSup": [0.1, 0.05], "maxPer": [100]}``, instead of chosen ones.
    settings : how many random execution settings are compared with the default ones for every task.
    workers : the largest number of threads; by default those that are free, at most 8.
    seconds, memoryMB, maxPatterns : limits of one run. minutes : the tuning ends after this time, if it is given.
    seed : the same seed gives the same databases.
    """

    datasets: int = 24
    types: tuple[str, ...] = tuple(TYPES)
    minTransactions: int = 1000
    maxTransactions: int = 1_000_000
    minItems: int = 10
    maxItems: int = 500
    maxEntries: int = 10_000_000
    algorithms: tuple[str, ...] = ALGORITHMS
    patterns: tuple[int, ...] = (100, 1000, 10_000)
    thresholds: dict | None = None
    settings: int = 6
    workers: int | None = None
    seconds: float = 20
    memoryMB: float = 4096
    maxPatterns: int = 5_000_000
    minutes: float | None = None
    seed: int = 1

    def __post_init__(self):
        for name in ("datasets", "minTransactions", "minItems", "maxEntries", "settings", "maxPatterns"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 20 <= self.minTransactions <= self.maxTransactions or not 2 <= self.minItems <= self.maxItems:
            raise ValueError("the sizes need 20 <= minTransactions <= maxTransactions and 2 <= minItems <= maxItems")
        for name, known in (("types", TYPES), ("algorithms", ALGORITHMS), ("thresholds", THRESHOLDS)):
            given = getattr(self, name) or ()
            if wrong := [x for x in given if x not in known]:
                raise ValueError(f"unknown {name}: {', '.join(wrong)}; choose from {', '.join(known)}")
        if not self.patterns or min(self.patterns) < 1 or not self.seconds > 0 or self.minutes is not None and not self.minutes > 0:
            raise ValueError("patterns, seconds and minutes must be positive")
        if self.workers is not None and self.workers < 1:
            raise ValueError("workers must be at least 1")
        if not any(set(TYPES[kind]) & set(self.algorithms) for kind in self.types):
            raise ValueError("none of these algorithms suits these types of databases")


# -- the databases -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Dataset:
    """The description from which a database is drawn. ``structure`` is one of :data:`atfpm.data.synthetic.FAMILIES`."""

    name: str
    type: str
    structure: str
    transactions: int
    items: int
    length: float
    seed: int


def describe(options: Options) -> list[Dataset]:
    """The databases of a tuning. The sizes are random, but spread over the whole range, and every type gets every structure."""
    rng = random.Random(options.seed)
    n = options.datasets

    def spread(low, high):
        places = [(i + rng.random()) / n for i in range(n)]
        rng.shuffle(places)
        return [min(high, max(low, round(low * (high / low) ** x))) for x in places]
    rows, items, found = spread(options.minTransactions, options.maxTransactions), spread(options.minItems, options.maxItems), []
    for i in range(n):
        kind = options.types[i % len(options.types)]
        structure = FAMILIES[(i // len(options.types) + i % len(options.types)) % len(FAMILIES)]
        room = max(2.0, options.maxEntries / rows[i] / 1.4)          # a quantity belongs to 1.4 terms on average
        many = min(items[i], max(2, int(room)), 60) if structure == "dense" else items[i]
        length = float(many) if structure == "dense" else math.floor(100 * min(room, many * 0.7, 3 * (40 / 3) ** rng.random())) / 100
        found.append(Dataset(f"{i + 1:02d}-{kind}-{structure}", kind, structure, rows[i], many, length, rng.randrange(2**31)))
    return found


def draw(dataset: Dataset, advance=lambda rows: None) -> tuple[FuzzyDatabase, Neighbours | None]:
    """The database of a description, and for a georeferenced one which of its places are neighbours. Rows are drawn in
    blocks, so that the memory follows the entries and not rows times items; ``advance`` is told how many each block has."""
    rng = np.random.default_rng(dataset.seed)
    rows, items, structure = dataset.transactions, dataset.items, dataset.structure
    popularity = np.ones(items)
    if structure == "skewed":
        popularity = 1 / np.arange(1, items + 1) ** rng.uniform(0.4, 0.9)
    present = popularity * dataset.length / popularity.sum()
    for _ in range(20):                              # what does not fit into frequent items goes to the others
        present = np.minimum(present, 1)
        free = present < 1
        if not free.any() or abs(present.sum() - dataset.length) < 1e-6:
            break
        present[free] *= (dataset.length - present[~free].sum()) / present[free].sum()
    factorOf, phase = rng.integers(max(2, items // 8), size=items), rng.random(items) * 0.3
    active = rng.random((rows // 50 + 1, items)) < 0.25 if structure == "bursts" else None

    names = [f"i{k}" for k in range(items)]
    georeferenced = dataset.type.startswith("georeferenced")
    if georeferenced:                                # different places in an area of about 200 km
        cells = rng.choice(200 * 200, items, replace=False)
        names = [f"Point({135 + cell % 200 / 100:.2f} {35 + cell // 200 / 100:.2f})" for cell in cells]
    block, ends, labels, degrees = max(1, CELLS // items), [np.zeros(1, np.int64)], [], []
    known: dict[str, int] = {}
    for first in range(0, rows, block):
        t = np.arange(first, min(first + block, rows))
        shape = len(t), items
        if structure == "groups":
            values = 0.75 * rng.random((len(t), max(2, items // 8)))[:, factorOf] + 0.25 * rng.random(shape)
        elif structure == "skewed":
            values = rng.beta(1, 3, shape)
        elif structure == "seasonal":
            values = 0.5 + 0.35 * np.sin(2 * np.pi * (t[:, None] / 24 + phase)) + 0.1 * rng.standard_normal(shape)
        elif structure == "dense":
            values = 0.5 + 0.2 * rng.standard_normal(shape)
        else:
            values = rng.random(shape)
        chance = present if active is None else np.where(active[t // 50], np.minimum(3.7 * present, 1), 0.1 * present)
        row, item = np.nonzero(rng.random(shape) < chance)
        part = fuzzify(names, item, row, np.clip(values[row, item], 0, 1).round(3), len(t), TERMS)
        ends.append(part.indptr[1:] + ends[-1][-1])
        labels.append(np.array([known.setdefault(name, len(known)) for name in part.names], np.int32)[part.labels])
        degrees.append(part.degrees)
        advance(len(t))
    stamps = None
    if dataset.type in ("temporal", "georeferencedTemporal"):        # sometimes nothing happens for a while
        stamps = np.cumsum(1 + (rng.random(rows) < 0.05) * rng.integers(1, 5, rows))
    database = FuzzyDatabase(Kind.transactional if stamps is None else Kind.temporal, tuple(known), np.concatenate(ends),
                             np.concatenate(labels), np.concatenate(degrees), stamps)
    if not georeferenced:
        return database, None
    reach = 200 * math.sqrt(min(1.0, rng.uniform(3, 15) / items) / math.pi)      # so many neighbours on average, at most
    return database, Neighbours.fromCoordinates(database.itemNames, reach)


# -- the tasks -----------------------------------------------------------------------------------------------------------
def segmented(database: FuzzyDatabase) -> FuzzyDatabase:
    """The temporal database cut into segments, shorter ones if there are many items or few rows."""
    items, span = len(database.itemNames), int(database.stamps[-1])
    return database.segments(next((n for n in (24, 12, 8, 6, 4, 3) if items * n <= 2000 and span // n >= 50), 2))


def _threshold(database, constraints, neighbours, goal) -> float | None:
    """A minSup, as a proportion, with about ``goal`` patterns; it is looked for on a part of the rows."""
    from atfpm.agent.features import sampleRows
    from atfpm.agent.transfer import searchThreshold
    part, scaled = sampleRows(database, constraints, SAMPLE)

    def measure(value):
        try:
            return len(mine(part, value, **scaled, neighbours=neighbours, workers=1, timeout=10, maxPatterns=20 * goal))
        except MiningStopped:
            return None
    value, trail = searchThreshold(measure, 1, len(part), (max(1, goal / 1.3), goal * 1.3), rounds=14)
    if value is None:                                # the nearest one, if there are any patterns worth mentioning
        near = [(round(abs(math.log(number / goal)), 1), -x) for x, number in trail if number and number >= 5]
        value = -min(near)[1] if near else None       # of equally near ones the largest
    return None if value is None else round(value / len(part), 6)


def _periods(database) -> np.ndarray:
    """The longest time without each label, ascending."""
    return np.sort(kernels.labelStatistics(database.indptr, database.labels, database.degrees, len(database.names),
                                           database.stamps, database.start, kernels.OFF)[2])


def _coverage(database, rng, level, levels) -> dict:
    """Thresholds of coverage patterns: at every level more labels are frequent enough."""
    rows = len(database)
    support = kernels.labelStatistics(database.indptr, database.labels, database.degrees, len(database.names),
                                      np.empty(0, np.int64), 0, kernels.OFF)[0]
    support = np.sort(support)[::-1] / UNIT / rows
    kept = min(len(support), round(8 * 5 ** (level / max(levels - 1, 1))))
    reach = min(0.9, float(support[:3].sum()))
    return {"minRF": max(round(float(support[kept - 1]) * 0.999, 6), 1e-6), "minCS": max(round(reach * rng.uniform(0.3, 0.7), 6), 1e-6),
            "maxOR": round(rng.uniform(0.3, 0.8), 2), "maxLength": rng.randint(2, 4)}


def tasks(database: FuzzyDatabase, neighbours, algorithm: str, options: Options, rng: random.Random) -> list[dict]:
    """The thresholds with which an algorithm is run, from few patterns to many. The first task has only the compulsory
    ones, and the later ones may have an optional constraint."""
    fixed = {name: list(values) for name, values in (options.thresholds or {}).items() if values}
    pick = lambda name, value: rng.choice(fixed[name]) if name in fixed else value
    if algorithm == "coverage":
        levels = max(len(options.patterns), len(fixed.get("minRF", ())))
        found = [_coverage(database, rng, level, levels) for level in range(levels)]
        found = [{name: pick(name, value) for name, value in task.items()} for task in found]
        for task, value in zip(found, fixed.get("minRF", ())):
            task["minRF"] = value
        return [task for i, task in enumerate(found) if task not in found[:i]]
    periods = _periods(database) if algorithm in ("periodic", "georeferencedPeriodic") else None
    found = []
    for level, goal in enumerate(fixed.get("minSup") or options.patterns):
        task = {}
        if algorithm == "correlated":
            task["minAllConf"] = pick("minAllConf", round(rng.uniform(0.05, 0.4), 2))
        if algorithm in ("periodic", "georeferencedPeriodic"):
            task["maxPer"] = pick("maxPer", max(2, int(periods[int(len(periods) * rng.uniform(0.3, 0.95))])))
        if algorithm == "partiallyPeriodic":
            task |= {"maxIAT": pick("maxIAT", rng.randint(2, 24)), "minPS": pick("minPS", round(10 ** rng.uniform(-3, -1.3), 4))}
        optional = {"maxLength": rng.randint(2, 5), "termsPerItem": rng.randint(1, 2)}
        chosen = rng.choice([None, *optional]) if level else None
        task |= {name: pick(name, optional[name]) for name in optional if name in fixed or name == chosen}
        minSup = goal if "minSup" in fixed else _threshold(database, task, neighbours, goal)
        if minSup is not None and (task := {"minSup": minSup} | task) not in found:
            found.append(task)
    return found


def settings(algorithm: str, count: int, workers: int, rng: random.Random) -> list[dict]:
    """The execution settings of a task: the default ones, random others, and the default ones again, which shows how much
    the runtime varies by itself."""
    from atfpm.agent.schema import candidates, canonical
    from atfpm.agent.transfer import reference
    plain = reference()
    if algorithm == "coverage":                      # its search has no other settings than the threads
        others = [canonical(plain | {"workers": n, "chunksPerWorker": 32}) for n in (2, 4, 8, 16, 32, 64) if n <= workers]
    else:
        others = [x for x in candidates(workers) if x != plain]
    return [plain, *rng.sample(others, min(count, len(others))), plain]


# -- what was learned ------------------------------------------------------------------------------------------------------
def _measured(runs: list[dict]) -> dict[str, tuple[float, list[dict]]]:
    """For every task that is not too short, and whose default run ended: its median runtime, and the runs with other settings."""
    from atfpm.agent.transfer import reference
    members, plain, found = collections.defaultdict(list), reference(), {}
    for run in runs:
        if run["status"] in ("ok", "timeout", "memory"):
            members[run["task"]].append(run)
    for task, group in members.items():
        base = [run["seconds"] for run in group if run["execution"] == plain and run["status"] == "ok"]
        others = [run for run in group if run["execution"] != plain]
        if base and others and np.median(base) >= SHORT:
            found[task] = float(np.median(base)), others
    return found


def _cost(run: dict, base: float) -> float:
    """The logarithm of the runtime relative to the default settings; a run that a limit stopped counts as three times."""
    return math.log(max(run["seconds"], 1e-6) / max(base, 1e-6)) if run["status"] == "ok" else math.log(3)


def effects(runs: list[dict]) -> dict[str, float]:
    """How many times faster the tasks were with each value of a setting than with its default value, the other settings being
    equal: the least-squares fit of all runs. It is an average; the transfer model decides for every task."""
    from atfpm.agent.transfer import reference
    plain, rows, costs = reference(), [], []
    for base, others in _measured(runs).values():
        for run in others:
            rows.append({f"{name}={value}" for name, value in run["execution"].items() if value is not None and value != plain[name]
                         and not (name == "chunksPerWorker" and value == 32)})
            costs.append(_cost(run, base))
    count = collections.Counter(name for row in rows for name in row)
    names = sorted(name for name, number in count.items() if number >= 5)
    if len(rows) < len(names) + 10:
        return {}
    weight = np.linalg.lstsq(np.array([[name in row for name in names] for row in rows], float), np.array(costs), rcond=None)[0]
    return {name: math.exp(-value) for name, value in zip(names, weight.tolist())}


def check(runs: list[dict], tuned: list[dict]) -> dict | None:
    """What the recommendations are worth for databases that the model has not seen. Each quarter of the databases is held out
    in turn, and for each of their tasks the model chooses among the settings that were measured. Returns how many times as fast
    as the default settings the chosen ones were on average, with this tuning (``after``) and without it (``before``), and the
    best ones; None if there are too few databases or only short runs."""
    from atfpm.agent.transfer import ExecutionTransfer
    sources = sorted({run["source"] for run in tuned})
    if len(sources) < 4 or not _measured(tuned):
        return None
    foreign = ExecutionTransfer([run for run in runs if run["source"] not in sources])
    costs = {"before": [], "after": [], "best": []}
    for fold in range(4):
        held = set(sources[fold::4])
        tasks = _measured([run for run in tuned if run["source"] in held])
        if not tasks:
            continue
        model = ExecutionTransfer([run for run in runs if run["source"] not in held])
        for base, others in tasks.values():
            costs["before"].append(_chosen(foreign, base, others))
            costs["after"].append(_chosen(model, base, others))
            costs["best"].append(min(0.0, *(_cost(run, base) for run in others)))
    return {name: math.exp(-float(np.mean(values))) for name, values in costs.items()} | {
        "tasks": len(costs["best"]), "worse": sum(value > math.log(1.1) for value in costs["after"])}


def _chosen(model, base: float, others: list[dict]) -> float:
    """The cost of the setting that the model would choose among those of the runs, by the rule of the agents."""
    from atfpm.agent.agents import SMALL_GAIN
    found = others[0]["features"]
    if not model.knows(found):
        return 0.0
    mean, spread = model.predict(found, [run["execution"] for run in others])
    value = mean + 0.5 * spread
    best = int(np.argmin(value))
    return _cost(others[best], base) if value[best] <= math.log(1 - SMALL_GAIN) else 0.0


# -- the program -----------------------------------------------------------------------------------------------------------
def tune(options: Options | None = None, *, keep: str | os.PathLike | None = None, output: str | os.PathLike | None = None,
         test: bool = True, progress: bool | None = None, say=print) -> dict:
    """Do the tuning, train the transfer models, and return a summary.

    ``keep`` is a folder for the databases as text files, ``output`` a CSV file with one row per run, and ``test`` tells
    whether the recommendations are checked on databases that are held out. ``progress`` shows bars: one while the databases are
    created, and one for each database while it is mined; by default in terminals and notebooks.
    """
    from atfpm.agent.agent import currentUser
    from atfpm.agent.agents import ConfigurationAgent, LearningAgent
    from atfpm.agent.experience import Experience, home
    from atfpm.agent.features import freeCpus
    from atfpm.agent.sharing import readSettings
    from atfpm.agent.transfer import PartitionTransfer
    options, began = options or Options(), time.monotonic()
    if readSettings(home())["record"] is False:
        raise ValueError('nothing can be learned while no statistics are kept; allow it with: atfpm-conf set statistics=local')
    late = lambda: options.minutes is not None and time.monotonic() - began > 60 * options.minutes
    # what decides about the databases and tasks; the limit of the whole time may change between two parts of a tuning
    identity = json.dumps(asdict(replace(options, minutes=None)), sort_keys=True)
    path = home() / "tuning" / f"{hashlib.sha256(identity.encode()).hexdigest()[:16]}.json"
    plan = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "options": json.loads(identity), "workers": options.workers or min(8, freeCpus()), "datasets": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    store = Experience(home() / "experience.sqlite")
    if plan["workers"] > freeCpus():
        say(f"warning: only about {freeCpus()} CPUs are free, so that runs with more threads are not measured fairly")
    datasets = describe(options)
    waiting = [x for x in datasets if set(TYPES[x.type]) & set(options.algorithms)
               and not plan["datasets"].get(x.name, {}).get("complete")]
    miner = _Miner(options, plan, path, LearningAgent(store, PartitionTransfer(), currentUser()), late, progress, say)
    with tempfile.TemporaryDirectory(prefix="atfpm-tuning-") as folder:
        created = _create(waiting, folder, keep, late, progress, say)
        for number, (dataset, binary, neighbours) in enumerate(created, 1):
            if late():
                break
            miner.mine(dataset, binary, neighbours, f"[{number}/{len(waiting)}]")
    complete = all(plan["datasets"].get(x.name, {}).get("complete") for x in waiting)
    return _finish(options, plan, datasets, store, ConfigurationAgent(store), miner.new, complete, output, test, say)


def _create(datasets, folder, keep, late, progress, say) -> list[tuple]:
    """Draw the databases into binary files, with one bar for all of them."""
    found = []
    if not datasets:
        return found
    say(f"Creating {len(datasets)} databases:")
    with Progress("Creating databases", sum(x.transactions for x in datasets), progress) as bar:
        for number, dataset in enumerate(datasets, 1):
            if late():
                break
            bar.advance(0, f"{number}/{len(datasets)} {dataset.name}")
            database, neighbours = draw(dataset, bar.advance)
            binary = os.path.join(folder, f"{dataset.name}.npz")
            database.saveBinary(binary)
            if keep is not None:
                save(database, neighbours, os.path.join(keep, dataset.name))
            found.append((dataset, binary, neighbours))
            bar.clear()
            say(f"  {dataset.name}: {len(database):,} transactions, {len(database.itemNames)} items, {len(database.labels):,} fuzzy items")
            bar.draw()
    return found


class _Miner:
    """Runs the tasks of one database after the other, and records every run."""

    def __init__(self, options, plan, path, learner, late, progress, say):
        from atfpm.agent.transfer import reference
        self.options, self.plan, self.path, self.learner = options, plan, path, learner
        self.late, self.progress, self.say, self.new, self.plain = late, progress, say, 0, reference()
        earlier = learner.experience.runs(packaged=False)
        self.done = collections.Counter((run["task"], json.dumps(run["execution"], sort_keys=True)) for run in earlier)
        self.hopeless = {run["task"] for run in earlier if run["status"] != "ok" and run["execution"] == self.plain}

    def _known(self, dataset, database, neighbours) -> dict:
        """The tasks of a database. They are stored, so that a later start repeats nothing."""
        from atfpm.agent.agents import taskId
        if dataset.name not in self.plan["datasets"]:
            rng, chosen = random.Random(dataset.seed), []
            for algorithm in [name for name in TYPES[dataset.type] if name in self.options.algorithms]:
                data = segmented(database) if algorithm == "segmentPeriodic" else database
                chosen += [{"algorithm": algorithm, "parameters": parameters, "settings": settings(
                    algorithm, self.options.settings, self.plan["workers"], rng)}
                    for parameters in tasks(data, neighbours, algorithm, self.options, rng)]
            self.plan["datasets"][dataset.name] = {"source": "user-" + taskId(database, "", {}), "complete": False, "tasks": chosen}
            self._store()
        return self.plan["datasets"][dataset.name]

    def _store(self) -> None:
        writeSafely(self.path, json.dumps(self.plan).encode())

    def mine(self, dataset: Dataset, binary: str, neighbours, place: str) -> None:
        """All tasks of a database, with a bar that counts the runs."""
        database = FuzzyDatabase.fromBinary(binary)
        self.say(f"{place} {dataset.name}: choosing thresholds, then mining")
        known = self._known(dataset, database, neighbours)
        ended = True
        with Progress(f"Mining {place}", sum(len(task["settings"]) for task in known["tasks"]), self.progress) as bar:
            for algorithm in dict.fromkeys(task["algorithm"] for task in known["tasks"]):
                data, file = database, binary
                if algorithm == "segmentPeriodic":
                    data, file = segmented(database), f"{binary}.segments.npz"
                    data.saveBinary(file)
                mine = [task for task in known["tasks"] if task["algorithm"] == algorithm]
                ended = self._algorithm(data, file, neighbours, algorithm, mine, known["source"], bar) and ended
        known["complete"] = ended
        self._store()
        os.unlink(binary)                            # it is not needed any more, and may be large

    def _algorithm(self, data, file, neighbours, algorithm, chosen, source, bar) -> bool:
        """The tasks of one algorithm; False if the time is over."""
        from atfpm.agent.execution import Session
        session = Session(file, neighbours)
        try:
            for task in chosen:
                if self.late():
                    return False
                session, line = self._task(session, data, file, neighbours, algorithm, task, source, bar)
                if line:
                    bar.clear()
                    self.say(f"    {algorithm} {_words(task['parameters'])}: {line}")
                    bar.draw()
            return True
        finally:
            session.close()

    def _task(self, session, data, file, neighbours, algorithm, task, source, bar):
        """One task with all its settings; (the session to go on with, what to tell)."""
        from atfpm.agent.agents import taskId
        from atfpm.agent.execution import ExecutionError, Session
        from atfpm.agent.features import features
        options, parameters, good, found = self.options, task["parameters"], [], None
        key = taskId(data, algorithm, parameters, neighbours)
        limits = {"timeout": options.seconds, "memoryMB": options.memoryMB, "maxPatterns": options.maxPatterns}
        if key in self.hopeless:
            bar.advance(len(task["settings"]))
            return session, None
        for place, setting in enumerate(task["settings"]):
            mark = key, json.dumps(setting, sort_keys=True)
            if self.done[mark] > 0:                  # by an earlier start
                self.done[mark] -= 1
                bar.advance()
                continue
            bar.advance(0, algorithm)
            found = found or features(data, algorithm, parameters, neighbours)
            try:
                run = session.run(algorithm, parameters, setting, options.seconds, options.memoryMB, maxPatterns=options.maxPatterns)
            except ExecutionError as error:          # a new process for the next run
                session.close()
                session, run = Session(file, neighbours), {"status": "error", "message": str(error)}
            self.learner.record(key, source, algorithm, parameters, found, setting, run, limits=limits, algorithmName=algorithm,
                                chosenBy=dict.fromkeys([*parameters, "execution"], "experiment"))
            self.new += 1
            bar.advance()
            if run["status"] == "ok":
                good.append((run["seconds"], setting, run["patterns"], run["digest"]))
            elif place == 0:                         # without the default settings there is nothing to compare with
                bar.advance(len(task["settings"]) - 1)
                return session, f"skipped, {run.get('message', run['status'])}"
        if len({digest for *_, digest in good}) > 1:
            raise RuntimeError(f"two execution settings gave different patterns: {algorithm} {_words(parameters)}")
        if not good:
            return session, None
        plain = [seconds for seconds, setting, *_ in good if setting == self.plain]
        best = min(good, key=lambda x: x[0])
        return session, f"{best[2]:,} patterns, " + (f"default {min(plain):.3f} s, " if plain else "") + f"best {best[0]:.3f} s"


def _words(parameters: dict) -> str:
    return " ".join(f"{name}={value}" for name, value in parameters.items())


def _finish(options, plan, datasets, store, configuration, new, complete, output, test, say) -> dict:
    """Train the models, write the table, and tell what was learned."""
    from atfpm import learning
    from atfpm.agent.client import Client
    from atfpm.agent.collect import rows, write
    names = {known["source"]: name for name, known in plan["datasets"].items()}
    tuned = [run for run in store.runs(packaged=False) if run["source"] in names]
    say(f"{new} new runs; training the transfer models with {len(tuned)} runs ...")
    configuration.train()
    learning._forget()                               # the next recommendation of this process uses them, too
    if output is not None:
        write(rows(tuned, names), output)
    found = effects(tuned)
    if found:
        say("On average, compared with the default value of a setting, which is one thread for the workers:")
        for word, holds in (("use", lambda x: x >= 1.05), ("avoid", lambda x: x <= 1 / 1.05), ("no matter", lambda x: 1 / 1.05 < x < 1.05)):
            if chosen := sorted((name for name in found if holds(found[name])), key=lambda x: -found[x]):
                say(f"  {word + ':':10} " + ", ".join(f"{name} ({found[name]:.2f}x)" for name in chosen))
    verdict = check(configuration.runs, tuned) if test else None
    if verdict:
        say(f"Check on databases that the model had not seen ({verdict['tasks']} tasks of at least {SHORT} s). Speed compared with "
            f"the default settings with one thread:\n  recommended before this tuning {verdict['before']:.2f}x, now {verdict['after']:.2f}x, and the best "
            f"measured settings {verdict['best']:.2f}x; {verdict['worse']} recommendations were more than 10% slower than the default")
    elif test:
        say("The recommendations could not be checked: this needs at least four databases and runs that are not too short.")
    say('Ready: atfpm.recommend(database, minSup=...) and atfpm.mine(database, ..., execution="auto") use what was learned.'
        if complete else "The time is over. The same command goes on where it stopped.")
    try:
        Client(timeout=10).afterExperiment()         # as after every experiment, if the user shares statistics
    except (OSError, ValueError):
        pass
    asking.done()
    return {"datasets": len(plan["datasets"]), "planned": len(datasets), "runs": len(tuned), "newRuns": new,
            "failed": sum(run["status"] != "ok" for run in tuned), "complete": complete, "effects": found, "check": verdict,
            "workers": plan["workers"], "experience": str(store.path)}


def save(database: FuzzyDatabase, neighbours: Neighbours | None, stem: str) -> None:
    """Write a database as ``stem.txt``, and the neighbours of its places as ``stem.neighbours.txt``."""
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    database.save(f"{stem}.txt")
    if neighbours is not None:
        text = "".join("\t".join([item, *sorted(others)]) + "\n" for item, others in neighbours.relation.items())
        writeSafely(Path(f"{stem}.neighbours.txt"), text.encode())


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    from atfpm.agent.__main__ import number
    plain = Options()
    parser = argparse.ArgumentParser(prog="atfpm-tune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    for name, kind, text in (
            ("datasets", int, "how many databases"), ("minTransactions", int, "size of the smallest database"),
            ("maxTransactions", int, "size of the largest database"), ("minItems", int, "fewest items"),
            ("maxItems", int, "most items"), ("maxEntries", int, "most fuzzy items in one database"),
            ("settings", int, "random execution settings for every task"), ("seconds", float, "limit of one run"),
            ("memoryMB", float, "limit of one run"), ("maxPatterns", int, "limit of one run"), ("seed", int, "another seed gives other databases")):
        add(f"--{name}", type=kind, default=getattr(plain, name), metavar="N", help=f"{text} (default: %(default)s)")
    add("--types", nargs="+", choices=list(TYPES), default=list(TYPES), help="types of databases (default: all)")
    add("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS), help="default: all")
    add("--patterns", type=int, nargs="+", default=list(plain.patterns), metavar="N",
        help="choose minSup so that about so many patterns are found (default: 100 1000 10000)")
    for name in THRESHOLDS:
        add(f"--{name}", type=number, nargs="+", metavar="VALUE", help="your own values instead of chosen ones")
    add("--workers", type=int, metavar="N", help="most threads (default: the free CPUs, at most 8)")
    add("--minutes", type=float, metavar="N", help="stop after this time; the same command goes on later")
    add("--keep", metavar="FOLDER", help="also write the databases as text files")
    add("--output", metavar="FILE", help="also write a table with one row per run (csv)")
    add("--no-check", action="store_true", help="do not test the recommendations on databases that are held out")
    add("--no-progress", action="store_true", help="show no progress bars")
    add("--plan", action="store_true", help="only show the databases that would be made")
    given = parser.parse_args(arguments)
    try:
        values = {name: getattr(given, name) for name in Options.__dataclass_fields__ if name != "thresholds"}
        options = Options(**{name: tuple(value) if isinstance(value, list) else value for name, value in values.items()},
                          thresholds={name: getattr(given, name) for name in THRESHOLDS if getattr(given, name)} or None)
        if given.plan:
            for dataset in describe(options):
                print(f"{dataset.name:42} {dataset.transactions:>9,} transactions {dataset.items:>4} items, about "
                      f"{dataset.length:g} per transaction; {', '.join(x for x in TYPES[dataset.type] if x in options.algorithms)}")
            return 0
        tune(options, keep=given.keep, output=given.output, test=not given.no_check, progress=False if given.no_progress else None,
             say=lambda text: print(text, flush=True))
    except ImportError as error:
        print(f'error: {error}; the models need: pip install "atfpm[agent]"', file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped; the same command goes on where it stopped", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
