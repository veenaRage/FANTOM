"""Transfer learning: what earlier datasets (the *sources*) teach about a new one (the *target*).

Three kinds of knowledge are transferred, and each can abstain, since a poor source is worse than none:

* :class:`PartitionTransfer`: membership functions, from attributes with a similar distribution;
* :class:`ThresholdTransfer`: the curve minSup -> number of patterns, which is learned on the sources and shifted by
  the error that each run on the target reveals;
* :class:`ExecutionTransfer`: which execution settings are fast, as a model of the sources (the prior) plus a Gaussian
  process of the errors of that model on the target (the adaptation from a few trial runs).
"""

import json
import math
import os
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit

from atfpm.agent.schema import canonical, encode
from atfpm.fuzzify.partition import Partition

LEVELS = np.linspace(0, 1, 21)
MACHINE = ("cpus", "load", "memoryGB")


# -- membership functions ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AttributeProfile:
    """A numeric attribute without its rows: name, unit, number of values, share of missing ones, and quantiles."""

    name: str
    unit: str
    count: int
    missing: float
    quantiles: tuple

    @classmethod
    def of(cls, name: str, values, unit: str = "") -> "AttributeProfile":
        """The profile of a column of numbers."""
        values = np.asarray(values, float).ravel()
        known = values[np.isfinite(values)]
        if not len(known):
            raise ValueError(f"{name} has no values")
        return cls(name, unit, len(known), 1 - len(known) / len(values), tuple(np.quantile(known, LEVELS).tolist()))


def attributeDistance(a: AttributeProfile, b: AttributeProfile) -> float:
    """Mean difference of the inner quantiles in interquartile ranges. Location and scale count only for one unit."""
    x, y = np.array(a.quantiles)[1:-1], np.array(b.quantiles)[1:-1]
    spread = lambda q: (q[14] - q[4]) or (q[-1] - q[0]) or 1.0
    if a.unit and a.unit == b.unit:
        return float(np.abs(x - y).mean() / max(spread(x), spread(y)))
    return float(np.abs((x - x[9]) / spread(x) - (y - y[9]) / spread(y)).mean())


class PartitionTransfer:
    """The partitions that a person gave or approved, with the profiles of their attributes, in a JSON file."""

    def __init__(self, path=None, maxDistance: float = 0.5):
        self.path, self.maxDistance, self.entries = Path(path) if path else None, maxDistance, []
        if self.path and self.path.exists():
            for entry in json.loads(self.path.read_text(encoding="utf-8")):
                self.entries.append((AttributeProfile(**entry["profile"] | {"quantiles": tuple(
                    entry["profile"]["quantiles"])}), Partition(**entry["partition"])))

    def learn(self, profile: AttributeProfile, partition: Partition) -> None:
        """Store a partition that a person gave or approved."""
        if (profile, partition) in self.entries:
            return
        self.entries.append((profile, partition))
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps([{"profile": asdict(p), "partition": asdict(q)} for p, q in self.entries],
                                            indent=1), encoding="utf-8")
            temporary.replace(self.path)

    def propose(self, profile: AttributeProfile) -> tuple[Partition, AttributeProfile, float] | None:
        """(partition, source, distance) from the nearest source, or None. With the same unit the boundaries keep their
        physical meaning; otherwise they move to the same quantiles of the target."""
        for gap, index in sorted((attributeDistance(profile, p), i) for i, (p, _) in enumerate(self.entries)):
            if gap > self.maxDistance:
                return None
            source, partition = self.entries[index]
            if profile.unit and profile.unit == source.unit:
                return partition, source, gap
            move = lambda x: float(np.interp(np.interp(x, source.quantiles, LEVELS), LEVELS, profile.quantiles))
            try:
                ends = [(move(b - w), move(b + w)) for b, w in zip(partition.bounds, partition.widths)]
                above = None if partition.above is None else min(partition.above, profile.quantiles[0])
                return Partition(partition.terms, [(a + b) / 2 for a, b in ends], [(b - a) / 2 for a, b in ends],
                                 above), source, gap
            except ValueError:                       # the target has too many equal values for these boundaries
                continue
        return None


# -- the models ----------------------------------------------------------------------------------------------------------
def _forest(x, y, weight=None):
    from sklearn.ensemble import ExtraTreesRegressor
    return Forest.of(ExtraTreesRegressor(200, min_samples_leaf=2, max_features=0.5, random_state=0, n_jobs=1).fit(
        x, y, sample_weight=weight))


@njit(cache=True)
def _descend(first, right, feature, threshold, value, x):
    found = np.empty((len(first), len(x)))
    for tree in range(len(first)):
        for row in range(len(x)):
            node = first[tree]
            while feature[node] >= 0:                # the left child follows its parent directly
                node = node + 1 if x[row, feature[node]] <= threshold[node] else first[tree] + right[node]
            found[tree, row] = value[node]
    return found


class Forest:
    """The trees of a trained forest as plain arrays, which can be stored and read without running foreign code."""

    NAMES = ("first", "right", "feature", "threshold", "value")

    def __init__(self, **arrays):
        self.arrays = {name: arrays[name] for name in self.NAMES}

    @classmethod
    def of(cls, model) -> "Forest":
        """The arrays of a forest of scikit-learn."""
        trees = [tree.tree_ for tree in model.estimators_]
        join = lambda get, kind: np.concatenate([get(tree) for tree in trees]).astype(kind)
        return cls(first=np.r_[0, np.cumsum([tree.node_count for tree in trees])[:-1]].astype(np.int64),
                   right=join(lambda t: t.children_right, np.int32), feature=join(lambda t: t.feature, np.int16),
                   threshold=join(lambda t: t.threshold, float), value=join(lambda t: t.value[:, 0, 0], float))

    def each(self, x) -> np.ndarray:
        """The prediction of every tree."""
        return _descend(*(self.arrays[name] for name in self.NAMES), np.ascontiguousarray(x, np.float32))


def _predict(forest, x):
    """Mean and standard deviation over the trees."""
    each = forest.each(np.asarray(x, np.float32))
    return each.mean(0), each.std(0)


def balance(groups) -> np.ndarray:
    """Every group counts the same, however many runs it has."""
    _, index, count = np.unique(np.array(groups), return_inverse=True, return_counts=True)
    return 1.0 / count[index]


class Similarity:
    """Whether a target resembles the sources: its distance to the nearest one, relative to the distances that are
    usual among the sources themselves."""

    def __init__(self, vectors, limit: float = 1.5, usual: float | None = None):
        self.vectors = np.unique(np.asarray(vectors, float), axis=0)
        self.scale = self.vectors.std(0)
        self.used = self.scale > 1e-9
        self.limit = limit
        z = self._z = self.vectors[:, self.used] / self.scale[self.used]
        if usual is not None:
            self.usual = usual
            return
        gaps = [np.partition(np.sqrt(((z - row) ** 2).mean(1)), 1)[1] for row in z] if len(z) > 1 else [0.0]
        self.usual = max(float(np.quantile(gaps, 0.95)), 1e-9)

    def novelty(self, target) -> float:
        """About 1 at the edge of the experience. A feature that never varied among the sources must not change."""
        target = np.asarray(target, float)
        if not np.allclose(target[~self.used], self.vectors[0][~self.used], atol=1e-6):
            return math.inf
        gap = np.sqrt(((self._z - target[self.used] / self.scale[self.used]) ** 2).mean(1)).min()
        return float(gap / self.usual)

    def knows(self, target) -> bool:
        """Whether the target is similar enough to the experience."""
        return self.novelty(target) <= self.limit


def vector(features: dict, without=MACHINE) -> list[float]:
    """The features as numbers in a fixed order."""
    from atfpm.agent.features import NAMES
    return [features[name] for name in NAMES if name not in without]


def usable(run: dict) -> bool:
    """Whether the models may learn from a run: one of ATFPM itself, whose result was not refuted."""
    return run.get("algorithm") in (None, "atfpm") and run.get("validation") != "failed"


class Stored:
    """A model that can be written to a file and read again. ``FORESTS`` and ``SIMILAR`` name its parts."""

    FORESTS: tuple = ()

    members = ()                                     # models of other computers, see :mod:`atfpm.agent.models`

    def novelty(self, target) -> float:
        """The distance of a task from the nearest experience, be it that of this model or of another computer; more than
        ``similarity.limit`` is unknown."""
        from atfpm.agent.models import LIMIT
        return min([self.similarity.novelty(target), *(m.novelty(target) / LIMIT * self.similarity.limit for m in self.members)])

    def joined(self, part: str, task, x, own):
        """Mean and deviation of the own prediction and those of other computers. Together these count at most as much as the
        own one, unless only they know such tasks."""
        found = [(weight, _predict(m.forests[part], x)) for m in self.members if (weight := m.weight(task)) > 0]
        if not found:
            return own
        total = sum(weight for weight, _ in found)
        known = self.similarity.knows(task[:self.similarity.vectors.shape[1]])
        found = [(weight / max(total, 1.0) if known else weight, each) for weight, each in found] + ([(1.0, own)] if known else [])
        total = sum(weight for weight, _ in found)
        mean = sum(weight * m for weight, (m, _) in found) / total
        square = sum(weight * (d**2 + m**2) for weight, (m, d) in found) / total
        return mean, np.sqrt(np.maximum(square - mean**2, 0))

    def save(self, path, fingerprint: str) -> None:
        """Write the model; ``fingerprint`` identifies the runs from which it was trained."""
        arrays = {"fingerprint": np.array(fingerprint), "ready": np.array(self.ready)}
        if self.ready:
            arrays |= {"limit": np.array(self.similarity.limit), "vectors": self.similarity.vectors,
                       "usual": np.array(self.similarity.usual)}
            arrays |= {f"{part}.{name}": array for part in self.FORESTS for name, array in self.part(part).arrays.items()}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        try:
            np.savez(temporary, **arrays)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, fingerprint: str):
        """The model in a file, or None if there is none or it was trained from other runs."""
        try:
            with np.load(path, allow_pickle=False) as file:
                if str(file["fingerprint"]) != fingerprint:
                    return None
                model = cls.__new__(cls)
                model.ready = bool(file["ready"])
                if model.ready:
                    model.similarity = Similarity(file["vectors"], float(file["limit"]), float(file["usual"]))
                    model.restore({part: Forest(**{name: file[f"{part}.{name}"] for name in Forest.NAMES})
                                   for part in cls.FORESTS})
                return model
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            return None


# -- thresholds -----------------------------------------------------------------------------------------------------------
class ThresholdTransfer(Stored):
    """Predicts log10(1 + number of patterns) from the features of a task, minSup included."""

    FORESTS = ("model",)

    def part(self, name: str) -> Forest:
        """A forest by its name."""
        return self.model

    def restore(self, forests: dict) -> None:
        """Take over the forests of a file."""
        self.model = forests["model"]

    def __init__(self, runs: list[dict], minTasks: int = 20):
        x, y, groups = self.samples(runs)
        self.ready = len(x) >= minTasks
        if self.ready:
            self.similarity = Similarity(x, limit=4.0)     # generous: a wrong curve costs runs, not correctness
            self.model = _forest(x, y, balance(groups))

    @staticmethod
    def samples(runs: list[dict]) -> tuple[list, list, list]:
        """(features, log10 numbers of patterns, sources), one of each for every task."""
        seen = {run["task"]: run for run in runs
                if usable(run) and run["patterns"] is not None and not run["features"]["coverage"]}
        return ([vector(run["features"]) for run in seen.values()], [math.log10(1 + run["patterns"]) for run in seen.values()],
                [run["source"] for run in seen.values()])

    def curve(self, tasks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """The predictions for one database at ascending thresholds; they never increase."""
        vectors = [vector(features) for features in tasks]
        mean, deviation = self.joined("model", vectors[len(vectors) // 2], vectors, _predict(self.model, vectors))
        return (np.minimum.accumulate(mean) + np.maximum.accumulate(mean[::-1])[::-1]) / 2, deviation


def searchThreshold(measure, low: int, high: int, bounds: tuple[float, float], grid=None, curve=None, rounds: int = 12):
    """Find an integer threshold in [``low``, ``high``] with a number of patterns within ``bounds``.

    ``measure(value)`` returns the number, or None if a limit was exceeded, which counts as too many. With a curve, the
    threshold at which it meets the target is tried. After each run the curve is corrected by the errors that the runs
    revealed, interpolated between them. Without a curve the threshold is halved, and then the middle of the bracket tried, until two
    runs enclose the target, and then the interpolation between the runs. Values outside the bracket are never tried,
    so that a wrong curve costs runs but cannot give a wrong answer. Returns (value or None, trail).
    """
    goal = (math.log10(1 + bounds[0]) + math.log10(1 + bounds[1])) / 2
    tooLow, tooHigh, seen, stopped, trail = low - 1, high + 1, {}, [], []
    fine = np.geomspace(max(low, 1), max(high, 2), 400)
    prior = None if curve is None else np.interp(np.log(fine), np.log(grid), curve)
    while len(trail) < rounds and tooHigh - tooLow > 1:
        # as long as nothing is known about low thresholds they are approached by halving, since they can explode
        value = round(math.sqrt(tooLow * tooHigh)) if tooLow >= low else min(tooHigh, high) // 2
        points = sorted(seen)
        enclosed = points and tooLow in seen and tooHigh in seen
        # every fourth run halves the bracket, so that a wrong curve cannot make the search creep
        if (prior is not None or enclosed) and len(trail) % 4 != 3:
            shape = np.zeros(len(fine)) if prior is None else prior
            at = lambda p: np.interp(math.log(p), np.log(fine), shape)
            errors = {p: seen[p] - at(p) for p in points}
            if prior is not None:                    # a stopped run says only that there are far more patterns
                errors |= {p: max(0.0, goal + 1 - at(p)) for p in stopped}
            if errors:
                known = sorted(errors)
                shape = shape + np.interp(np.log(fine), np.log(known), [errors[p] for p in known])
            gap = np.abs(shape - goal)
            guess = round(fine[np.flatnonzero(gap <= gap.min() + 0.02)[-1]])     # if in doubt, the stricter threshold
            if tooLow < guess < tooHigh:
                value = guess
        value = min(max(value, tooLow + 1), tooHigh - 1)
        number = measure(value)
        trail.append((value, number))
        if number is None:
            stopped.append(value)
        else:
            seen[value] = math.log10(1 + number)
            if bounds[0] <= number <= bounds[1]:
                return value, trail
        if number is None or number > bounds[1]:
            tooLow = value
        else:
            tooHigh = value
    return None, trail


# -- execution settings ---------------------------------------------------------------------------------------------------
class ExecutionTransfer(Stored):
    """Predicts log(cost of a setting / cost of the reference setting) of a task; the cost is seconds or memory.

    The reference is one thread with the default settings. A ratio is transferred, since it depends much less on the
    size of the data than the cost itself.
    """

    COSTS = ("seconds", "searchMemoryMB")
    FORESTS = (*COSTS, "reference")

    def part(self, name: str) -> Forest:
        """A forest by its name."""
        return self.seconds if name == "reference" else self.models[name]

    def restore(self, forests: dict) -> None:
        """Take over the forests of a file."""
        self.reference, self._machine = reference(), self.similarity.vectors.shape[1]
        self.models, self.seconds = {c: forests[c] for c in self.COSTS}, forests["reference"]

    def __init__(self, runs: list[dict], minTasks: int = 10):
        self.reference = reference()
        x, y, groups, vectors, base = self.samples(runs)
        self.ready = len(vectors) >= minTasks and all(x.values())
        if self.ready:
            self._machine = len(vectors[0]) - len(MACHINE)       # the features of the machine come last
            self.similarity = Similarity([v[:self._machine] for v in vectors])
            self.models = {c: _forest(x[c], y[c], balance(groups[c])) for c in self.COSTS}
            self.seconds = _forest(*zip(*base))

    @classmethod
    def samples(cls, runs: list[dict]) -> tuple[dict, dict, dict, list, list]:
        """For every cost the inputs, the logarithms of the relative costs and the sources; the features of the tasks that
        compare settings; and for all tasks the features with the logarithm of the runtime."""
        plain, tasks = reference(), {}
        for run in runs:
            if usable(run) and run["status"] in ("ok", "timeout", "memory"):
                tasks.setdefault(run["task"], []).append(run)
        x, y, groups = ({c: [] for c in cls.COSTS} for _ in range(3))
        vectors, base = [], []
        for members in tasks.values():
            anchors = [r for r in members if r["execution"] == plain and r["status"] == "ok"]
            if not anchors:
                continue
            base.append((vector(anchors[0]["features"], ()), math.log(np.median([r["seconds"] for r in anchors]))))
            if len(members) == len(anchors):         # tells how long a task takes, but compares no settings
                continue
            measured = {c: [r[c] for r in anchors if r[c]] for c in cls.COSTS}      # a direct call measures no memory
            anchor = {c: float(np.median(values)) for c, values in measured.items() if values}
            task = vector(anchors[0]["features"], ())
            vectors.append(task)
            for run in members:
                for c in anchor:
                    if run["status"] == "ok" and not run[c]:
                        continue
                    x[c].append(task + encode(run["execution"]))
                    groups[c].append(run["source"])
                    # of a run that a limit stopped, only a lower bound of the cost is known: it counts as 3 times
                    y[c].append(math.log(run[c] / anchor[c]) if run["status"] == "ok" else math.log(3))
        return x, y, groups, vectors, base

    def knows(self, features: dict) -> bool:
        """Whether the experience has a similar task."""
        return self.ready and self.novelty(vector(features)) <= self.similarity.limit

    def referenceSeconds(self, features: dict) -> float:
        """The predicted runtime of the reference setting."""
        return math.exp(float(_predict(self.seconds, [vector(features, ())])[0][0]))

    def predict(self, features: dict, settings: list[dict], cost: str = "seconds"):
        """Mean and deviation of the log cost of each setting, relative to the reference."""
        task = vector(features, ())
        x = [task + encode(s) for s in settings]
        return self.joined(cost, task, x, _predict(self.models[cost], x))

    def adapt(self, features: dict, settings: list[dict], observed: list[tuple[dict, float]], cost: str = "seconds"):
        """The prediction corrected by trial runs on the target: ``observed`` holds (setting, log ratio) pairs."""
        mean, deviation = self.predict(features, settings, cost)
        return residual(settings, mean, deviation, observed,
                        self.predict(features, [s for s, _ in observed], cost)[0] if observed else [])


def reference() -> dict:
    """The setting with which all others are compared."""
    return canonical({"workers": 1, "chunksPerWorker": 32, "join": "auto", "rowCost": 1.0, "gallop": 16,
                      "restingBound": True, "order": "support"})


def residual(settings, mean, deviation, observed, predicted, length: float = 1.0, noise: float = 0.05):
    """The posterior of ``mean`` + a Gaussian process of its errors (squared exponential kernel, fixed scales)."""
    if not observed:
        return mean, np.maximum(deviation, 0.02)
    scale = np.array([1.0, 2.0, 0.5, 0.5, 2.0, 2.0, 0.7, 1.0]) * length
    points, seen = np.array([encode(s) for s in settings]) / scale, np.array([encode(s) for s, _ in observed]) / scale
    errors = np.array([value for _, value in observed]) - np.asarray(predicted)
    amplitude = max(float(np.mean(errors**2)), float(np.mean(deviation**2)), 1e-4)
    kernel = lambda a, b: amplitude * np.exp(-0.5 * ((a[:, None] - b[None]) ** 2).sum(-1))
    inverse = np.linalg.inv(kernel(seen, seen) + noise**2 * np.eye(len(seen)))
    cross = kernel(points, seen)
    variance = np.maximum(amplitude - np.einsum("ij,jk,ik->i", cross, inverse, cross), 1e-6)
    return mean + cross @ inverse @ errors, np.sqrt(variance)


def expectedImprovement(mean, deviation, best: float) -> np.ndarray:
    """How much each setting is expected to improve on the ``best`` cost."""
    z = (best - mean) / deviation
    normal = np.exp(-z**2 / 2) / math.sqrt(2 * math.pi)
    cumulative = np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in z])
    return (best - mean) * cumulative + deviation * normal


def pareto(costs) -> list[int]:
    """The indices of the points that no other point dominates (smaller is better)."""
    costs = np.asarray(costs, float)
    if costs.ndim == 2 and costs.shape[1] == 2 and len(costs):       # one pass over the sorted points, without comparing all pairs
        points, index = np.unique(costs, axis=0, return_inverse=True)
        lowest = np.r_[np.inf, np.minimum.accumulate(points[:, 1])[:-1]]
        return np.flatnonzero((points[:, 1] < lowest)[index.ravel()]).tolist()
    return [i for i, c in enumerate(costs) if not ((costs <= c).all(1) & (costs < c).any(1)).any()]
