"""The models that computers exchange: small decision trees that were trained on the runs of one computer, or of a server.

Transfer learning sends models, not data. A model holds the trees, the number of tasks behind them, and the mean and spread of the
features of these tasks, which tell for what data it is meant. Every value in a tree is a mean of at least :data:`LEAF` runs, and its
boundaries are drawn at random between the values that occurred. It holds no run, row, label, name, time or checksum. It is still a
summary of what somebody did, as every model is, and not a mathematical guarantee of anonymity.

Computers do not trust each other: :func:`member` checks every index of a tree before it is used, all models of others together never
count more than the own one, and no model can change patterns, only the choice of settings.
"""

import base64
import gzip
import hashlib
import io
import json
import math

import numpy as np

from atfpm.agent import transfer
from atfpm.agent.features import NAMES

FORMAT = 1
TREES, LEAF, DEPTH = 20, 3, 8                        # of a forest that is sent
TASKS = 20                                           # fewer tasks give no model, which would tell too much and teach too little
MOST, NODES = 64, 60_000                             # trees and nodes of a forest that is accepted
LIMIT = 2.0                                          # a model is used for tasks whose mean distance is below this
LARGEST = 64 * 2**20                                 # bytes of an unpacked file of models
TASK = len(NAMES) - len(transfer.MACHINE)            # features without those of the computer
KINDS = {"thresholds": {"model": TASK},              # kind -> forest -> number of its inputs
         "execution": {"seconds": len(NAMES) + 8, "searchMemoryMB": len(NAMES) + 8}}
TYPES = {"first": "<i4", "right": "<i4", "feature": "<i2", "threshold": "<f4", "value": "<f4"}
USED = {"first": np.int64, "right": np.int32, "feature": np.int16, "threshold": float, "value": float}


class Member:
    """A model of somebody else. It knows how close a task is to those that it learned from."""

    def __init__(self, kind: str, tasks: int, center, scale, forests: dict):
        self.kind, self.tasks, self.forests = kind, tasks, forests
        self.center, self.scale = np.asarray(center, float), np.maximum(np.asarray(scale, float), 0.05)

    def novelty(self, target) -> float:
        """The distance of a task from the mean of the tasks, in their spreads."""
        return float(np.sqrt((((np.asarray(target, float)[:TASK] - self.center) / self.scale) ** 2).mean()))

    def weight(self, target) -> float:
        """How much it counts for a task: more with many similar tasks, 0 if it does not know the kind of data."""
        return self.tasks / (self.tasks + 50) * max(0.0, 1 - self.novelty(target) / LIMIT)


def train(runs: list[dict]) -> list[dict]:
    """The models of these runs in the form that is sent; none for what fewer than :data:`TASKS` tasks tell about."""
    from sklearn.ensemble import ExtraTreesRegressor

    def grow(x, y, groups):
        found = transfer.Forest.of(ExtraTreesRegressor(TREES, min_samples_leaf=LEAF, max_depth=DEPTH, max_features=0.5, random_state=0,
                                                       n_jobs=1).fit(x, y, sample_weight=transfer.balance(groups)))
        return {name: base64.b64encode(found.arrays[name].astype(kind).tobytes()).decode() for name, kind in TYPES.items()}

    def describe(kind, vectors, forests):
        vectors = np.asarray(vectors, float)[:, :TASK]
        return {"kind": kind, "tasks": len(vectors), "center": vectors.mean(0).round(2).tolist(),
                "scale": vectors.std(0).round(2).tolist(), "forests": forests}
    found = []
    x, y, groups = transfer.ThresholdTransfer.samples(runs)
    if len(x) >= TASKS:
        found.append(describe("thresholds", x, {"model": grow(x, y, groups)}))
    x, y, groups, vectors, _ = transfer.ExecutionTransfer.samples(runs)
    if len(vectors) >= TASKS and all(x.values()):
        found.append(describe("execution", vectors, {cost: grow(x[cost], y[cost], groups[cost]) for cost in x}))
    return found


def _forest(given, inputs: int) -> transfer.Forest:
    """A checked forest. The search for a leaf reads the arrays without further checks, and must always end."""
    if not isinstance(given, dict) or given.keys() != TYPES.keys():
        raise ValueError("a forest lacks a part")
    arrays = {name: np.frombuffer(base64.b64decode(given[name], validate=True), kind).astype(USED[name])
              for name, kind in TYPES.items()}
    first, right, feature = arrays["first"], arrays["right"], arrays["feature"]
    size = len(right)
    if not (1 <= len(first) <= MOST and 1 <= size <= NODES and len(feature) == size == len(arrays["threshold"]) == len(arrays["value"])):
        raise ValueError("a forest has a wrong size")
    if first[0] != 0 or (np.diff(first) < 1).any() or first[-1] >= size or (feature >= inputs).any():
        raise ValueError("a forest has a wrong index")
    ends = np.r_[first[1:], size]
    lengths = ends - first
    place, length = np.arange(size) - np.repeat(first, lengths), np.repeat(lengths, lengths)
    inner = feature >= 0                             # both children come after their parent and lie in the same tree
    if not ((right[inner] > place[inner] + 1) & (right[inner] < length[inner])).all():
        raise ValueError("a tree has a wrong index")
    if not (np.isfinite(arrays["threshold"]).all() and (np.abs(arrays["value"]) <= 20).all()):
        raise ValueError("a tree has an impossible value")
    return transfer.Forest(**arrays)


def member(given) -> Member:
    """The model that was sent in the form of :func:`train`. Raises ValueError if anything is wrong with it."""
    try:
        if given.keys() != {"kind", "tasks", "center", "scale", "forests"} or given["forests"].keys() != KINDS[given["kind"]].keys():
            raise ValueError("a model lacks a part")
        numbers = [float(x) for name in ("center", "scale") for x in given[name]]
        if len(given["center"]) != TASK or len(given["scale"]) != TASK or not all(math.isfinite(x) and abs(x) < 1e9 for x in numbers):
            raise ValueError("a model has wrong features")
        if type(given["tasks"]) is not int or not TASKS <= given["tasks"] <= 10**7:
            raise ValueError("a model has too few tasks")
        return Member(given["kind"], given["tasks"], given["center"], given["scale"],
                      {name: _forest(given["forests"][name], inputs) for name, inputs in KINDS[given["kind"]].items()})
    except (AttributeError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"this is no model: {type(error).__name__}") from None


def key(given: dict) -> str:
    """The same for equal models."""
    return hashlib.sha256(json.dumps(given, sort_keys=True).encode()).hexdigest()[:20]


def pack(members: list[dict]) -> bytes:
    """A file of models. The same models give the same bytes."""
    return gzip.compress(json.dumps({"format": FORMAT, "members": members}, sort_keys=True).encode(), 6, mtime=0)


def unpack(data: bytes) -> list[dict]:
    """The correct models of a file. Raises ValueError, OSError or EOFError if it is no such file."""
    with gzip.open(io.BytesIO(data)) as file:
        text = file.read(LARGEST + 1)
    if len(text) > LARGEST:
        raise ValueError("the models are too large")
    found = json.loads(text)
    if not isinstance(found, dict) or found.get("format") != FORMAT or not isinstance(found.get("members"), list):
        raise ValueError("these are no models of this version")
    return [given for given in found["members"] if correct(given)]


def correct(given) -> bool:
    """Whether :func:`member` accepts it."""
    try:
        member(given)
    except ValueError:
        return False
    return True
