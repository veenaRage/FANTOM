"""What a client and a server exchange: models (see :mod:`atfpm.agent.models`) and, only if the user has given permission (see
:mod:`atfpm.privacy`), records of runs, reduced to plain facts and checked on both sides.

A record holds no rows, labels, file names, patterns, times or messages. The checksums that identify a task and a
database are replaced by keyed ones, so that nobody else can recognise a database by them.
"""

import gzip
import hashlib
import hmac
import json
import math
import re
import sys
from pathlib import Path

from atfpm import conf
from atfpm.agent.experience import OWN
from atfpm.agent.features import NAMES
from atfpm.agent.hardware import FIELDS as HARDWARE
from atfpm.agent.hardware import plain
from atfpm.agent.schema import COOCCURRENCE, REQUIRED, SPACE, canonical
from atfpm.conf.files import writeSafely  # noqa: F401 - also used by the client and the server

FIELDS = ("task", "source", "family", "parameters", "features", "execution", "status", "seconds", "cpuSeconds",
          "searchMemoryMB", "patterns", "version", "algorithm", "chosenBy", "recommended", "accepted", "validation", "optional",
          "limits", "peakMemoryMB", "communicationMB", "energyJoule", "hardware")
STATES = ("ok", "timeout", "memory", "patterns", "declined")
ORIGINS = ("default", "memory", "transfer", "transfer and trial runs", "language model")
ALGORITHMS = ("mine", "mineTopK", "mineCoverage", "agent", *REQUIRED)            # the values of algorithmName
DEFAULTS = {                                         # what the file SETTINGS holds
    "url": None, "connected": False, "upload": False, "download": True, "sentUpTo": 0, "salt": None, "model": None,
    "cafile": None, "insecure": False, "decided": False, "identityOf": None, "pauseUntil": 0, "downloadAfter": 0, "uploadAfter": 0,
    "record": None,                                  # keep the runs of direct calls; None: while a server is connected
    "learnFrom": "latest+local", "sendEvery": "call", "refreshHours": 24, "autoConfigure": False,
    "collectData": None,                             # whether the user allows to send facts about runs; None: not answered yet
    "ask": True, "modelFrom": 0, "modelRuns": 0, "modelAfter": 0, "modelKeys": []}        # the last model that was sent
THRESHOLDS = {*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"}
MODEL, SETTINGS = "shared.models.gz", "server.json"
CONSENT = 1                                          # the version of the question that the user has answered with yes
LARGEST = 64 * 2**20                                 # bytes of an answer of the server


def anonymous(run: dict, salt: str) -> dict:
    """The part of a run that may leave this computer."""
    keyed = lambda text: hmac.new(salt.encode(), str(text).encode(), hashlib.sha256).hexdigest()[:20]
    named = {"algorithmName": run["algorithmName"]} if run.get("algorithmName") else {}      # unknown for earlier runs
    return {name: run.get(name) for name in FIELDS} | named | {
        "algorithm": run.get("algorithm") or OWN, "task": keyed(run["task"]), "source": keyed(run["source"])}


def _state(folder) -> dict:
    try:
        found = json.loads((Path(folder) / SETTINGS).read_text(encoding="utf-8"))
        return DEFAULTS | found if isinstance(found, dict) else dict(DEFAULTS)
    except (OSError, ValueError):
        return dict(DEFAULTS)


_warned = set()


def readSettings(folder) -> dict:
    """The settings of transfer learning in a folder of ATFPM: those of the configuration (see :mod:`atfpm.conf`), and what the
    client remembers itself. A configuration with a mistake is reported, and then nothing is kept or exchanged."""
    from atfpm.agent import client as clients
    found = _state(folder)
    try:
        path = conf.permanentPath(folder)
        client = lambda values: {key: value for key, value in values.items() if key[0] == "client"}
        permanent, temporary = client(conf.read(path)) if path.exists() else {}, client(conf.temporary())
        if permanent:
            found |= conf.toClient(permanent, _plain(found), clients.DEFAULT) | {
                "decided": found["decided"] or not found["connected"] and bool(permanent.keys() - conf.PERSONAL)}
        found["temporary"] = bool(temporary)
        if temporary:
            url = found["url"]
            found |= conf.toClient(temporary, found, clients.DEFAULT) | {"decided": True}
            if found["url"] != url:                  # another server knows nothing of the usual one
                found |= {name: DEFAULTS[name] for name in REMEMBERED} | {
                    k: v for k, v in _state(placeOf(folder, found)).items() if k in REMEMBERED}
                found["elsewhere"] = True
        return found
    except (OSError, ValueError) as error:
        if str(error) not in _warned:
            _warned.add(str(error))
            print(f"atfpm: nothing is shared or kept, since the configuration has a mistake: {error}", file=sys.stderr)
        return dict(DEFAULTS) | {"decided": True, "record": False, "temporary": False}


REMEMBERED = ("sentUpTo", "salt", "model", "identityOf", "pauseUntil", "downloadAfter", "uploadAfter",
              "modelFrom", "modelRuns", "modelAfter", "modelKeys")


def _plain(state: dict) -> dict:
    """The defaults, or the settings of a file from before there was a configuration."""
    return DEFAULTS | {name: state[name] for name in conf.USER}


def placeOf(folder, settings: dict) -> Path:
    """The folder of the model and of what the client remembers: another one if temporary settings name another server."""
    if not settings.get("elsewhere") and not settings.get("temporary"):
        return Path(folder)
    usual = _usualUrl(folder)
    if settings["url"] in (None, usual):
        return Path(folder)
    return Path(folder) / "servers" / hashlib.sha256(settings["url"].encode()).hexdigest()[:16]


def _usualUrl(folder) -> str | None:
    path = conf.permanentPath(folder)
    return (conf.read(path) if path.exists() else {}).get(("client", "server")) or _state(folder)["url"]


def reservation(folder) -> str | None:
    """The mark of a run that is made now: see ``reserved`` in :class:`atfpm.agent.experience.Experience`."""
    from atfpm.agent.client import uploadsForbidden
    settings = readSettings(folder)
    shares = settings["connected"] and settings["upload"] and not uploadsForbidden()
    if settings["temporary"]:
        return settings["url"] if shares and settings["collectData"] else "temporary"
    return "kept" if not shares else None if settings["collectData"] else "model"


def validFeatures(features) -> bool:
    """Whether these are the numbers that describe a task, and nothing else."""
    return (isinstance(features, dict) and features.keys() == set(NAMES)
            and all(_number(x, -1e12, 1e12) for x in features.values()))


def validSettings(execution) -> bool:
    """Whether this is a complete execution setting."""
    return _settings(execution)


def key(record: dict) -> str:
    """The same for equal records."""
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _number(value, low=-math.inf, high=math.inf, whole=False) -> bool:
    return (isinstance(value, int if whole else (int, float)) and not isinstance(value, bool) and low <= value <= high
            and math.isfinite(value))


def _identifier(value) -> bool:
    return isinstance(value, str) and len(value) == 20 and set(value) <= set("0123456789abcdef")


def _name(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+_.-]{0,39}", value) is not None


def _table(value, good, most: int = 40) -> bool:
    return isinstance(value, dict) and len(value) <= most and all(_name(k) and good(v) for k, v in value.items())


def _thresholds(value) -> bool:
    return _table(value, lambda x: _number(x, 0, 1e15)) and value.keys() <= THRESHOLDS


def _settings(execution) -> bool:
    if not (isinstance(execution, dict) and execution.keys() == SPACE.keys() and _number(execution["workers"], 1, 4096, True)):
        return False
    if any(execution[name] is not None and execution[name] not in options
           for name, (options, _) in SPACE.items() if name != "workers") or canonical(execution) != execution:
        return False
    return not any(execution[name] is None and (condition is None or condition(execution))
                   for name, (_, condition) in SPACE.items())


def _hardware(value) -> bool:
    name = lambda x: isinstance(x, str) and plain(x) == x
    return value is None or isinstance(value, dict) and value.keys() == set(HARDWARE) and all(
        x is None or name(x) or _number(x, 0, 1e9) or isinstance(x, list) and len(x) <= 64 and all(map(name, x))
        for x in value.values())


def _decisions(record) -> bool:
    """Who chose what, what was recommended and accepted, and under which limits."""
    recommended, limits = record["recommended"], record["limits"]
    return ((record["chosenBy"] is None or _table(record["chosenBy"], lambda x: x in ("user", "agent", "experiment")))
            and (recommended is None or isinstance(recommended, dict)
                 and recommended.keys() == {"parameters", "execution", "origin"} and recommended["origin"] in ORIGINS
                 and _thresholds(recommended["parameters"]) and _settings(recommended["execution"]))
            and (record["accepted"] is None or isinstance(record["accepted"], bool))
            and record["validation"] in (None, "validated", "partial", "failed")
            and (record["optional"] is None or _table(record["optional"], lambda x: isinstance(x, bool)))
            and (limits is None or _table(limits, lambda x: x is None or _number(x, 0, 1e15))))


def valid(record) -> bool:
    """Whether a record has exactly the expected fields with possible values, so that the models can learn from it."""
    if not isinstance(record, dict) or record.keys() - {"algorithmName"} != set(FIELDS):
        return False
    if record.get("algorithmName", "mine") not in ALGORITHMS:
        return False
    features, execution, parameters = record["features"], record["execution"], record["parameters"]
    if not validFeatures(features):
        return False
    if not _name(record["algorithm"]) or not _decisions(record) or not _hardware(record["hardware"]) or not (
            parameters is None or _thresholds(parameters)):
        return False
    other = lambda x: x is None or isinstance(x, bool) or _number(x, -1e15, 1e15)
    if not (_settings(execution) if record["algorithm"] == OWN else _table(execution, other)):
        return False
    if not all(record[name] is None or _number(record[name], 0, 1e15)
               for name in ("peakMemoryMB", "communicationMB", "energyJoule")):
        return False
    if not (_identifier(record["task"]) and _identifier(record["source"]) and isinstance(record["version"], str)
            and len(record["version"]) <= 20 and record["family"] in (None, *REQUIRED)):
        return False
    costs = [record[name] for name in ("seconds", "cpuSeconds", "searchMemoryMB")]
    if record["status"] == "ok":
        if record["algorithm"] != OWN:               # another program may not measure everything
            return all(x is None or _number(x, 0, 1e15) for x in (record["patterns"], *costs))
        return (_number(record["patterns"], 0, 1e15, True) and _number(costs[0], 1e-9, 1e9) and (costs[2] is None or _number(costs[2], 1e-3, 1e9))
                and (costs[1] is None or _number(costs[1], 0, 1e12)))
    return record["status"] in STATES[1:] and record["patterns"] is None and costs == [None] * 3


def pack(lines) -> bytes:
    """Records as one JSON object per line, compressed. The same records give the same bytes."""
    return gzip.compress("".join(line + "\n" for line in lines).encode(), 6, mtime=0)


def unpack(data: bytes) -> list[dict]:
    """The valid records of :func:`pack`."""
    return [record for record in map(json.loads, gzip.decompress(data).splitlines()) if valid(record)]


def downloaded(folder) -> list:
    """The models of other computers that were downloaded last; those of this computer are left out."""
    from atfpm.agent import models
    settings = readSettings(folder)
    path = placeOf(folder, settings) / MODEL
    if settings["learnFrom"] == "none" or not path.exists():
        return []
    try:
        return [models.member(given) for given in models.unpack(path.read_bytes()) if models.key(given) not in settings["modelKeys"]]
    except (OSError, EOFError, ValueError):          # a damaged file; the next download replaces it
        return []
