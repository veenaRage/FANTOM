"""Transfer learning of the mining functions themselves, wherever they are called: a script, a notebook, or Colab.

    import atfpm
    atfpm.setTransferLearning(server="https://atfpm.example.org")
    atfpm.mine(database, 0.1)                        # its statistics are kept here, and teach the model that is sent
    atfpm.mine(database, 0.1, execution="auto")      # with the settings that earlier runs recommend
    atfpm.mine(database, 0.1, share=False)           # leaves no trace

The statistics of a run are facts such as the size of the data, the thresholds and the runtime, never rows, labels or patterns.
Recording takes place after a search and exchanging in the background; an error in either never reaches the caller.
"""

import atexit
import functools
import inspect
import os
import sys
import threading
import time
import urllib.parse
import warnings

from atfpm import asking, conf
from atfpm.conf import isLocal
from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.engine.search import MiningStopped

CONSTRAINTS = ("minSup", "minAllConf", "maxPer", "maxIAT", "minPS", "termsPerItem", "maxLength", "minRF", "minCS", "maxOR")
SHARE, FREE = 0.1, 2.0                               # recording may take 10% of the mining time, and 2 s besides
SHORTEST = 0.2                                       # seconds; the settings of a shorter run are not worth choosing
PAUSE = 60                                           # seconds between two exchanges of one process


# -- the settings ------------------------------------------------------------------------------------------------------------
def _address(server: str, insecure: bool) -> str:
    """A URL from a URL, a name or an IP address, each with or without a port."""
    if "://" in server:
        return server
    if server.count(":") > 1 and not server.startswith("["):         # an IPv6 address
        server = f"[{server}]"
    parts = urllib.parse.urlsplit("//" + server)
    if not parts.hostname:
        raise ValueError(f"{server!r} is no address of a server")
    scheme = "http" if insecure or isLocal(parts.hostname) else "https"
    return f"{scheme}://{parts.netloc}" + ("" if parts.port else ":8765")


def setTransferLearning(model: str | None = None, statistics: str | None = None, sendEvery: str | None = None,
                        server: str | None = None, *, token: str | None = None, certificate: str | None = None,
                        insecure: bool | None = None, refreshHours: float | None = None, autoConfigure: bool | None = None,
                        collectData: bool | None = None,
                        conf: str | os.PathLike | None = None, permanent: bool = True) -> dict:
    """Decide what the mining functions and the agents learn from, and what happens to the statistics of their runs.

    An argument that is not given keeps its value. Returns the settings, as :func:`transferLearning` does.

    Parameters
    ----------
    model : what the recommendations are learned from.
        ``"available"``: what is on this computer; nothing is downloaded.
        ``"latest"``: the newest model of the server, without the runs of this computer.
        ``"latest+local"``: the newest model of the server, updated with the runs of this computer.
        ``"none"``: nothing; default settings are used.
    statistics : what happens to the facts about every run.
        ``"server"``: kept on this computer, and the model that they teach is sent to the server; ``"local"``: only kept; ``"agents"``: only those of the
        agents are kept; ``"none"``: nothing is kept.
    sendEvery : when they are sent: ``"call"`` (soon after every run, in the background), ``"hour"``, ``"day"``, or
        ``"manual"``, which waits for :func:`syncTransferLearning`. They are always kept here at once.
    server : its URL, or its name or IP address. The port is 8765 unless it is given or a URL is used.
    token : the word that a group shares. It is used by this process and not stored.
    certificate : file with the certificate of a server that made its own.
    insecure : allow an unencrypted connection to another computer.
    refreshHours : how often to look for a newer model.
    autoConfigure : choose the execution settings of every run from what was learned, unless the call states them. They
        change the runtime and the memory, never the patterns. A run that is predicted to be short stays as it is.
    collectData : with ``statistics="server"``, allow to send also anonymous facts about every run, or forbid it. Nothing of this
        kind is sent without a yes; see :mod:`atfpm.privacy`.
    conf : a configuration file whose values are taken over; the other arguments win over it.
    permanent : write the decision into the configuration of this computer (see :mod:`atfpm.conf`), where it holds for all later
        programs; False uses it only until this process ends.
    """
    from atfpm import conf as configuration
    from atfpm.agent import client as clients
    from atfpm.agent.experience import home
    from atfpm.agent.sharing import readSettings
    given = {name: value for (section, name), value in (configuration.read(conf) if conf else {}).items() if section == "client"}
    if server:
        server = _address(server, bool(insecure))
    given |= {name: value for name, value in (
        ("model", model), ("statistics", statistics), ("sendEvery", sendEvery), ("server", server), ("insecure", insecure),
        ("certificate", None if certificate is None else os.path.abspath(certificate)), ("refreshHours", refreshHours),
        ("autoConfigure", autoConfigure), ("collectData", collectData)) if value is not None}
    settings = readSettings(home())
    now = {name: value for (_, name), value in configuration.fromClient(settings).items()}
    url = given.get("server") or now.get("server") or os.environ.get(clients.ADDRESS) or clients.DEFAULT
    fresh = not (settings["decided"] or settings["connected"]) or "server" in given and not settings["connected"]
    if fresh:                                        # the first decision, or a server is named: use it
        now |= {"model": "latest+local", "statistics": "server"} if url else {"model": "available", "statistics": "local"}
    now |= given
    if now["statistics"] == "server" or now["model"].startswith("latest"):
        if not url:
            raise ValueError("name a server, or use model='available' or 'none' with statistics='local' or 'none'")
        now["server"] = url
    values = configuration.check({("client", name): value for name, value in now.items()})
    if token is not None:
        os.environ[clients.TOKEN] = token
    if permanent:
        if settings["temporary"]:
            raise ValueError("temporary settings are in use; end them with atfpm.conf.use(), or give permanent=False")
        client = clients.Client(timeout=30)          # remembers up to which run was sent, before anything changes
        wasOff = not (client.settings["upload"] and client.settings["collectData"])
        configuration.change(configuration.permanentPath(home()), values)
        client = clients.Client(timeout=30)
        client._remember(decided=True, pauseUntil=0, downloadAfter=0, uploadAfter=0,
                         **({"sentUpTo": client._last()} if wasOff else {}))
    else:
        configuration.use(**{f"client.{name}": value for (_, name), value in values.items()})
        client = clients.Client(timeout=30)
    if client.settings["download"] and client.settings["connected"]:
        try:
            client.download()
            client._remember(downloadAfter=time.time() + 3600 * client.settings["refreshHours"])
        except clients.ServerError as error:
            warnings.warn(f"the newest model could not be downloaded, and will be later: {error}", stacklevel=2)
    _forget()
    return transferLearning()


def transferLearning() -> dict:
    """The settings of :func:`setTransferLearning` that are in force."""
    from atfpm.agent.client import uploadsForbidden
    from atfpm.agent.experience import home
    from atfpm.agent.sharing import readSettings
    found = readSettings(home())
    now = {name: value for (_, name), value in conf.fromClient(found).items()}
    if now["statistics"] == "server" and uploadsForbidden():
        now["statistics"] = "local"
    return {"model": now["model"], "statistics": now["statistics"], "sendEvery": now["sendEvery"],
            "server": now.get("server") if found["connected"] else None, "refreshHours": now["refreshHours"],
            "autoConfigure": now["autoConfigure"], "collectData": now.get("collectData"), "temporary": found["temporary"]}


def syncTransferLearning() -> dict:
    """Send what waits and fetch the newest models now, as far as the settings allow it. Raises
    :class:`atfpm.agent.client.ServerError` if the server cannot be reached."""
    from atfpm.agent.client import Client
    found = Client().sync()
    _forget()
    return found


def _finishTemporary() -> None:
    """Send the runs of temporary settings before these end, since nothing sends them later."""
    try:
        from atfpm.agent.client import Client
        client = Client(timeout=10)
        if client.settings["connected"] and client.settings["sendEvery"] != "manual":
            client.upload()
    except Exception:                                # noqa: BLE001 - mining does not depend on a server
        pass


# -- recommendations ------------------------------------------------------------------------------------------------------------
_cache, _cacheLock = {}, threading.Lock()


def _forget() -> None:
    with _cacheLock:
        _cache.clear()


def _configuration():
    """The models for the present experience; they are kept until another model arrives."""
    from atfpm.agent.agents import ConfigurationAgent
    from atfpm.agent.experience import Experience, home
    with _cacheLock:
        folder = home()
        if folder not in _cache:
            _cache[folder] = ConfigurationAgent(Experience(folder / "experience.sqlite"))
        return _cache[folder]


def _familyOf(database, parameters: dict, neighbours) -> str:
    """The family whose constraints these are."""
    if "minRF" in parameters:
        return "coverage"
    if neighbours is not None:
        return "georeferencedPeriodic" if "maxPer" in parameters else "georeferenced"
    return ("partiallyPeriodic" if "maxIAT" in parameters else "periodic" if "maxPer" in parameters else
            "correlated" if "minAllConf" in parameters else "segmentPeriodic" if database.kind is Kind.segmented else "frequent")


def _choose(features: dict, family: str, workers: int, objective: str, model=None, shortest: float = 0) -> dict:
    """From the models of this computer; from the server if scikit-learn is missing here; else the default."""
    from atfpm.agent.agents import OptimizationAgent
    from atfpm.agent.client import Client, ServerError
    from atfpm.agent.transfer import reference
    try:
        found = OptimizationAgent(_configuration(), payback=0, model=model).choose(
            features, objective, workers, family=family, shortest=shortest)
        return {name: found[name] for name in ("execution", "origin", "reason", "predictedSeconds")}
    except ImportError:
        try:
            return Client(timeout=10).recommend(features, family, workers, objective)
        except (ServerError, OSError, ValueError) as error:
            return {"execution": reference(), "origin": "default", "predictedSeconds": None, "reason":
                    f'the models need scikit-learn (pip install "atfpm[agent]") or a server, and {error}'}


def _habits(features: dict, family: str) -> dict:
    """How users of similar data set the optional constraints. This is information and never applied, since a constraint
    changes the patterns."""
    import numpy as np

    from atfpm.agent.schema import COOCCURRENCE, REQUIRED
    from atfpm.agent.transfer import MACHINE
    names = ("rows", "labels", "items", "termsPerItem", "rowLength", "rowLengthCv", "density", "supportGini", "supportEntropy",
             "meanDegree")
    assert not set(names) & set(MACHINE)
    tasks = {}
    for run in _configuration().runs:
        chosenBy = run["chosenBy"] or {}
        tried = any(who == "experiment" for name, who in chosenBy.items() if name != "execution")       # nobody's habit
        if run["parameters"] and run["family"] == family and chosenBy.get("minSup", "user") == "user" and not tried:
            tasks[run["task"]] = run
    if len(tasks) < 5:
        return {}
    runs = list(tasks.values())
    x = np.array([[run["features"][name] for name in names] for run in runs])
    gap = np.sqrt((((x - [features[name] for name in names]) / np.maximum(x.std(0), 0.1)) ** 2).mean(1))
    near = [runs[i] for i in np.argsort(gap)[:25] if gap[i] < 1]
    if len(near) < 5:
        return {}
    options = [n for n in ("maxLength",) if family == "coverage"] or [
        n for n in COOCCURRENCE if n not in (*REQUIRED[family], "neighbours")]
    found = {}
    for name in options:
        values = [run["parameters"][name] for run in near if run["parameters"].get(name) is not None]
        found[name] = {"usedBy": round(len(values) / len(near), 2)} | (
            {"median": float(np.median(values))} if values and name in ("minAllConf", "termsPerItem", "maxLength") else {})
    return found


def recommend(database: FuzzyDatabase, minSup=None, *, neighbours=None, workers: int | None = None, objective: str = "runtime",
              model=None, **parameters) -> dict:
    """The best optional settings for a task, learned from earlier runs on similar data.

    ``execution`` can be given to :func:`atfpm.mine`; it changes the runtime and the memory, never the patterns. ``origin``
    and ``reason`` tell where it comes from, and ``constraints`` how users of similar data set the optional constraints, which
    is for you to decide. ``parameters`` are those of the mining function, ``workers`` is the largest number of threads,
    ``objective`` is runtime, memory or balanced, and ``model`` an optional language model (see
    :mod:`atfpm.agent.providers`), which chooses among the best settings; it gets aggregates only.
    """
    from atfpm.agent import features as meta
    from atfpm.agent.schema import taskProblems, toExecution
    given = {name: value for name, value in (parameters | {"minSup": minSup}).items() if value is not None}
    family = _familyOf(database, given, neighbours)
    missing, problems = taskProblems(family, given | ({} if neighbours is None else {"neighbours": True}), database)
    if missing or problems:
        raise ValueError("; ".join([*problems, *(f"{name} is missing" for name in missing)]))
    found = meta.features(database, family, given, neighbours)
    choice = _choose(found, family, workers or meta.freeCpus(), objective, model)
    return choice | {"algorithm": family, "settings": choice["execution"], "execution": toExecution(choice["execution"]),
                     "constraints": _habits(found, family)}


# -- the exchange in the background ----------------------------------------------------------------------------------------------
class _Exchange:
    """One thread per process that talks to the server: at once after the first run, and then at most every minute."""

    def __init__(self):
        self._wake, self._closing, self._lock = threading.Event(), threading.Event(), threading.Lock()
        self._pending, self._thread = False, None

    def request(self) -> None:
        """There is something to exchange."""
        with self._lock:
            self._pending = True
            if self._thread is None or not self._thread.is_alive():          # also in the child of a fork
                if self._thread is None:
                    atexit.register(self.close)
                self._thread = threading.Thread(target=self._work, name="atfpm-transfer-learning", daemon=True)
                self._thread.start()
            self._wake.set()

    def _work(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._pending:                     # also what arrived during an exchange at the end of the program
                self._pending = False
                try:
                    from atfpm.agent.client import Client
                    if Client(timeout=10).afterExperiment():
                        _forget()
                except Exception:                    # noqa: BLE001 - mining does not depend on a server
                    pass
                if not self._closing.is_set():
                    break
            if self._closing.is_set():
                return
            self._closing.wait(PAUSE)
            if self._pending:
                self._wake.set()

    def close(self, seconds: float = 5) -> None:
        """Send what waits before the program ends, for a few seconds at most; the rest is sent the next time."""
        self._closing.set()
        self._wake.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(seconds)


_exchange = _Exchange()


# -- the mining functions ------------------------------------------------------------------------------------------------------
class _Budget:
    """Recording must stay cheap also in a program that mines thousands of small databases."""

    mining = recording = 0.0

    def allows(self) -> bool:
        """Whether recording has used little time so far, compared with the searches."""
        return self.recording < FREE + SHARE * self.mining


_budget, _state = _Budget(), {"warm": False, "warned": False}


def _quietly(function, *arguments):
    """The result, or None after an error, which is reported once."""
    try:
        return function(*arguments)
    except Exception as error:                       # noqa: BLE001 - the patterns matter, the statistics do not
        if not _state["warned"]:
            _state["warned"] = True
            print(f"atfpm: transfer learning was skipped: {type(error).__name__}: {error}", file=sys.stderr)
        return None


def _settings() -> dict:
    """The settings, after the server of the environment or the public one was introduced if nothing was decided."""
    from atfpm.agent import client as clients
    from atfpm.agent.experience import home
    from atfpm.agent.sharing import readSettings
    found = readSettings(home())
    recording = found["connected"] if found["record"] is None else found["record"]
    if not recording and not found["decided"] and (os.environ.get(clients.ADDRESS) or clients.DEFAULT):
        client = clients.Client()
        recording = client.introduce()               # the run after a notice is the first one that is recorded
        found = client.settings
    if found["connected"] and found["identityOf"] != found["url"]:
        clients.Client()                             # the configuration names a new server: only runs from now on are sent
    return found | {"recording": recording}


def _warmUp() -> None:
    """Compile the searches before anything is measured."""
    if not _state["warm"]:
        from atfpm.data.synthetic import randomDatabase
        from atfpm.engine.coverage import mineCoverage
        from atfpm.engine.search import mine
        small = randomDatabase(20, 3, temporal=True, seed=0)
        mine(small, 1, maxPer=100)
        mineCoverage(small, 0.1, 0.1, 0.5)
        _state["warm"] = True


def _record(name, database, parameters, neighbours, execution, result, limits, chosenBy, features) -> None:
    from atfpm.agent import features as meta
    from atfpm.agent.agent import currentUser
    from atfpm.agent.agents import taskId
    from atfpm.agent.experience import Experience
    from atfpm.agent.schema import canonical
    from atfpm.agent.transfer import reference
    family = _familyOf(database, parameters, neighbours)
    if family == "coverage":
        execution = reference() | {"workers": execution["workers"], "chunksPerWorker": 32}
    Experience().add(taskId(database, family, parameters, neighbours), "user-" + taskId(database, "", {}), family, parameters,
                     features or meta.features(database, family, parameters, neighbours), canonical(execution), result,
                     algorithmName=name, user=currentUser(), limits=limits,
                     chosenBy=dict.fromkeys(parameters, "user") | {"execution": chosenBy})


def shared(name: str):
    """Make a mining function take part in transfer learning. It gets the parameter ``share``, and ``execution="auto"``."""
    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*given, share: bool = True, **options):
            found = mining(*given, share=share, **options)
            if share:
                asking.done()
            return found

        def mining(*given, share, **options):
            settings = _quietly(_settings) if share else None
            settings = settings or {"recording": False, "autoConfigure": False}
            auto = options.get("execution") == "auto"
            if auto:
                del options["execution"]
            else:
                auto = settings["autoConfigure"] and not {"execution", "workers"} & options.keys()
            if not auto and not (settings["recording"] and _budget.allows()):
                return function(*given, **options)
            try:
                bound = signature.bind(*given, **options).arguments
            except TypeError:
                return function(*given, **options)   # which explains the mistake
            bound = bound | bound.pop("options", {})
            database, neighbours = bound.get("database"), bound.get("neighbours")
            parameters = {n: bound[n] for n in CONSTRAINTS if bound.get(n) is not None}
            if not isinstance(database, FuzzyDatabase) or not len(database.labels):
                return function(*given, **options)
            features = chosen = None
            if auto:
                features, chosen = _quietly(_configure, database, parameters, neighbours, options.get("workers")) or (None, None)
                if chosen:
                    options = options | ({"workers": chosen["workers"]} if "minRF" in parameters else
                                         {"execution": _toExecution(chosen)})
            if not settings["recording"]:
                return function(*given, **options)
            _quietly(_warmUp)
            limits = {"timeout": bound.get("timeout"), "maxPatterns": bound.get("maxPatterns")}
            by = "agent" if chosen else "user"
            began, cpu = time.perf_counter(), time.process_time()
            try:
                found = function(*given, **options)
            except MiningStopped as stopped:
                if stopped.workers:
                    result = {"status": "patterns" if "patterns" in str(stopped) else "timeout", "message": str(stopped)}
                    execution = _asDict(options.get("execution")) | {"workers": stopped.workers}
                    _finish(began, name, database, parameters, neighbours, execution, result, limits, by, features)
                raise
            result = {"status": "ok", "patterns": len(found), "seconds": found.runtime,
                      "cpuSeconds": time.process_time() - cpu, "communicationMB": 0.0,
                      "energyJoule": found.energy.measured}
            _finish(began, name, database, parameters, neighbours, found.execution, result, limits, by, features)
            return found

        more = [inspect.Parameter("share", inspect.Parameter.KEYWORD_ONLY, default=True, annotation=bool)]
        parts = list(signature.parameters.values())
        at = next((i for i, p in enumerate(parts) if p.kind is p.VAR_KEYWORD), len(parts))
        call.__signature__ = signature.replace(parameters=parts[:at] + more + parts[at:])
        return call
    return decorate


def _asDict(execution) -> dict:
    from dataclasses import asdict

    from atfpm.engine.execution import Execution
    return asdict(execution or Execution())


def _toExecution(settings: dict):
    from atfpm.agent.schema import toExecution
    return toExecution(settings)


def _configure(database, parameters, neighbours, workers):
    """(features, setting) for a task. The setting is None if the call should stay as it is: the run is short, or nothing better
    is known. The reference would be wrong then, since it has one thread and an ordinary call uses more for a large database."""
    from atfpm.agent import features as meta
    family = _familyOf(database, parameters, neighbours)
    features = meta.features(database, family, parameters, neighbours)
    found = _choose(features, family, workers or meta.freeCpus(), "runtime", shortest=SHORTEST)
    return features, None if found["origin"] == "default" else found["execution"]


def _finish(began, *facts) -> None:
    ended = time.perf_counter()
    _budget.mining += ended - began
    _quietly(_record, *facts)
    _budget.recording += time.perf_counter() - ended
    _exchange.request()
