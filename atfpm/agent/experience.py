"""The experience repository: every measured run, successful or not, as the training data of the recommender."""

import contextlib
import datetime
import gzip
import json
import os
import sqlite3
from pathlib import Path

from atfpm.agent.hardware import hardware
from atfpm.engine.execution import optionalFeatures

JST = datetime.timezone(datetime.timedelta(hours=9), "JST")
PACKAGED = Path(__file__).with_name("experience.jsonl.gz")
COLUMNS = ("task", "source", "family", "parameters", "features", "execution", "status", "seconds", "cpuSeconds",
           "searchMemoryMB", "patterns", "digest", "message", "version", "time", "algorithm", "user", "chosenBy",
           "recommended", "accepted", "validation", "optional", "limits", "peakMemoryMB", "communicationMB", "energyJoule",
           "hardware", "algorithmName", "reserved")
JSON = ("parameters", "features", "execution", "chosenBy", "recommended", "optional", "limits", "hardware")
MEASURED = ("status", "seconds", "cpuSeconds", "searchMemoryMB", "peakMemoryMB", "communicationMB", "energyJoule", "patterns",
            "digest", "message")
OWN = "atfpm"                                        # the algorithm whose settings the agents choose


def home() -> Path:
    """The folder of ATFPM: ``$ATFPM_HOME``, or ``~/.cache/atfpm``."""
    return Path(os.environ.get("ATFPM_HOME", Path.home() / ".cache" / "atfpm"))


def allPackaged() -> list[dict]:
    """The runs that come with ATFPM."""
    if not PACKAGED.exists():
        return []
    with gzip.open(PACKAGED, "rt", encoding="utf-8") as file:
        return [dict.fromkeys(COLUMNS) | json.loads(line) for line in file]


class Experience:
    """An SQLite file on this computer. ``task`` identifies a database with its thresholds by a checksum, and
    ``source`` groups databases of the same origin, which must not be split between training and testing. ``family`` is
    the kind of patterns, such as ``periodic``, and ``parameters`` holds its thresholds as they were given.

    ``algorithmName`` is the function that was called, such as ``periodic`` or ``mineTopK``, or ``agent``.
    ``reserved`` is None for a run whose facts may be sent, ``model`` for one that only teaches the model that is sent, ``kept`` for
    one that was made while uploads were off, which does neither, and else the address
    of the server (or ``temporary``) to which temporary settings restrict it.
    ``user`` made the run, ``chosenBy`` says of every threshold and of the execution setting whether the user, the agent or
    an experiment chose it, ``recommended`` is what the agent proposed, and ``accepted`` whether the user agreed (None if
    nobody was asked). ``validation`` is the verdict of the independent check, ``optional`` tells which optional features
    were on, ``limits`` are those of
    the run, and ``hardware`` describes the computer. A value that is not known is None."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path else home() / "experience.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(f"CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, {', '.join(COLUMNS)})")
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")    # a file of an earlier version lacks some columns
            present = {column[1] for column in connection.execute("PRAGMA table_info(runs)")}
            for name in COLUMNS:
                if name not in present:
                    connection.execute(f"ALTER TABLE runs ADD COLUMN {name}")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def add(self, task: str, source: str, family: str, parameters: dict, features: dict, execution: dict,
            result: dict, *, algorithm: str = OWN, user: str | None = None, chosenBy: dict | None = None,
            recommended: dict | None = None, accepted: bool | None = None, limits: dict | None = None,
            optional: dict | None = None, algorithmName: str | None = None) -> int:
        """Store the measurements of one run, and return its number. A neighbourhood is no threshold and is not stored."""
        from atfpm.agent import VERSION
        from atfpm.agent.sharing import reservation
        thresholds = {name: value for name, value in parameters.items() if name != "neighbours" and value is not None}
        if optional is None and algorithm == OWN:
            optional = optionalFeatures(parameters | ({"neighbours": True} if features.get("spatial") else {}), execution)
        text = lambda value: None if value is None else json.dumps(value)
        values = {"reserved": reservation(self.path.parent), "algorithm": algorithm, "algorithmName": algorithmName, "user": user, "chosenBy": text(chosenBy), "recommended": text(recommended),
                  "accepted": accepted, "validation": None, "hardware": text(hardware()), "optional": text(optional), "limits": text(limits), "task": task, "source": source, "family": family, "parameters": json.dumps(thresholds),
                  "features": json.dumps(features), "execution": json.dumps(execution),
                  "version": VERSION, "time": datetime.datetime.now(JST).isoformat(timespec="seconds"),
                  **{name: result.get(name) for name in MEASURED}}
        with self._connect() as connection:
            return connection.execute(f"INSERT INTO runs ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                                      [values[name] for name in COLUMNS]).lastrowid

    def release(self, mark: str | None) -> None:
        """Give the ``mark`` of a new run to those that were made while uploads were off, and, if it is None, to those that only
        taught the model; those of temporary settings stay reserved."""
        with self._connect() as connection:
            connection.execute("UPDATE runs SET reserved = ? WHERE reserved = 'kept' OR reserved = 'model' AND ? IS NULL", [mark, mark])

    def restrict(self, numbers: list[int]) -> None:
        """Runs of temporary settings that were sent: nothing sends them again."""
        with self._connect() as connection:
            connection.executemany("UPDATE runs SET reserved = 'temporary' WHERE id = ?", [(n,) for n in numbers])

    def judge(self, number: int, validation: str) -> None:
        """Add the verdict of the independent check to a run."""
        with self._connect() as connection:
            connection.execute("UPDATE runs SET validation = ? WHERE id = ?", [validation, number])

    def merge(self, path: str | os.PathLike, user: str | None = None) -> int:
        """Add the runs of another file, such as that of a colleague, and return how many were new. The other file is only
        read. ``user`` names the person for runs that carry no name."""
        path = Path(path).resolve()
        if path == self.path.resolve():
            return 0
        with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30)) as other:
            present = {column[1] for column in other.execute("PRAGMA table_info(runs)")}
            if not {"task", "features", "execution"} <= present:
                raise ValueError(f"{path} holds no runs of ATFPM")
            rows = other.execute("SELECT " + ", ".join(name if name in present else "NULL" for name in COLUMNS)
                                 + " FROM runs ORDER BY id").fetchall()
        at = COLUMNS.index("user")
        rows = [row if row[at] else (*row[:at], user, *row[at + 1:]) for row in rows]
        late = COLUMNS.index("validation")           # may be added to a run after it was merged
        key = lambda row: (*row[:late], *row[late + 1:])
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            known = {key(row) for row in connection.execute(f"SELECT {', '.join(COLUMNS)} FROM runs")}
            new = [row for row in dict.fromkeys(rows) if key(row) not in known]
            connection.executemany(f"INSERT INTO runs ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})", new)
        return len(new)

    def users(self) -> dict[str, dict]:
        """For every user of this file: the runs, the failed ones, and the accepted and rejected recommendations."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT coalesce(user, 'unknown'), count(*), sum(status NOT IN ('ok', 'declined')), count(DISTINCT source), "
                "sum(accepted = 1), sum(accepted = 0) FROM runs GROUP BY 1 ORDER BY 1").fetchall()
        return {user: dict(zip(("runs", "failed", "datasets", "accepted", "rejected"), (x or 0 for x in row)))
                for user, *row in rows}

    def numbered(self, after: int = 0) -> list[tuple[int, dict]]:
        """The runs of this computer whose number is larger than ``after``, with their numbers."""
        with self._connect() as connection:
            rows = connection.execute(f"SELECT id, {', '.join(COLUMNS)} FROM runs WHERE id > ? ORDER BY id", [after]).fetchall()
        found = [(number, dict(zip(COLUMNS, row))) for number, *row in rows]
        return [(number, run | {name: None if run[name] is None else json.loads(run[name]) for name in JSON}
                 | {"accepted": None if run["accepted"] is None else bool(run["accepted"])}) for number, run in found]

    def runs(self, packaged: bool = True) -> list[dict]:
        """All runs: those that come with ATFPM, and those of this computer; without ``packaged`` only the latter."""
        own = [run for _, run in self.numbered()]
        if not packaged:
            return own
        from atfpm.agent.sharing import readSettings
        learnFrom = readSettings(self.path.parent)["learnFrom"]
        if learnFrom == "none":
            return []
        return allPackaged() + (own if learnFrom != "latest" else [])

    def members(self) -> list:
        """The models of other computers, if a server was used (see :mod:`atfpm.agent.models`)."""
        from atfpm.agent.sharing import downloaded
        return downloaded(self.path.parent)

    def export(self, path: str | os.PathLike) -> int:
        """Write the runs of this file, without times, messages and users, as compressed JSON lines."""
        runs = self.runs(packaged=False)
        with gzip.open(path, "wt", encoding="utf-8") as file:
            for run in runs:
                file.write(json.dumps({k: v for k, v in run.items() if k not in ("time", "message", "user", "reserved")}) + "\n")
        return len(runs)
