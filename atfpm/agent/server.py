"""The server of transfer learning: it collects the models of its clients, and hands them out together.

    python -m atfpm.agent.server --folder data                                        only for this computer
    python -m atfpm.agent.server --folder data --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem     for a group
    python -m atfpm.agent.server --folder data --public --behind-proxy                for everyone, behind a proxy with https
    python -m atfpm.agent.server --folder data --export model                         only write the models to a file

A group shares a token: the server and the clients read it from the environment variable ATFPM_SERVER_TOKEN. It is
compulsory if other computers can reach the server, except with ``--public``, which limits the uploads of each address.

``GET /status``, ``GET /models``, ``POST /models``, ``POST /runs``, ``POST /recommend`` and ``POST /rating`` are its addresses. Facts about
single runs are only accepted with the permission of the user. They are never handed out: the server trains a model on them, and hands
out that. ``/recommend`` takes the numbers that describe a task, and answers with the execution setting that all this recommends.

On a host whose disk is emptied at every start, such as a Space of Hugging Face, ``--persist`` names a folder that stays. Every
upload is written there before it is confirmed, and is read again at the next start, as are the trained models.

The runs are encrypted in the file ``pool.sqlite``. The secret key comes from ATFPM_SERVER_KEY or from ``--key-file``, which is
made at the first start. Keep a copy of the key in another place than the data: without it, nobody can read them again.
"""

import argparse
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import ssl
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from atfpm import conf
from atfpm.agent import models
from atfpm.agent.schema import REQUIRED
from atfpm.agent.sharing import CONSENT, _identifier, key, pack, unpack, valid, validFeatures, writeSafely
from atfpm.conf import isLocal

TOKEN, SECRET = "ATFPM_SERVER_TOKEN", "ATFPM_SERVER_KEY"
MOST, LONGEST = 2000, 16 * 2**20                     # runs and bytes of one upload
SENDERS, KEPT = 40, 1000                             # so many of the newest models are handed out, and kept
PARTS = 200                                          # so many files of uploads are joined at a start


def secretKey(path, folder) -> bytes:
    """The key of the stored runs, from the environment or from a file, which is made if it does not exist."""
    from cryptography.fernet import Fernet
    if text := os.environ.get(SECRET):
        return text.strip().encode()
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(Path(folder).resolve()):
        raise ValueError("keep the key in another folder than the data that it protects")
    if not path.exists():
        if (Path(folder) / "pool.sqlite").exists():
            raise ValueError(f"the key {path} of the stored runs is missing")
        writeSafely(path, Fernet.generate_key())
        print(f"made the key {path}; keep a copy of it in a safe place", file=sys.stderr)
    return path.read_bytes().strip()


class Pool:
    """The runs of all clients in an SQLite file, each encrypted (AES with a check of integrity). Equal records are kept once.

    capacity : no more runs than this are stored.
    newest : the model of the server learns from so many runs, the newest ones.
    pause : seconds between two trainings of this model, which is also the time until a new model of a client is handed out.
    persist : a folder that survives a restart if ``folder`` does not. Every upload becomes one file there, which is written
        as a whole and never changed, so that any kind of storage will do.
    """

    def __init__(self, folder, secret: bytes, capacity: int = 1_000_000, newest: int = 20_000, persist=None, pause: float = 0):
        from cryptography.fernet import Fernet, InvalidToken
        self.capacity, self.newest, self.pause, self._secret = capacity, newest, pause, secret
        try:
            self._cipher = Fernet(secret)
        except ValueError as error:
            raise ValueError("this is no key of a server") from error
        self.path = Path(folder) / "pool.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock, self._writing, self._state, self._model = threading.Lock(), threading.Lock(), None, (b"", "")
        self._shared, self._sharedState, self._sharedAt, self._training = None, None, 0.0, threading.Lock()
        with self._open() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, key TEXT UNIQUE, record BLOB)")
            connection.execute("CREATE TABLE IF NOT EXISTS proof (value BLOB)")
            proof = connection.execute("SELECT value FROM proof").fetchone()
            if proof is None:
                connection.execute("INSERT INTO proof VALUES (?)", [self._cipher.encrypt(b"atfpm")])
        os.chmod(self.path, 0o600)
        try:
            self._cipher.decrypt(proof[0] if proof else self._cipher.encrypt(b""))
        except InvalidToken as error:
            raise ValueError("the stored runs were encrypted with another key") from error
        self.persist = Path(persist) if persist else None
        if self.persist:
            self._restore()

    def _restore(self) -> None:
        """Read the uploads of earlier starts, and join their files if there are many."""
        from cryptography.fernet import InvalidToken
        folder = self.persist / "runs"
        folder.mkdir(parents=True, exist_ok=True)
        files, damaged, good = sorted(folder.glob("*.jsonl")), 0, 0
        with self._open() as connection:
            for file in files:
                rows = []
                for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        name, text = json.loads(line)
                        self._cipher.decrypt(text.encode())
                        rows.append((name, text.encode()))
                    except (ValueError, TypeError, AttributeError, InvalidToken):
                        damaged += 1                 # e.g. the end of a file that was not written completely
                good += len(rows)
                connection.executemany("INSERT OR IGNORE INTO runs (key, record) VALUES (?, ?)", rows)
            if damaged and not good:
                raise ValueError(f"the runs in {folder} were encrypted with another key")
            if damaged:
                print(f"warning: {damaged} damaged runs in {folder} were left out", file=sys.stderr)
            everything = connection.execute("SELECT key, record FROM runs ORDER BY id").fetchall()
        if len(files) > PARTS or everything and not files:
            self._keep(everything)
            for file in files if not damaged else ():
                file.unlink()

    def _keep(self, rows) -> None:
        """Write one file of uploads; it is complete when this returns."""
        path = self.persist / "runs" / f"{time.time_ns():020d}-{secrets.token_hex(4)}.jsonl"
        with open(path, "x", encoding="utf-8") as file:
            file.writelines(json.dumps([name, text.decode()]) + "\n" for name, text in rows)
            file.flush()
            os.fsync(file.fileno())

    def store(self, name: str, data: bytes) -> None:
        """Keep a file of the server itself, such as a trained model, encrypted."""
        writeSafely((self.persist or self.path.parent) / f"{name}.enc", self._cipher.encrypt(data))

    def stored(self, name: str) -> bytes | None:
        """The content of a file of :meth:`store`, or None."""
        from cryptography.fernet import InvalidToken
        try:
            return self._cipher.decrypt(((self.persist or self.path.parent) / f"{name}.enc").read_bytes())
        except (OSError, InvalidToken):
            return None

    def _name(self, record: dict) -> str:
        """Finds an equal record, but tells nothing without the key."""
        return hmac.new(self._secret, key(record).encode(), hashlib.sha256).hexdigest()

    @contextlib.contextmanager
    def _open(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add(self, records: list) -> dict:
        """Store the valid records, and count them. They are safe when this returns; if it raises, none was stored."""
        good = [record for record in records if valid(record)]
        with self._writing, self._open() as connection:
            free = max(0, self.capacity - connection.execute("SELECT count(*) FROM runs").fetchone()[0])
            rejected, good, full = len(records) - len(good), good[:free], len(good[free:])
            new = {self._name(record): record for record in good}
            new = {name: record for name, record in new.items()
                   if not connection.execute("SELECT 1 FROM runs WHERE key = ?", [name]).fetchone()}
            rows = [(name, self._cipher.encrypt(json.dumps(record, sort_keys=True).encode())) for name, record in new.items()]
            if rows and self.persist:
                self._keep(rows)
            connection.executemany("INSERT OR IGNORE INTO runs (key, record) VALUES (?, ?)", rows)
            stored = len(rows)
        return {"stored": stored, "known": len(good) - stored, "rejected": rejected} | ({"full": full} if full else {})

    # -- the models of the clients --------------------------------------------------------------------------------------------
    @property
    def _place(self) -> Path:
        return (self.persist or self.path.parent) / "models"

    def _files(self) -> list[Path]:
        """The models of the clients, the newest first."""
        found = []
        for path in self._place.glob("*.enc"):
            with contextlib.suppress(OSError):       # removed meanwhile
                found.append((-path.stat().st_mtime_ns, path.name, path))
        return [path for *_, path in sorted(found)]

    def addModel(self, sender: str, members: list[dict]) -> None:
        """Keep the models of a client instead of its earlier ones."""
        with self._writing:
            writeSafely(self._place / f"{sender}.enc", self._cipher.encrypt(json.dumps(members).encode()))
            for path in self._files()[KEPT:]:
                path.unlink(missing_ok=True)

    def senders(self) -> int:
        """The number of clients whose models are kept."""
        return len(self._files())

    def members(self) -> list[dict]:
        """The newest models of the clients, in an order that tells nothing about them."""
        from cryptography.fernet import InvalidToken
        found = []
        for path in self._files()[:SENDERS]:
            with contextlib.suppress(OSError, ValueError, InvalidToken):
                found += json.loads(self._cipher.decrypt(path.read_bytes()))
        return sorted(found, key=models.key)

    def version(self) -> str:
        """Changes with the runs and the models."""
        state = [self.collected()[1], *(f"{path.name}{path.stat().st_mtime_ns}" for path in self._files()[:SENDERS])]
        return hashlib.sha256(json.dumps(state).encode()).hexdigest()[:16]

    def model(self) -> tuple[bytes, str]:
        """What is handed out, and its version: the models of the clients, and that of the server, which learns from the runs."""
        with self._training:
            state = self.version()
            if self._shared is None or state != self._sharedState and time.monotonic() >= self._sharedAt + self.pause:
                own = []
                if records := unpack(self.collected()[0]):
                    with contextlib.suppress(ImportError):       # without scikit-learn only those of the clients
                        own = models.train(records)
                data = models.pack(own + self.members())
                self._shared, self._sharedState = (data, hashlib.sha256(data).hexdigest()[:16]), state
                self._sharedAt = time.monotonic()
            return self._shared

    # -- ratings ---------------------------------------------------------------------------------------------------------------
    def rate(self, rating: int, version: str) -> None:
        """Count a rating of a version of ATFPM."""
        with self._writing:
            found = self.ratings()
            counts = found.setdefault(version if version in found or len(found) < 1000 else "other", {})
            counts[str(rating)] = counts.get(str(rating), 0) + 1
            self.store("ratings", json.dumps(found).encode())

    def ratings(self) -> dict[str, dict[str, int]]:
        """version -> rating -> how often it was given"""
        return json.loads(self.stored("ratings") or b"{}")

    def collected(self) -> tuple[bytes, str]:
        """The packed records and their version; packed again only after a change. They are not handed out."""
        with self._lock:
            with self._open() as connection:
                state = connection.execute("SELECT count(*), max(id) FROM runs").fetchone()
                if state != self._state:
                    rows = connection.execute("SELECT record FROM runs ORDER BY id DESC LIMIT ?", [self.newest])
                    data = pack(sorted(self._cipher.decrypt(text).decode() for text, in rows))
                    self._state, self._model = state, (data, hashlib.sha256(data).hexdigest()[:16])
            return self._model

    def size(self) -> int:
        """The number of runs."""
        with self._open() as connection:
            return connection.execute("SELECT count(*) FROM runs").fetchone()[0]


class Adviser:
    """Chooses execution settings from the pooled runs. The models are trained in the background, after runs have arrived but
    at most once in ``pause`` seconds; they are stored, so that a restart does not train them again."""

    NAMES = ("thresholds.npz", "execution.npz")

    def __init__(self, pool: Pool, pause: float = 600):
        self.pool, self.pause, self._agent, self._version = pool, pause, None, None
        self._folder = tempfile.TemporaryDirectory(prefix="atfpm-models-")
        self.path = Path(self._folder.name) / "experience.sqlite"        # the models are placed next to it
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)

    def runs(self) -> list[dict]:
        """What the models learn from: the runs that come with ATFPM, and those of the pool."""
        from atfpm.agent.experience import COLUMNS, allPackaged
        return allPackaged() + [dict.fromkeys(COLUMNS) | record for record in unpack(self._data)]

    def members(self) -> list:
        """The models of the clients."""
        return [models.member(given) for given in self.pool.members()]

    def refresh(self) -> bool:
        """Train the models if runs or models have arrived; those that are stored are used if they fit."""
        from atfpm.agent.agents import ConfigurationAgent
        self._data, version = self.pool.collected()[0], self.pool.version()
        if version == self._version:
            return False
        for name in self.NAMES if self._agent is None else ():
            if data := self.pool.stored(name):
                writeSafely(self.path.with_name(name), data)
        before = {name: self._read(name) for name in self.NAMES}
        agent = ConfigurationAgent(self)
        agent.thresholds, agent.execution            # noqa: B018 - loaded, or trained now
        self._agent, self._version = agent, version
        for name in self.NAMES:
            if (data := self._read(name)) and data != before[name]:
                try:
                    self.pool.store(name, data)
                except OSError as error:             # they are in use nevertheless, and trained again after a restart
                    print(f"error: storing {name}: {error}", file=sys.stderr, flush=True)
        return True

    def _read(self, name: str) -> bytes | None:
        path = self.path.with_name(name)
        return path.read_bytes() if path.exists() else None

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh()
            except Exception as error:               # noqa: BLE001 - the server goes on with the earlier models
                print(f"error: training: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            self._stop.wait(self.pause)

    def start(self) -> None:
        """Begin to train in the background."""
        self._thread.start()

    def stop(self) -> None:
        """End the training after the present one."""
        self._stop.set()

    def __call__(self, question: dict) -> dict | None:
        """The recommendation for a task, or None as long as there is no model. A wrong question raises ValueError."""
        from atfpm.agent.agents import OptimizationAgent
        if not (isinstance(question, dict) and question.keys() == {"features", "family", "maxWorkers", "objective"}
                and validFeatures(question["features"]) and question["family"] in tuple(REQUIRED)
                and type(question["maxWorkers"]) is int and 1 <= question["maxWorkers"] <= 4096
                and question["objective"] in ("runtime", "memory", "balanced")):
            raise ValueError("expected features, family, maxWorkers and objective")
        if self._agent is None:
            return None
        found = OptimizationAgent(self._agent).choose(question["features"], question["objective"], question["maxWorkers"],
                                                      family=question["family"])
        return {name: found[name] for name in ("execution", "origin", "reason", "predictedSeconds")}


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ATFPM transfer-learning server</title><body style="font:16px/1.6 system-ui;max-width:40rem;margin:3rem auto;padding:0 1rem">
<h1>ATFPM transfer-learning server</h1><p>It holds the models of {models} computers, and facts about {runs} runs of fuzzy pattern mining
whose users have allowed it: the size of the data, the thresholds, the runtime and the memory. It hands out models only, and it never
receives rows, labels, file names or patterns.</p>
<p>Uploads are {uploads}. See <a href="https://github.com/veenaRage/atfpm">ATFPM</a> for how to use it.</p></body></html>"""


class Handler(BaseHTTPRequestHandler):
    """``GET`` for /, /status and /models; ``POST`` for /models, /runs, /recommend and /rating."""

    timeout = 30
    server_version, sys_version = "atfpm", ""

    def _answer(self, code: int, body: bytes = b"", kind: str = "application/json", **headers):
        self.send_response(code)
        for name, value in headers.items():
            self.send_header(name, value)
        if code != 304:
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, value: dict):
        self._answer(code, json.dumps(value).encode())

    def _address(self) -> str:
        if self.server.behindProxy:                  # the last entry is the one that the proxy itself has added
            return self.headers.get("X-Forwarded-For", "").rpartition(",")[2].strip() or self.client_address[0]
        return self.client_address[0]

    def log_message(self, *_):
        """Keep no log, since it would hold the addresses of the clients."""

    def _allowed(self) -> bool:
        token = self.server.token
        if not token or hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
            return True
        self._json(401, {"error": "the token is missing or wrong"})
        return False

    def do_GET(self):
        """Hand out the models, or a summary."""
        if self.path.partition("?")[0] == "/" and not self.server.token:
            page = PAGE.replace("{runs}", f"{self.server.pool.size():,}").replace("{models}", f"{self.server.pool.senders():,}").replace(
                "{uploads}", "on" if self.server.uploads else "off")
            return self._answer(200, page.encode(), "text/html; charset=utf-8")
        if not self._allowed():
            return
        if self.path not in ("/models", "/status"):
            return self._json(404, {"error": "unknown address"})
        data, version = self.server.pool.model()
        if self.path == "/status":
            self._json(200, {"runs": self.server.pool.size(), "senders": self.server.pool.senders(), "model": version,
                             "uploads": self.server.uploads, "ratings": self.server.pool.ratings()})
        elif self.headers.get("If-None-Match") == f'"{version}"':
            self._answer(304, ETag=f'"{version}"')
        else:
            self._answer(200, data, "application/gzip", ETag=f'"{version}"')

    def do_POST(self):
        """Accept models, runs and ratings, if the server takes uploads, and answer questions."""
        if not self._allowed():
            return
        asked = self.path == "/recommend"
        if self.path not in ("/runs", "/models", "/rating") and not asked:
            return self._json(404, {"error": "unknown address"})
        if not asked and not self.server.uploads:
            return self._json(403, {"error": "this server accepts no uploads"})
        if not (self.server.questions if asked else self.server.limiter)(self._address()):
            return self._json(429, {"error": "too many requests from this address; try again in an hour"})
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > LONGEST:
            return self._json(413, {"error": f"an upload needs a length of at most {LONGEST} bytes"})
        if asked:
            return self._recommend(int(length))
        try:
            given = json.loads(self.rfile.read(int(length)))
            store = {"/runs": self._runs, "/models": self._models, "/rating": self._rating}[self.path](given)
        except PermissionError as error:
            return self._json(403, {"error": str(error)})
        except (ValueError, KeyError, TypeError, RecursionError):
            return self._json(400, {"error": {"/runs": f"expected at most {MOST} runs", "/models": "expected correct models and their sender",
                                              "/rating": "expected a rating from 1 to 5 and a version"}[self.path]})
        try:
            answer = store()
        except (OSError, sqlite3.Error) as error:    # the client sends it again
            print(f"error: storing: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            return self._json(503, {"error": "it could not be stored; try again later"})
        self._json(200, answer or {"stored": 1})

    def _runs(self, given):
        """What stores facts about runs. Versions that did not ask the user do not name a permission."""
        runs = given["runs"]
        if not isinstance(runs, list) or len(runs) > MOST:
            raise ValueError
        if given.get("consent") != CONSENT:
            raise PermissionError("facts about runs need the permission of the user; please update ATFPM")
        return lambda: self.server.pool.add(runs)

    def _models(self, given):
        sender, members = given["sender"], given["members"]
        if not _identifier(sender) or not isinstance(members, list) or not 1 <= len(members) <= len(models.KINDS) \
                or len({models.member(m).kind for m in members}) < len(members):
            raise ValueError
        return lambda: self.server.pool.addModel(sender, members)

    def _rating(self, given):
        rating, version = given["rating"], given["version"]
        if given.keys() != {"rating", "version"} or type(rating) is not int or not 1 <= rating <= 5 \
                or not re.fullmatch(r"[0-9A-Za-z.+]{1,30}", version):
            raise ValueError
        return lambda: self.server.pool.rate(rating, version)

    def _recommend(self, length: int):
        try:
            if length > 20_000:
                raise ValueError("the question is too long")
            answer = self.server.adviser and self.server.adviser(json.loads(self.rfile.read(length)))
        except (ValueError, RecursionError) as error:
            return self._json(400, {"error": str(error)[:200]})
        if not answer:
            return self._json(503, {"error": "the models are not trained yet"})
        self._json(200, answer)


class Limiter:
    """At most ``most`` requests per hour from one address. The addresses are only kept in memory."""

    def __init__(self, most: int):
        self.most, self._hour, self._seen, self._lock = most, 0, {}, threading.Lock()

    def __call__(self, address: str) -> bool:
        """Count an upload, and return whether it is still allowed."""
        with self._lock:
            hour = int(time.time() // 3600)
            if hour != self._hour:
                self._hour, self._seen = hour, {}
            self._seen[address] = self._seen.get(address, 0) + 1
            return self._seen[address] <= self.most


class Server(ThreadingHTTPServer):
    """``Server(Pool(folder, secret)).serve_forever()``; port 0 takes a free one."""

    daemon_threads = True

    def __init__(self, pool: Pool, host: str = "127.0.0.1", port: int = 8765, token: str | None = None, uploads: bool = True,
                 cert=None, key=None, public: bool = False, behindProxy: bool = False, hourly: int = 120, adviser: Adviser | None = None):
        if not isLocal(host) and not token and not public:
            raise ValueError(f"other computers can reach {host}: set a token in {TOKEN}, or use --public")
        self.pool, self.token, self.uploads = pool, None if public else token, uploads
        self.behindProxy, self.adviser = behindProxy, adviser
        self.limiter, self.questions = Limiter(hourly), Limiter(10 * hourly)
        super().__init__((host, port), Handler)
        if cert:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)       # the handshake waits for the thread of the request
            self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)

    def handle_error(self, request, client_address):
        """Report an error without the address of the client; a broken connection is not worth a report."""
        error = sys.exc_info()[1]
        if not isinstance(error, OSError):
            print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)


def configured(path=None) -> dict:
    """The settings of the section [server] by the names of the command line."""
    values = conf.read(path) if path else conf.inForce()
    names = {"behindProxy": "behind_proxy", "keyFile": "key_file", "tlsCert": "tls_cert", "tlsKey": "tls_key"}
    found = {names.get(name, name): value for (section, name), value in values.items() if section == "server"}
    for name in ("uploads", "recommendations"):
        if name in found:
            found[f"no_{name}"] = not found.pop(name)
    return found


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m atfpm.agent.server", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default="atfpm-server", help="where the runs are kept (default: %(default)s)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen to; 0.0.0.0 for all (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-uploads", action="store_true", help="hand out the models, but accept nothing")
    parser.add_argument("--public", action="store_true", help="everyone may take part, without a token")
    parser.add_argument("--behind-proxy", action="store_true", help="a proxy names the client in X-Forwarded-For")
    parser.add_argument("--key-file", default="~/.config/atfpm/server.key", help="key of the stored runs (default: %(default)s)")
    parser.add_argument("--tls-cert", metavar="FILE", help="certificate, for https")
    parser.add_argument("--tls-key", metavar="FILE", help="private key of the certificate")
    parser.add_argument("--export", metavar="FILE", help="write the models to a file and end, e.g. for a static website")
    parser.add_argument("--persist", metavar="FOLDER", help="a folder that survives a restart, if that of --folder does not")
    parser.add_argument("--hourly", type=int, default=120, help="uploads per hour from one address (default: %(default)s)")
    parser.add_argument("--no-recommendations", action="store_true", help="train no models and answer no /recommend")
    parser.add_argument("--conf", metavar="FILE", help="read the [server] settings of this file instead of those of the permanent "
                        "configuration; what the command line states wins")
    given, _ = parser.parse_known_args(arguments)
    try:
        parser.set_defaults(**configured(given.conf))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    options = parser.parse_args(arguments)
    try:
        pool = Pool(options.folder, secretKey(options.key_file, options.folder), persist=options.persist, pause=600)
        if options.export:
            writeSafely(Path(options.export), pool.model()[0], 0o644)
            print(f"wrote the models to {options.export}")
            return 0
        server = Server(pool, options.host, options.port, os.environ.get(TOKEN), not options.no_uploads, options.tls_cert,
                        options.tls_key, options.public, options.behind_proxy, options.hourly,
                        None if options.no_recommendations else Adviser(pool))
    except ImportError:
        print('error: the server needs: pip install "atfpm[server]"', file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{'https' if options.tls_cert else 'http'}://{options.host}:{server.server_port} with {server.pool.size()} runs; uploads "
          f"{'on' if server.uploads else 'off'}; token {'needed' if server.token else 'not needed'}; stop with Ctrl+C", flush=True)
    if not options.tls_cert and not isLocal(options.host):
        print("warning: without --tls-cert the token and the runs travel unencrypted, unless a proxy adds https", file=sys.stderr)
    if server.adviser:
        server.adviser.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server.adviser:
            server.adviser.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
