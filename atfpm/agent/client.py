"""The client of transfer learning: it sends the model that its runs teach, and downloads those of other computers.

    python -m atfpm.agent.client status                          the server, and whether uploads are on
    python -m atfpm.agent.client preview                         show exactly what an upload would send
    python -m atfpm.agent.client upload off                      share nothing any more; downloads still work
    python -m atfpm.agent.client upload on                       share the model from now on (--all: also of earlier runs)
    python -m atfpm.agent.client connect https://server:8765     use another server (--download-only: without uploads)
    python -m atfpm.agent.client mode upload-only                isolated, download-only, upload-only or bidirectional
    python -m atfpm.agent.client sync                            upload if that is on, and download, now
    python -m atfpm.agent.client download                        only fetch the newest model
    python -m atfpm.agent.client disconnect                      work alone (--delete-model: also without the model)

Facts about single runs are only sent if the user has allowed it, see :mod:`atfpm.privacy`.

The same settings can be made in Python with :func:`atfpm.setTransferLearning`. While a server is connected, the agents and the
mining functions upload after every run, if that is on, and download once a day. Without a decision of the user, the server
:data:`DEFAULT` is used, if there is one; a notice says so, and nothing is sent before the experiment after that notice.
The environment variables ATFPM_UPLOAD=off, DO_NOT_TRACK=1 and CI switch all uploads off. A group with a token puts it into
ATFPM_SERVER_TOKEN. ATFPM_SERVER_URL names the server for a computer on which nothing else was decided.
"""

import argparse
import hashlib
import hmac
import json
import os
import secrets
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from atfpm import conf
from atfpm.agent import models
from atfpm.agent.experience import Experience, home
from atfpm.agent.server import MOST, TOKEN, isLocal
from atfpm.agent.sharing import (CONSENT, LARGEST, MODEL, REMEMBERED, SETTINGS, anonymous, placeOf, readSettings, valid, validSettings,
                                 writeSafely)
from atfpm.conf import INTERVALS


ADDRESS = "ATFPM_SERVER_URL"
DEFAULT = "https://everest.u-aizu.ac.jp/atfpm"         # the public server; None if there is none
NOTICE = """ATFPM takes part in transfer learning with {url}: it downloads models that were trained on other
computers, and sends the model that your runs teach: small decision trees that predict runtimes and numbers of patterns. Nothing has
been sent yet. Your data, patterns, names and facts about single runs stay here; the latter are only sent if you allow it (atfpm-privacy).
Switch it off with: python -m atfpm.agent.client upload off      or in Python: atfpm.setTransferLearning("available", "local")"""
GROWTH, WAIT = 1.1, 3600                             # a new model is sent after 10% more runs, and after an hour at least


MODES = {                                            # mode -> (connected, upload, download)
    "isolated": (False, False, False), "download-only": (True, False, True), "upload-only": (True, True, False),
    "bidirectional": (True, True, True)}


def uploadsForbidden() -> bool:
    """Whether the environment switches uploads off."""
    return (os.environ.get("ATFPM_UPLOAD", "").lower() in ("off", "0", "no", "false")
            or os.environ.get("DO_NOT_TRACK", "0") not in ("", "0") or bool(os.environ.get("CI")))


class ServerError(RuntimeError):
    """The server could not be reached, or refused a request."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirection could carry the token to another server."""

    def redirect_request(self, *_):
        return None


_opening = threading.RLock()


class Client:
    """The connection of a folder of ATFPM (by default ``~/.cache/atfpm``) to a server.

    ``cafile`` is a certificate to be trusted besides the usual ones, such as that of a server with its own certificate.
    """

    def __init__(self, folder=None, timeout: float = 60, cafile: str | None = None):
        self.folder, self.timeout = Path(folder) if folder else home(), timeout
        self.experience = Experience(self.folder / "experience.sqlite")
        with _opening:                               # one thread at a time decides who this client is
            self.settings = readSettings(self.folder)
            self.place = placeOf(self.folder, self.settings)
            self._takeOver()
            if self.settings["connected"] and self.settings["identityOf"] != self.settings["url"]:
                if self.settings["salt"] and self.settings["identityOf"] is None:    # from before this was remembered
                    self._remember(identityOf=self.settings["url"])
                else:                                # the configuration names another server than before
                    self._remember(**self._newIdentity(self.settings["url"]))
        if cafile:
            self.settings["cafile"] = str(Path(cafile).resolve())

    def _takeOver(self) -> None:
        """Write the settings of an earlier version, which kept them in its own file, into the configuration."""
        old, path = self.folder / SETTINGS, conf.permanentPath(self.folder)
        if self.settings.get("temporary") or path.exists() or not old.exists():
            return
        try:
            earlier = json.loads(old.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(earlier, dict) and "upload" in earlier:
            url = urllib.parse.urlsplit(self.settings["url"] or "")
            self.settings["insecure"] = url.scheme == "http" and not isLocal(url.hostname or "")
            conf.change(path, conf.fromClient(self.settings))

    def _newIdentity(self, url: str) -> dict:
        """Another server gets another identity, does not see earlier runs, and the model of the old one is not used."""
        (self.place / MODEL).unlink(missing_ok=True)
        return {"salt": secrets.token_hex(32), "model": None, "identityOf": url, "sentUpTo": self._last(), "pauseUntil": 0,
                "downloadAfter": 0, "uploadAfter": 0, "modelFrom": self._last(), "modelRuns": 0, "modelAfter": 0, "modelKeys": []}

    def _remember(self, **changes) -> None:
        """Store what the client itself has to know the next time. Only the ``changes`` are written, since another thread may
        have changed the rest."""
        self.settings |= changes
        names = REMEMBERED if self.place != self.folder else (*REMEMBERED, "decided")
        with _opening:
            path = self.place / SETTINGS
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = {}
            found = {name: changes.get(name, stored.get(name, self.settings[name])) for name in names}
            writeSafely(path, json.dumps(found, indent=1).encode())

    def _sent(self, before: int, number: int) -> None:
        """Runs up to ``number`` were sent, unless somebody has meanwhile asked to begin elsewhere."""
        with _opening:
            now = readSettings(self.folder)
            if now["sentUpTo"] == before and now["identityOf"] == self.settings["identityOf"]:
                self._remember(sentUpTo=number)
            else:                                    # sending twice does no harm, since the server keeps equal runs once
                self.settings["sentUpTo"] = number

    def _save(self, **changes):
        """Change settings. Those of the user are written into the configuration, unless they are temporary."""
        chosen = changes.keys() & set(conf.USER)
        if chosen and self.settings.get("temporary"):
            raise ServerError("temporary settings are in use; end them before the permanent ones are changed")
        before = conf.fromClient(self.settings)
        self.settings |= changes
        if chosen:
            after = conf.fromClient(self.settings)
            path = conf.permanentPath(self.folder)
            conf.change(path, {key: after.get(key) for key in {**before, **after}} if not path.exists() else
                        {key: after.get(key) for key in {**before, **after} if before.get(key) != after.get(key)
                         or key[1] in ("model", "statistics", "server") and key in after})
        self._remember(**{name: value for name, value in changes.items() if name not in conf.USER})

    def _last(self) -> int:
        return max((number for number, _ in self.experience.numbered()), default=0)

    def _request(self, path: str, body: bytes | None = None, headers=None) -> tuple[int, bytes, str | None]:
        if not self.settings["connected"]:
            raise ServerError("not connected to a server")
        headers = dict(headers or {})
        if token := os.environ.get(TOKEN):
            headers["Authorization"] = f"Bearer {token}"
        if body is not None:
            headers["Content-Type"] = "application/json"
        url = self.settings["url"]
        try:
            context = ssl.create_default_context()
            if self.settings["cafile"]:
                context.load_verify_locations(self.settings["cafile"])
            opener = urllib.request.build_opener(_NoRedirect, urllib.request.HTTPSHandler(context=context))
            with opener.open(urllib.request.Request(url + path, body, headers), timeout=self.timeout) as reply:
                data = reply.read(LARGEST + 1)
                if len(data) > LARGEST:
                    raise ServerError("the answer is too large")
                return reply.status, data, reply.headers.get("ETag")
        except urllib.error.HTTPError as error:
            if error.code == 304:
                return 304, b"", error.headers.get("ETag")
            try:
                reason = json.loads(error.read(10_000))["error"]
            except (ValueError, KeyError, TypeError, OSError):
                reason = error.reason
            raise ServerError(f"{url} answered {error.code}: {reason}") from error
        except OSError as error:
            raise ServerError(f"{url} cannot be reached: {error}") from error

    def connect(self, url: str, insecure: bool = False, upload: bool = True, download: bool = True) -> None:
        """Use a server. Runs that were made before teach it nothing (see :meth:`allowUpload`)."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
            raise ValueError(f"{url!r} must look like https://server:8765")
        if parts.scheme == "http" and not isLocal(parts.hostname) and not insecure:
            raise ValueError("http would send the token and the runs unencrypted; use https, or allow it with --insecure")
        url = url.rstrip("/")
        if url != self.settings["identityOf"]:
            self._remember(**self._newIdentity(url))
        self._save(url=url, insecure=insecure, connected=True, upload=upload, download=download, sentUpTo=self._last(), decided=True, pauseUntil=0,
                   downloadAfter=0)

    def disconnect(self, deleteModel: bool = False) -> None:
        """Work alone. The downloaded model stays in use unless it is deleted."""
        if deleteModel:
            (self.place / MODEL).unlink(missing_ok=True)
            self.settings["model"] = None
        self._save(connected=False, upload=False, decided=True)

    @property
    def mode(self) -> str:
        """The name of the present mode, one of :data:`MODES`."""
        if not self.settings["connected"]:
            return "isolated"
        found = self.settings["upload"], self.settings["download"]
        return next((name for name, (_, *both) in MODES.items() if tuple(both) == found and name != "isolated"), "connected")

    def setMode(self, mode: str) -> None:
        """Change to one of :data:`MODES`. All but ``isolated`` need a server to which :meth:`connect` was used before."""
        connected, upload, download = MODES[mode]
        if not connected:
            return self.disconnect()
        if not self.settings["url"]:
            raise ServerError("connect to a server first")
        sent = {} if upload and self.settings["upload"] else {"sentUpTo": self._last()}
        self._save(connected=True, upload=upload, download=download, decided=True, pauseUntil=0, downloadAfter=0,
                   **sent)

    def allowUpload(self, on: bool, earlier: bool = False) -> None:
        """Switch uploads on or off. Runs that were made while they were off only count with ``earlier``."""
        if on and not self.settings["connected"]:
            raise ServerError("connect to a server first")
        changes = {"upload": on, "decided": True}
        if on and earlier:
            changes |= {"sentUpTo": 0, "modelFrom": 0, "modelRuns": 0, "modelAfter": 0}
            self.experience.release(None if self.settings["collectData"] else "model")
        elif on and not self.settings["upload"]:
            changes["sentUpTo"] = self._last()
        self._save(**changes)

    @property
    def collects(self) -> bool:
        """Whether facts about runs may be sent: the user has allowed it, and nothing else forbids it."""
        return bool(self.settings["upload"] and self.settings["collectData"] and not uploadsForbidden())

    def allowCollection(self, on: bool) -> None:
        """The answer of the user whether facts about runs may be sent. Runs that were made before a yes are not sent."""
        if self.settings.get("temporary"):
            raise ServerError("temporary settings are in use; end them before the permanent ones are changed")
        if on and not self.settings["collectData"]:
            self._remember(sentUpTo=self._last())
        conf.change(conf.permanentPath(self.folder), {("client", "collectData"): on})
        self.settings["collectData"] = on

    def pending(self, earlier: bool = False) -> list[tuple[int, dict]]:
        """The number and the anonymous record of every run that an upload would send; if facts about runs are not sent, of
        every run, to show what they look like."""
        earlier = earlier or not (self.settings["upload"] and self.settings["collectData"])
        salt = self.settings["salt"] or "preview"
        start = 0 if earlier or self.settings.get("temporary") else self.settings["sentUpTo"]
        mark = self.settings["url"] if self.settings.get("temporary") else None
        allowed = (mark, "kept", "model") if mark is None and earlier else (mark,)
        records = [(number, anonymous(run, salt)) for number, run in self.experience.numbered(start)
                   if run["reserved"] in allowed]
        return [(number, record) for number, record in records if valid(record)]

    def upload(self) -> int:
        """Send facts about the new runs, if the user has allowed it, and return how many the server stored."""
        if not self.collects:
            return 0
        before, runs, stored = self.settings["sentUpTo"], self.pending(), 0
        for first in range(0, len(runs), MOST):
            part = runs[first:first + MOST]
            _, reply, _ = self._request("/runs", json.dumps({"consent": CONSENT, "runs": [record for _, record in part]}).encode())
            stored += json.loads(reply)["stored"]
            if self.settings.get("temporary"):       # the permanent settings go on where they were
                self.experience.restrict([number for number, _ in part])
            else:
                self._sent(before, part[-1][0])
                before = part[-1][0]
        return stored

    def teaching(self) -> list[dict]:
        """The runs that the model of this computer learns from: those of the user since uploads are on, without those whose
        facts are sent, since every run shall count once."""
        marks = ("model",) if self.settings["collectData"] else ("model", None)
        return [run for _, run in self.experience.numbered(self.settings["modelFrom"]) if run["reserved"] in marks]

    def uploadModel(self, now: bool = False) -> bool:
        """Train a small model on the runs of this computer, and send it. Without ``now`` only if an hour has passed and there are 10%
        more runs. Returns whether one was sent: not while uploads are off, nor if there are too few runs."""
        if not self.settings["upload"] or uploadsForbidden() or self.settings.get("temporary"):
            return False
        if not now and time.time() < self.settings["modelAfter"]:
            return False
        runs, before = self.teaching(), self.settings["modelRuns"]
        if len(runs) < models.TASKS or len(runs) <= before or not now and len(runs) < GROWTH * before:
            return False
        try:
            trained = models.train(runs)
        except ImportError:                          # scikit-learn is missing
            return False
        if trained:
            sender = hmac.new(self.settings["salt"].encode(), b"model", hashlib.sha256).hexdigest()[:20]     # replaces its last one
            self._request("/models", json.dumps({"sender": sender, "members": trained}).encode())
        self._remember(modelRuns=len(runs) if trained else 0, modelAfter=time.time() + WAIT, modelKeys=[models.key(m) for m in trained])
        return bool(trained)

    def rate(self, rating: int) -> None:
        """Send a rating of ATFPM from 1 to 5, and nothing else but its version."""
        from atfpm.feedback import version
        self._request("/rating", json.dumps({"rating": rating, "version": version()}).encode())

    def download(self) -> int | None:
        """Fetch the models of other computers and return their number, or None if nothing has changed. It sends nothing."""
        path = self.place / MODEL
        known = {"If-None-Match": self.settings["model"]} if self.settings["model"] and path.exists() else {}
        status, data, version = self._request("/models", headers=known)
        if status == 304:
            return None
        try:
            size = len(models.unpack(data))
        except (OSError, EOFError, ValueError) as error:
            raise ServerError(f"the models are damaged, and the earlier ones stay in use: {error}") from error
        writeSafely(path, data)
        self._save(model=version)
        return size

    def sync(self) -> dict:
        """:meth:`upload`, :meth:`uploadModel` and :meth:`download`, each only if it is allowed: the number of runs whose facts were
        sent, whether a model was sent, and the number of models that were received (None: nothing new)."""
        return {"sent": self.upload(), "sentModel": self.uploadModel(now=True),
                "received": self.download() if self.settings["download"] else None}

    def recommend(self, features: dict, family: str, maxWorkers: int, objective: str = "runtime") -> dict:
        """Ask the server for the best execution setting. It gets the numbers that describe the task, which are facts about a
        run, and therefore nothing is asked unless the user has allowed to send them."""
        if not self.collects:
            raise ServerError("facts about runs are not sent without permission (atfpm-privacy), so that the server is not asked")
        _, reply, _ = self._request("/recommend", json.dumps({
            "features": features, "family": family, "maxWorkers": maxWorkers, "objective": objective}).encode())
        try:
            found = json.loads(reply)
            if not validSettings(found["execution"]) or found["execution"]["workers"] > maxWorkers:
                raise ValueError
            return {"execution": found["execution"], "origin": str(found["origin"])[:40], "reason": str(found["reason"])[:300],
                    "predictedSeconds": None if found["predictedSeconds"] is None else float(found["predictedSeconds"])}
        except (ValueError, KeyError, TypeError) as error:
            raise ServerError("the server gave no valid recommendation") from error

    def introduce(self) -> bool:
        """Connect to the server of ATFPM_SERVER_URL, or to the public one after a notice, if nothing was decided yet.
        Returns whether the present run may already be shared: not if the notice has only now appeared."""
        if self.settings["connected"]:
            return True
        if self.settings["decided"] or uploadsForbidden():
            return False
        if url := os.environ.get(ADDRESS):
            self.connect(url)
            return True
        if DEFAULT:
            self.connect(DEFAULT)
            self._save(decided=False)                # the user has not chosen it
            print(NOTICE.format(url=DEFAULT), file=sys.stderr)
        return False

    def _uploadIfDue(self) -> None:
        """Upload as often as ``sendEvery`` says."""
        seconds = INTERVALS[self.settings["sendEvery"]]
        if seconds is None or time.time() < self.settings["uploadAfter"]:
            return
        self.upload()
        self.uploadModel()
        if seconds:
            self._save(uploadAfter=time.time() + seconds)

    def afterExperiment(self) -> bool:
        """What happens after every experiment and run; returns whether there is a new model. It never raises."""
        try:
            if not self.settings["connected"] and not self.introduce():
                return False
            if not self.settings["connected"] or time.time() < self.settings["pauseUntil"]:
                return False
            self._uploadIfDue()
            if not self.settings["download"] or time.time() < self.settings["downloadAfter"]:
                return False
            new = self.download() is not None
            self._save(downloadAfter=time.time() + 3600 * self.settings["refreshHours"])
            return new
        except Exception:                            # noqa: BLE001 - an experiment does not depend on a server
            try:
                self._save(pauseUntil=time.time() + 3600)
            except OSError:
                pass
            return False

    def status(self) -> dict:
        """The settings and, if the server answers, what it holds."""
        found = {name: self.settings[name] for name in ("url", "connected", "upload", "download", "model")}
        if uploadsForbidden():
            found["upload"] = "off, because of the environment"
        found = {"mode": self.mode} | found
        found["facts about runs"] = {True: "allowed", False: "not allowed", None: "not allowed (not asked yet)"}[self.settings["collectData"]]
        found["toBeSent"] = len(self.pending()) if self.collects else 0
        if self.settings["connected"]:
            try:
                found["server"] = json.loads(self._request("/status")[1])
            except (ServerError, ValueError) as error:
                found["server"] = str(error)
        return found


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m atfpm.agent.client", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    connect = commands.add_parser("connect", help="use a server")
    connect.add_argument("url")
    only = connect.add_mutually_exclusive_group()
    only.add_argument("--download-only", action="store_true", help="fetch the model, but send nothing")
    only.add_argument("--upload-only", action="store_true", help="send the model, but fetch nothing")
    connect.add_argument("--insecure", action="store_true", help="allow http to another computer, unencrypted")
    connect.add_argument("--cafile", metavar="FILE", help="certificate of a server that made its own")
    commands.add_parser("download", help="fetch the newest models; sends nothing")
    preview = commands.add_parser("preview", help="show the facts about runs that are sent if you allow it")
    preview.add_argument("--all", action="store_true", help="every run, not only those that wait")
    upload = commands.add_parser("upload", help="switch uploads on or off")
    upload.add_argument("switch", choices=("on", "off"))
    upload.add_argument("--all", action="store_true", help="with on: also for the runs made before")
    mode = commands.add_parser("mode", help="show or change the mode")
    mode.add_argument("mode", nargs="?", choices=list(MODES))
    commands.add_parser("sync", help="upload if that is on, then download")
    commands.add_parser("status")
    disconnect = commands.add_parser("disconnect", help="work alone again")
    disconnect.add_argument("--delete-model", action="store_true", help="also stop using the downloaded model")
    options = parser.parse_args(arguments)
    try:
        client = Client(cafile=getattr(options, "cafile", None))
        if options.command == "connect":
            client.connect(options.url, options.insecure, not options.download_only, not options.upload_only)
            print(f"connected to {client.settings['url']}; uploads are " + ("off" if options.download_only else
                  "on for the model that the runs from now on teach; switch them off with: python -m atfpm.agent.client upload off"))
        elif options.command == "mode":
            if options.mode:
                client.setMode(options.mode)
            print(client.mode)
        elif options.command == "preview":
            for _, record in client.pending(options.all):
                print(json.dumps(record))
        elif options.command == "upload":
            client.allowUpload(options.switch == "on", options.all)
            print(f"uploads are on; facts about {len(client.pending())} runs wait for the next sync" if client.collects else
                  f"uploads are on for the model, which {len(client.teaching())} runs teach" if options.switch == "on" else
                  "uploads are off; " + ("downloads still work" if client.settings["download"] else "downloads are off, too"))
        elif options.command in ("download", "sync"):
            if not client.settings["connected"]:
                raise ServerError("not connected to a server")
            if options.command == "sync":
                if not client.settings["upload"] or uploadsForbidden():
                    print("uploads are off: nothing was sent")
                else:
                    print(f"uploaded facts about {client.upload()} new runs" if client.collects else
                          "facts about runs are not sent without your permission (atfpm-privacy)")
                    print("uploaded the model of this computer" if client.uploadModel(now=True) else
                          "no new model of this computer: nothing new, or too few runs")
            if options.command == "sync" and not client.settings["download"]:
                print("downloads are off")
                return 0
            size = client.download()
            print("the models are up to date" if size is None else f"downloaded {size} models")
        elif options.command == "status":
            for name, value in client.status().items():
                print(f"{name:10} {value}")
        else:
            client.disconnect(options.delete_model)
            print("disconnected; the downloaded model " + ("was deleted" if options.delete_model else "stays in use"))
    except (ServerError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
