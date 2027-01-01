"""The configuration of ATFPM: a text file that keeps the settings, and temporary settings that leave it untouched.

    atfpm-conf show                                       what is in force, and where each value comes from
    atfpm-conf set model=latest statistics=local          change the file, permanently
    atfpm-conf load my.conf                               take over the values of another file, permanently
    atfpm-conf run my.conf -- python script.py            use another file only for this program

The permanent file is ``~/.config/atfpm/atfpm.conf``, or ``atfpm.conf`` in the folder ATFPM_HOME if that is set. In Python,
:func:`use` applies a file or values temporarily, as the environment variable ATFPM_CONF does. A value that a temporary file does not
name is that of the permanent one. The file holds no secrets: tokens and keys stay in the environment or in files of their own.
"""

import configparser
import os
import sys
import urllib.parse
from pathlib import Path

NAME, VARIABLE = "atfpm.conf", "ATFPM_CONF"
MODELS = ("available", "latest", "latest+local", "none")
STATISTICS = ("server", "local", "agents", "none")
INTERVALS = {"call": 0, "hour": 3600, "day": 86400, "manual": None}      # sendEvery -> seconds between two uploads


def _choice(*allowed):
    def read(text):
        if text not in allowed:
            raise ValueError(f"must be one of {', '.join(allowed)}")
        return text
    return read


def _switch(text):
    if isinstance(text, bool):
        return text
    if str(text).lower() not in ("true", "false", "yes", "no", "on", "off"):
        raise ValueError("must be true or false")
    return str(text).lower() in ("true", "yes", "on")


def _number(low, high, whole=False):
    def read(text):
        try:
            value = int(text) if whole else float(text)
        except (TypeError, ValueError):
            value = None
        if isinstance(text, bool) or value is None or not low <= value <= high:
            raise ValueError(f"must be a number from {low:g} to {high:g}")
        return int(value) if value == int(value) else value
    return read


def _text(text):
    if not isinstance(text, (str, os.PathLike)) or not str(text).strip() or "\n" in str(text):
        raise ValueError("must be a text of one line")
    return str(text).strip()


def isLocal(host: str) -> bool:
    """Whether an address means this computer."""
    import ipaddress
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _url(text):
    parts = urllib.parse.urlsplit(_text(text))
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
        raise ValueError("must look like https://server:8765")
    return str(text).strip().rstrip("/")


KEYS = {                                             # section -> name -> (reader, description)
    "client": {
        "model": (_choice(*MODELS), "learn from: available (this computer), latest (of the server), latest+local, none"),
        "statistics": (_choice(*STATISTICS), "facts about runs: server (keep, and send the model they teach), local (keep), agents "
                                             "(keep only those of the agents), none"),
        "collectData": (_switch, "with statistics=server: also send anonymous facts about every run: true, false"),
        "ask": (_switch, "ask now and then, after a task, for permission and for feedback: true, false"),
        "sendEvery": (_choice(*INTERVALS), "when they are sent: call, hour, day, manual"),
        "server": (_url, "address of the server, such as https://atfpm.example.org"),
        "certificate": (_text, "file with the certificate of a server that made its own"),
        "insecure": (_switch, "allow an unencrypted connection to another computer: true, false"),
        "refreshHours": (_number(0.01, 1e6), "hours between two looks for a newer model"),
        "autoConfigure": (_switch, "choose the execution settings of every run from what was learned: true, false")},
    "server": {
        "folder": (_text, "where the server keeps the runs"), "host": (_text, "address to listen to; 0.0.0.0 for all"),
        "port": (_number(1, 65535, True), "port of the server"), "public": (_switch, "admit clients without a token"),
        "behindProxy": (_switch, "a proxy names the client in X-Forwarded-For"),
        "persist": (_text, "a folder that survives a restart, if that of folder does not"),
        "keyFile": (_text, "file with the key of the stored runs"),
        "hourly": (_number(1, 1e6, True), "uploads per hour from one address"),
        "uploads": (_switch, "accept runs"), "recommendations": (_switch, "train models and answer questions"),
        "tlsCert": (_text, "certificate, for https"), "tlsKey": (_text, "file with the private key of the certificate")}}


def split(name: str) -> tuple[str, str]:
    """(section, name) of a setting that is given as ``model``, ``client.model`` or ``server.port``."""
    section, stop, rest = name.partition(".")
    if stop and section in KEYS and rest in KEYS[section]:
        return section, rest
    for section in KEYS:                             # "server" alone is the address that a client uses
        if name in KEYS[section]:
            return section, name
    raise ValueError(f"unknown setting {name!r}; known are " + ", ".join(
        f"{section}.{key}" for section in KEYS for key in KEYS[section]))


def check(values: dict) -> dict:
    """``{(section, name): value}`` with every value read and checked. Raises ValueError with the name of the wrong one."""
    found = {}
    for (section, name), value in values.items():
        try:
            found[section, name] = KEYS[section][name][0](value)
        except ValueError as error:
            raise ValueError(f"{name}={value!r} {error}") from None
    url = found.get(("client", "server"))
    if url and url.startswith("http:") and not isLocal(urllib.parse.urlsplit(url).hostname) \
            and not found.get(("client", "insecure")):
        raise ValueError("http would send the token and the runs unencrypted; use https, or allow it with insecure=true "
                         "(--insecure)")
    return found


def read(path) -> dict:
    """The settings of a file as ``{(section, name): value}``. Raises ValueError if it holds anything else."""
    parser = configparser.ConfigParser(interpolation=None, comment_prefixes=("#", ";"), inline_comment_prefixes=("#", ";"))
    parser.optionxform = str
    try:
        with open(path, encoding="utf-8") as file:
            parser.read_file(file)
    except (configparser.Error, UnicodeDecodeError) as error:
        raise ValueError(f"{path} is no configuration file: {' '.join(str(error).split())}") from None
    found = {}
    for section in parser.sections():
        for name, value in parser[section].items():
            if section not in KEYS or name not in KEYS[section]:
                raise ValueError(f"{path}: unknown setting {section}.{name}")
            found[section, name] = value
    try:
        return check(found)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def permanentPath(folder=None) -> Path:
    """The permanent file; that of another ``folder`` of ATFPM lies in the folder itself."""
    usual = Path.home() / ".cache" / "atfpm"
    folder = Path(folder or os.environ.get("ATFPM_HOME") or usual)
    return Path.home() / ".config" / "atfpm" / NAME if folder == usual else folder / NAME


def _write(value) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def change(path, values: dict) -> None:
    """Set the ``values`` in a file, or remove those that are None. Other lines and comments stay as they are."""
    from atfpm.conf.files import writeSafely
    path = Path(path)
    present = read(path) if path.exists() else {}
    check({key: value for key, value in (present | values).items() if value is not None})
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else [
        "# Settings of ATFPM. Change them here or with: atfpm-conf set NAME=VALUE"]
    for (section, name), value in values.items():
        begin = next((i for i, line in enumerate(lines) if line.strip() == f"[{section}]"), None)
        if begin is None:
            if value is None:
                continue
            lines += ["", f"[{section}]"]
            begin = len(lines) - 1
        end = next((i for i in range(begin + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        at = next((i for i in range(begin + 1, end) if lines[i].replace(":", "=", 1).partition("=")[0].strip() == name), None)
        if value is None:
            if at is not None:
                del lines[at]
                if lines[at - 1] == f"# {KEYS[section][name][1]}":
                    del lines[at - 1]
        elif at is not None:
            lines[at] = f"{name} = {_write(value)}"
        else:
            while end > begin + 1 and not lines[end - 1].strip():
                end -= 1
            lines[end:end] = [f"# {KEYS[section][name][1]}", f"{name} = {_write(value)}"]
    writeSafely(path, ("\n".join(lines) + "\n").encode())


# -- temporary settings -----------------------------------------------------------------------------------------------------------
_temporary: list[dict] = []


class use:
    """Use settings in this process only, on top of the permanent ones, which are not changed.

        atfpm.conf.use("my.conf")                              until the program ends
        with atfpm.conf.use(statistics="none"): ...            until the end of the block

    A relative or later value wins over an earlier one. Without arguments all temporary settings end. The runs that are made
    under temporary settings follow only them: they are not sent later because of the permanent ones."""

    def __init__(self, source=None, **values):
        given = read(source) if source is not None else {}
        given |= {split(name): value for name, value in values.items() if value is not None}
        if source is None and not values:
            _temporary.clear()
            self._given = None
        else:
            check(_merged(permanentPath()) | given)
            self._given = check({("client", "insecure"): True} | given)
            if ("client", "insecure") not in given:
                del self._given["client", "insecure"]
            _temporary.append(self._given)
        _changed()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self._given is not None:
            from atfpm import learning
            learning._finishTemporary()
            _temporary[:] = [x for x in _temporary if x is not self._given]
            _changed()


def _changed() -> None:
    learning = sys.modules.get("atfpm.learning")
    if learning is not None:
        learning._forget()


def temporary() -> dict:
    """The temporary settings: those of ATFPM_CONF, and then those of :func:`use`."""
    found = read(path) if (path := os.environ.get(VARIABLE)) else {}
    for values in _temporary:
        found = found | values
    return found


def _merged(path) -> dict:
    return (read(path) if Path(path).exists() else {}) | temporary()


def inForce(folder=None) -> dict:
    """The settings that hold now, permanent and temporary ones together."""
    return check(_merged(permanentPath(folder)))


# -- the client's view -------------------------------------------------------------------------------------------------------------
PERSONAL = {("client", "collectData"), ("client", "ask")}             # answers that decide nothing about a server
USER = ("url", "connected", "upload", "download", "cafile", "insecure", "record", "learnFrom", "sendEvery", "refreshHours",
        "autoConfigure", "collectData", "ask")


def toClient(values: dict, before: dict, public: str | None = None) -> dict:
    """The settings of the client that ``values`` stand for; ``before`` holds those that they do not name, and ``public`` is the
    server that is used if one is needed and none is named."""
    now = fromClient(before) | values
    get = lambda name: now.get(("client", name))
    upload, download, url = get("statistics") == "server", get("model").startswith("latest"), get("server")
    if upload or download:
        url = url or public
    if (upload or download) and not url:
        raise ValueError("model=latest and statistics=server need the address of a server: server=https://...")
    return {"url": url, "connected": upload or download, "upload": upload, "download": download, "cafile": get("certificate"),
            "insecure": bool(get("insecure")), "record": {"agents": None, "none": False}.get(get("statistics"), True),
            "learnFrom": get("model") if get("model") in ("latest", "none") else "latest+local",
            "sendEvery": get("sendEvery"), "refreshHours": get("refreshHours"), "autoConfigure": get("autoConfigure"),
            "collectData": get("collectData"), "ask": get("ask")}


def fromClient(settings: dict) -> dict:
    """The opposite of :func:`toClient`."""
    connected, learn, record = settings["connected"], settings["learnFrom"], settings["record"]
    found = {"model": "none" if learn == "none" else learn if connected and settings["download"] else "available",
             "statistics": "none" if record is False else "server" if connected and settings["upload"] else
             "local" if record or connected else "agents", "sendEvery": settings["sendEvery"], "server": settings["url"],
             "certificate": settings["cafile"], "insecure": settings["insecure"] or None,
             "refreshHours": settings["refreshHours"], "autoConfigure": settings["autoConfigure"],
             "collectData": settings["collectData"], "ask": settings["ask"]}
    return {("client", name): value for name, value in found.items() if value is not None}
