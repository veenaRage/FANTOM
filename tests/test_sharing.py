"""The server and the clients of transfer learning: what is sent, what is not, and how it is stored."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from atfpm.agent import AtfpmAgent, Policy
from atfpm.agent import client as clients
from atfpm.agent import models
from atfpm.agent.client import Client, ServerError
from atfpm.agent.server import MOST, SECRET, TOKEN, Pool, Server, main, secretKey
from atfpm.agent.sharing import FIELDS, MODEL, SETTINGS, anonymous, unpack, valid
from atfpm.data.synthetic import familyDatabase

DATABASE = familyDatabase("groups", 300, 12, 1)
fernet = pytest.importorskip("cryptography.fernet")


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in ("CI", "DO_NOT_TRACK", "ATFPM_UPLOAD", TOKEN, SECRET):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def start(tmp_path):
    servers = []

    def serve(folder="server", **options):
        server = Server(Pool(tmp_path / folder, KEY), port=0, **options)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, f"http://127.0.0.1:{server.server_port}"
    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


KEY = fernet.Fernet.generate_key()


def agentIn(folder):
    return AtfpmAgent(policy=Policy(maxWorkers=1, autonomy="full"), folder=folder)


def allowing(folder, url, **options):
    """A client whose user has allowed to send facts about runs."""
    client = Client(folder)
    client.connect(url, **options)
    client.allowCollection(True)
    return client


def withRuns(folder, runs=3):
    agent = agentIn(folder)
    agent.learn(DATABASE, {"minSup": 0.1}, runs=runs)
    return agent


def test_a_record_holds_numbers_only_and_hides_the_checksums(tmp_path):
    run = withRuns(tmp_path).experience.runs(packaged=False)[0]
    record = anonymous(run, "salt")
    assert valid(record) and record.keys() == {*FIELDS, "algorithmName"} and record["algorithmName"] == "agent"
    assert not {"message", "time", "digest"} & record.keys()
    assert record["task"] != run["task"] and record["source"] not in run["source"]
    assert anonymous(run, "other")["source"] != record["source"]
    assert not any(label in json.dumps(record) for label in DATABASE.names)


@pytest.mark.parametrize("change", [
    {"rows": 1}, {"task": "../x"}, {"status": "strange"}, {"seconds": -1.0}, {"seconds": float("nan")}, {"patterns": True},
    {"execution": {}}, {"features": {}}, {"parameters": {"minSup": "text"}}, {"parameters": {"label": 1}}, {"family": "text"},
    {"family": []}, {"version": "x" * 21}, {"optional": {"a": "text"}}, {"chosenBy": {"minSup": "Alice"}},
    {"recommended": {"execution": {}}}, {"algorithm": "a b"}, {"accepted": 2}, {"validation": "good"}, {"limits": {"x": []}}])
def test_the_server_rejects_other_content(tmp_path, change):
    pool, record = Pool(tmp_path / "server", KEY), anonymous(withRuns(tmp_path).experience.runs(packaged=False)[0], "salt")
    assert pool.add([record | change, None, 3, record, record]) == {"stored": 1, "known": 1, "rejected": 3}


def test_the_file_is_encrypted_and_needs_its_key(tmp_path):
    pool, record = Pool(tmp_path / "server", KEY), anonymous(withRuns(tmp_path).experience.runs(packaged=False)[0], "salt")
    pool.add([record])
    stored = b"".join(path.read_bytes() for path in (tmp_path / "server").iterdir())
    assert b"minSup" not in stored and record["source"].encode() not in stored
    assert pool.path.stat().st_mode & 0o077 == 0
    assert unpack(Pool(tmp_path / "server", KEY).collected()[0]) == [record]
    with pytest.raises(ValueError, match="another key"):
        Pool(tmp_path / "server", fernet.Fernet.generate_key())
    with pytest.raises(ValueError, match="another folder"):
        secretKey(tmp_path / "server" / "key", tmp_path / "server")
    with pytest.raises(ValueError, match="missing"):
        secretKey(tmp_path / "lost.key", tmp_path / "server")
    made = secretKey(tmp_path / "new.key", tmp_path / "empty")
    assert made == secretKey(tmp_path / "new.key", tmp_path / "empty")
    assert (tmp_path / "new.key").stat().st_mode & 0o077 == 0


def test_upload_off_still_downloads(tmp_path, start):
    server, url = start()
    allowing(tmp_path / "giver", url)
    withRuns(tmp_path / "giver")                     # learning shares by itself
    assert server.pool.size() == 4
    allowing(tmp_path / "receiver", url, upload=False)
    before = len(agentIn(tmp_path / "receiver").configuration.runs)
    agent = withRuns(tmp_path / "receiver", 2)       # nothing is sent, and the model arrives
    assert server.pool.size() == 4
    assert len(agent.configuration.runs) == before + 3       # the runs of others are not handed out
    assert Client(tmp_path / "receiver").sync() == {"sent": 0, "sentModel": False, "received": None}
    receiver = Client(tmp_path / "receiver")
    receiver.allowUpload(True)
    assert receiver.upload() == 0                    # runs from the time without uploads stay here
    receiver.allowUpload(True, earlier=True)
    assert receiver.upload() == 3 and receiver.upload() == 0 and server.pool.size() == 7
    receiver.allowUpload(False)
    withRuns(tmp_path / "receiver", 1)
    assert server.pool.size() == 7 and (tmp_path / "receiver" / MODEL).exists()


@pytest.mark.parametrize("name, value", [("ATFPM_UPLOAD", "off"), ("DO_NOT_TRACK", "1"), ("CI", "true")])
def test_the_environment_switches_uploads_off(tmp_path, start, monkeypatch, name, value):
    server, url = start()
    allowing(tmp_path / "a", url)
    monkeypatch.setenv(name, value)
    withRuns(tmp_path / "a")
    assert server.pool.size() == 0 and (tmp_path / "a" / MODEL).exists()


def test_the_public_server_is_the_default_after_a_notice(tmp_path, start, monkeypatch, capsys):
    server, url = start(public=True)
    withRuns(tmp_path / "none")
    assert not (tmp_path / "none" / SETTINGS).exists()       # without a public server nothing happens
    monkeypatch.setattr(clients, "DEFAULT", url)
    withRuns(tmp_path / "a", 1)
    assert "upload off" in capsys.readouterr().err and server.pool.size() == 0
    withRuns(tmp_path / "a", 1)
    assert not capsys.readouterr().err and server.pool.size() == 0       # no facts without permission
    Client(tmp_path / "a").allowCollection(True)
    withRuns(tmp_path / "a", 1)
    assert server.pool.size() == 2                   # only the runs after the permission
    Client(tmp_path / "b").disconnect()
    withRuns(tmp_path / "b", 1)
    withRuns(tmp_path / "b", 1)
    assert not capsys.readouterr().err and server.pool.size() == 2
    withRuns(tmp_path / "c", 1)
    Client(tmp_path / "c").allowUpload(False)
    withRuns(tmp_path / "c", 1)
    assert server.pool.size() == 2 and (tmp_path / "c" / MODEL).exists()


def test_a_server_that_is_away_does_not_stop_an_experiment(tmp_path, start):
    server, url = start()
    allowing(tmp_path / "a", url)
    server.shutdown()
    server.server_close()
    assert withRuns(tmp_path / "a", 1).experience.runs(packaged=False)
    assert Client(tmp_path / "a").settings["pauseUntil"] > 0
    with pytest.raises(ServerError, match="cannot be reached"):
        Client(tmp_path / "a").sync()
    assert Client(tmp_path / "a").pending()


def test_token_switch_and_limits_of_the_server(tmp_path, start, monkeypatch):
    server, url = start(token="secret")
    client = Client(tmp_path / "a")
    client.connect(url)
    with pytest.raises(ServerError, match="401"):
        client.download()
    monkeypatch.setenv(TOKEN, "secret")
    assert client.download() == 0
    _, closed = start("closed", uploads=False)
    client.connect(closed)
    client.allowCollection(True)
    withRuns(tmp_path / "a", 1)
    with pytest.raises(ServerError, match="403"):
        Client(tmp_path / "a").upload()

    def post(body, headers=None):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(urllib.request.Request(public + "/runs", body, headers or {}), timeout=10)
        return error.value.code
    _, public = start("public", public=True, hourly=4)
    assert post(b"no json") == 400 and post(b"[]") == 400
    assert post(json.dumps({"runs": [0] * (MOST + 1)}).encode()) == 400
    assert post(b"{}", {"Content-Length": str(2**40)}) == 413
    assert post(b"{}") == 429
    with pytest.raises(ValueError, match="other computers"):
        Server(Pool(tmp_path / "x", KEY), "0.0.0.0", 0)


def test_the_log_holds_no_addresses(tmp_path, capsys):
    server = Server(Pool(tmp_path / "server", KEY), port=0)
    for error in (ConnectionResetError("gone"), RuntimeError("broken")):
        try:
            raise error
        except Exception:
            server.handle_error(None, ("192.0.2.7", 1))
    server.server_close()
    assert capsys.readouterr().err == "error: RuntimeError: broken\n"


def test_the_size_of_the_pool_and_of_the_model_is_limited(tmp_path):
    records = [anonymous(run, "salt") for run in withRuns(tmp_path, 4).experience.runs(packaged=False)]
    pool = Pool(tmp_path / "server", KEY, capacity=3, newest=2)
    assert pool.add(records) == {"stored": 3, "known": 0, "rejected": 0, "full": 2}
    assert len(unpack(pool.collected()[0])) == 2


def test_the_four_modes(tmp_path, start):
    server, url = start()
    client = Client(tmp_path / "a")
    assert client.mode == "isolated"
    with pytest.raises(ServerError):
        client.setMode("upload-only")
    client.connect(url)
    client.allowCollection(True)
    assert client.mode == "bidirectional"
    for mode, sends, receives in (("upload-only", 1, False), ("isolated", 0, False), ("download-only", 0, True),
                                  ("bidirectional", 1, True)):
        (tmp_path / "a" / MODEL).unlink(missing_ok=True)
        Client(tmp_path / "a").setMode(mode)
        assert Client(tmp_path / "a").mode == mode
        before = server.pool.size()
        withRuns(tmp_path / "a", 0)
        assert (server.pool.size() - before, (tmp_path / "a" / MODEL).exists()) == (sends, receives), mode


def test_connect_checks_the_address(tmp_path):
    client = Client(tmp_path)
    for url in ("http://example.org", "ftp://example.org", "example.org", "https://user@example.org"):
        with pytest.raises(ValueError):
            client.connect(url)
    client.connect("https://example.org/")
    first = client.settings["salt"]
    client.connect("https://example.com")
    assert client.settings["salt"] != first and (tmp_path / SETTINGS).stat().st_mode & 0o077 == 0


def test_command_lines(tmp_path, start, monkeypatch, capsys):
    server, url = start()
    monkeypatch.setenv("ATFPM_HOME", str(tmp_path / "a"))
    withRuns(tmp_path / "a", 1)
    say = lambda *words: (clients.main(list(words)), capsys.readouterr().out)[1]
    assert len(say("preview").splitlines()) == 2
    assert "off" in say("connect", url, "--download-only")
    assert "nothing was sent" in say("sync")
    assert "which 2 runs teach" in say("upload", "on", "--all") and "atfpm-privacy" in say("sync")
    Client().allowCollection(True)
    assert "about 2 runs wait" in say("upload", "on", "--all")
    assert "about 2 new runs" in say("sync") and "'runs': 2" in say("status")
    assert "still work" in say("upload", "off") and "deleted" in say("disconnect", "--delete-model")
    assert clients.main(["sync"]) == 1
    monkeypatch.setenv(SECRET, KEY.decode())
    assert main(["--folder", str(tmp_path / "server"), "--export", str(tmp_path / "web" / "model.gz")]) == 0
    assert models.unpack((tmp_path / "web" / "model.gz").read_bytes()) == []      # too few runs for a model
