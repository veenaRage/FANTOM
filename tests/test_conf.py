"""The configuration: a file that stays, a program that changes it, and temporary settings that leave no trace."""

import json
import sys
import threading

import pytest

import atfpm
from atfpm import conf, learning
from atfpm.agent.client import Client, ServerError
from atfpm.agent.experience import Experience, home
from atfpm.agent.server import SECRET, TOKEN, Pool, Server, configured
from atfpm.agent.sharing import MODEL, SETTINGS, readSettings
from atfpm.conf.__main__ import main
from atfpm.data.synthetic import familyDatabase

fernet = pytest.importorskip("cryptography.fernet")
KEY = fernet.Fernet.generate_key()
DATABASE = familyDatabase("groups", 200, 8, 1)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for name in ("CI", "DO_NOT_TRACK", "ATFPM_UPLOAD", TOKEN, SECRET):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(learning, "_exchange", learning._Exchange())
    monkeypatch.setattr(learning, "_budget", learning._Budget())
    yield
    conf.use()


@pytest.fixture
def start(tmp_path):
    servers = []

    def serve(folder):
        server = Server(Pool(tmp_path / folder, KEY), port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, f"http://127.0.0.1:{server.server_port}"
    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


def write(path, text):
    path.write_text(text)
    return path


def test_the_program_changes_the_permanent_file(capsys):
    path = conf.permanentPath()
    assert path.parent == home() and main(["set", "model=available", "statistics=local", "server.port=9000"]) == 0
    assert atfpm.transferLearning()["statistics"] == "local" and configured() == {"port": 9000}
    path.write_text("# mine\n" + path.read_text())
    assert main(["set", "sendEvery=day"]) == 0 and main(["unset", "port"]) == 0
    text = path.read_text()
    assert text.startswith("# mine\n") and "sendEvery = day" in text and "port" not in text
    assert conf.read(path)["client", "statistics"] == "local"
    capsys.readouterr()
    assert main(["show"]) == 0
    shown = capsys.readouterr().out
    assert "client.sendEvery" in shown and "file" in shown and "default" in shown
    assert main(["keys"]) == main(["path"]) == 0


@pytest.mark.parametrize("wrong", ["model=best", "color=red", "statistics", "refreshHours=-1", "autoConfigure=maybe",
                                   "server=http://192.0.2.1", "server=example.org", "model=latest"])
def test_the_program_refuses_mistakes_and_keeps_the_file(wrong, capsys):
    main(["set", "statistics=local"])
    before = conf.permanentPath().read_text()
    assert main(["set", wrong]) == 1 and "error" in capsys.readouterr().err
    assert conf.permanentPath().read_text() == before


def test_a_mistake_in_the_file_stops_sharing_and_not_mining(start, capsys):
    server, url = start("a")
    atfpm.setTransferLearning(server=url)
    path = conf.permanentPath()
    path.write_text(path.read_text().replace("statistics = server", "statistics = sever"))
    assert len(atfpm.mine(DATABASE, 0.1))
    learning._exchange.close(10)
    assert "sever" in capsys.readouterr().err and server.pool.size() == 0 and Experience().runs(packaged=False) == []


def test_another_file_can_be_made_checked_and_loaded(tmp_path, capsys):
    other = tmp_path / "my.conf"
    assert main(["set", "--conf", str(other), "statistics=none", "sendEvery=hour"]) == 0
    assert not conf.permanentPath().exists() and main(["check", str(other)]) == 0
    assert main(["load", str(other)]) == 0 and atfpm.transferLearning()["sendEvery"] == "hour"
    assert atfpm.setTransferLearning(conf=write(other, "[client]\nstatistics = local\n"))["statistics"] == "local"
    assert atfpm.setTransferLearning(statistics="none", conf=other)["statistics"] == "none"
    assert main(["check", str(write(other, "nonsense"))]) == main(["load", str(tmp_path / "missing")]) == 1


def test_a_file_can_be_used_for_one_program(tmp_path, capfd):
    main(["set", "statistics=local"])
    before = conf.permanentPath().read_text()
    other = write(tmp_path / "my.conf", "[client]\nstatistics = none\n")
    code = "import atfpm; s = atfpm.transferLearning(); print('found', s['statistics'], s['temporary'])"
    assert main(["run", str(other), "--", sys.executable, "-c", code]) == 0
    assert "found none True" in capfd.readouterr().out
    assert conf.permanentPath().read_text() == before and atfpm.transferLearning()["statistics"] == "local"
    assert main(["run", str(other)]) == 1


def test_temporary_settings_end_and_leave_no_trace(start):
    usual, url = start("usual")
    other, elsewhere = start("other")
    atfpm.setTransferLearning(server=url, sendEvery="manual", collectData=True)
    atfpm.mine(DATABASE, 0.1)                        # waits for the usual server
    files = {path: path.read_bytes() for path in (conf.permanentPath(), home() / SETTINGS, home() / MODEL)}
    with conf.use(statistics="none", model="none"):
        assert atfpm.transferLearning()["temporary"] and Experience().runs() == []
        atfpm.mine(DATABASE, 0.2)
    with conf.use(statistics="local"):
        atfpm.mine(DATABASE, 0.3)
    with conf.use(server=elsewhere, sendEvery="call"):
        atfpm.mine(DATABASE, 0.4)
        with pytest.raises(ServerError, match="temporary"):
            Client().disconnect()
        with pytest.raises(ValueError, match="temporary"):
            atfpm.setTransferLearning(statistics="none")
    assert {path: path.read_bytes() for path in files} == files
    assert not atfpm.transferLearning()["temporary"] and atfpm.transferLearning()["server"] == url
    assert (usual.pool.size(), other.pool.size()) == (0, 1)
    assert atfpm.syncTransferLearning()["sent"] == 1 and usual.pool.size() == 1
    Client().allowUpload(True, earlier=True)
    Client().upload()
    assert usual.pool.size() == 1                    # not even with all earlier runs


def test_a_temporary_run_does_not_hide_a_permanent_one(start):
    server, url = start("a")
    atfpm.setTransferLearning(server=url, sendEvery="manual", collectData=True)
    atfpm.mine(DATABASE, 0.1)
    assert atfpm.setTransferLearning(sendEvery="call", permanent=False)["temporary"]
    atfpm.mine(DATABASE, 0.2)
    assert Client().upload() == 1 and Client().upload() == 0
    conf.use()
    assert Client().upload() == 1 and server.pool.size() == 2


def test_a_file_that_was_edited_by_hand_works_at_once(start):
    server, url = start("a")
    atfpm.setTransferLearning("available", "local")
    atfpm.mine(DATABASE, 0.1)                        # made while nothing was shared
    write(conf.permanentPath(), f"[client]\nserver = {url}\nmodel = latest+local\nstatistics = server\ncollectData = true\n")
    atfpm.mine(DATABASE, 0.2)
    learning._exchange.close(20)
    assert server.pool.size() == 1 and len(Experience().runs(packaged=False)) == 2


def test_runs_from_a_time_without_uploads_stay_after_an_edit_by_hand(start):
    server, url = start("a")
    atfpm.setTransferLearning(server=url, sendEvery="manual", collectData=True)
    path = conf.permanentPath()
    text = path.read_text()
    path.write_text(text.replace("statistics = server", "statistics = local"))
    atfpm.mine(DATABASE, 0.1)
    path.write_text(text)
    assert Client().upload() == 0
    Client().allowUpload(True, earlier=True)
    assert Client().upload() == 1


def test_settings_of_an_earlier_version_are_taken_over(tmp_path):
    old = {"url": "https://example.org", "connected": True, "upload": False, "download": True, "sentUpTo": 4, "salt": "ab",
           "model": '"x"', "decided": True}
    (home() / SETTINGS).write_text(json.dumps(old))
    assert readSettings(home())["url"] == old["url"] and Client().mode == "download-only"
    Client().allowUpload(True)
    assert conf.read(conf.permanentPath())["client", "statistics"] == "server"
    after = readSettings(home())
    assert (after["salt"], after["model"], after["download"]) == ("ab", '"x"', True)
    assert not {"url", "upload"} & json.loads((home() / SETTINGS).read_text()).keys()


def test_the_server_program_reads_its_section(tmp_path):
    file = write(tmp_path / "s.conf", "[server]\nport = 9001\npublic = true\nuploads = false\nkeyFile = /k\n")
    assert configured(file) == {"port": 9001, "public": True, "no_uploads": True, "key_file": "/k"}


def test_a_slow_upload_does_not_undo_a_later_decision(start, monkeypatch):
    server, url = start("a")
    atfpm.setTransferLearning("latest", "local", server=url)
    atfpm.mine(DATABASE, 0.1)
    atfpm.setTransferLearning(statistics="server", sendEvery="manual", collectData=True)
    atfpm.mine(DATABASE, 0.2)
    slow, original = Client(), Client._request

    def request(self, *arguments, **options):        # meanwhile, the user allows the earlier runs
        monkeypatch.setattr(Client, "_request", original)
        Client().allowUpload(True, earlier=True)
        return original(self, *arguments, **options)
    monkeypatch.setattr(Client, "_request", request)
    assert slow.upload() == 1 and Client().settings["sentUpTo"] == 0
    assert Client().upload() == 1 and server.pool.size() == 2
