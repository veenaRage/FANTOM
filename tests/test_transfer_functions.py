"""Transfer learning of the mining functions, the store of the server that survives a restart, and its recommendations."""

import inspect
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

import atfpm
from atfpm import learning, patterns
from atfpm.agent import client as clients
from atfpm.agent.client import Client, ServerError
from atfpm.agent.experience import Experience, home
from atfpm.agent.features import features
from atfpm.agent.server import SECRET, TOKEN, Adviser, Pool, Server
from atfpm.agent.sharing import SETTINGS, unpack, validSettings
from atfpm.agent.transfer import reference
from atfpm.data.neighbours import Neighbours
from atfpm.data.synthetic import familyDatabase, randomDatabase

fernet = pytest.importorskip("cryptography.fernet")
KEY = fernet.Fernet.generate_key()
DATABASE = familyDatabase("groups", 300, 12, 1)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for name in ("CI", "DO_NOT_TRACK", "ATFPM_UPLOAD", TOKEN, SECRET):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(learning, "_exchange", learning._Exchange())
    monkeypatch.setattr(learning, "_budget", learning._Budget())
    learning._forget()


@pytest.fixture
def start(tmp_path):
    servers = []

    def serve(folder="server", adviser=False, persist=None, **options):
        pool = Pool(tmp_path / folder, KEY, persist=persist)
        server = Server(pool, port=0, adviser=Adviser(pool) if adviser else None, **options)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, f"http://127.0.0.1:{server.server_port}"
    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


def own():
    return Experience().runs(packaged=False)


def flush():
    learning._exchange.close(20)


def test_nothing_is_kept_or_sent_before_a_decision():
    assert len(atfpm.mine(DATABASE, 0.1))
    assert not (home() / "experience.sqlite").exists() and not (home() / SETTINGS).exists()
    assert atfpm.transferLearning() == {"model": "available", "statistics": "agents", "sendEvery": "call", "server": None,
                                        "refreshHours": 24, "autoConfigure": False, "collectData": None,
                                        "temporary": False}


def test_every_algorithm_reports_under_its_name(start):
    server, url = start()
    assert atfpm.setTransferLearning(server=url, collectData=True)["statistics"] == "server"
    near = Neighbours({item: set(DATABASE.itemNames) - {item} for item in DATABASE.itemNames})
    segmented = randomDatabase(60, 4, seed=1)
    object.__setattr__(segmented, "kind", atfpm.Kind.segmented)
    calls = {
        "mine": lambda: atfpm.mine(DATABASE, 0.1), "mineTopK": lambda: atfpm.mineTopK(DATABASE, 5),
        "mineCoverage": lambda: atfpm.mineCoverage(DATABASE, 0.2, 0.3, 0.5, maxLength=2),
        "frequent": lambda: patterns.frequent(DATABASE, 0.11),
        "correlated": lambda: patterns.correlated(DATABASE, 0.1, 0.2),
        "periodic": lambda: patterns.periodic(DATABASE, 0.1, 100),
        "partiallyPeriodic": lambda: patterns.partiallyPeriodic(DATABASE, 0.1, 5, 3),
        "segmentPeriodic": lambda: patterns.segmentPeriodic(segmented, 0.1),
        "georeferenced": lambda: patterns.georeferenced(DATABASE, near, 0.1),
        "georeferencedPeriodic": lambda: patterns.georeferencedPeriodic(DATABASE, near, 0.1, 100),
        "coverage": lambda: patterns.coverage(DATABASE, 0.2, 0.3, 0.5, maxLength=2)}
    for call in calls.values():
        call()
    flush()
    records = unpack(server.pool.collected()[0])
    assert {record["algorithmName"] for record in records} == set(calls)
    assert {r["algorithmName"]: r["family"] for r in records if r["algorithmName"] in patterns.__all__} == {
        name: name for name in patterns.__all__}
    assert not any(label in json.dumps(records) for label in DATABASE.names)
    assert len(records) == len(own())


def test_the_patterns_do_not_depend_on_transfer_learning(start, monkeypatch):
    monkeypatch.setattr(learning, "SHORTEST", 0)
    before = [list(atfpm.mine(DATABASE, 0.05)), list(patterns.periodic(DATABASE, 0.05, 50)), list(atfpm.mineTopK(DATABASE, 9))]
    atfpm.setTransferLearning(server=start()[1], autoConfigure=True)
    assert before == [list(atfpm.mine(DATABASE, 0.05)), list(patterns.periodic(DATABASE, 0.05, 50)),
                      list(atfpm.mineTopK(DATABASE, 9))]
    assert before[0] == list(atfpm.mine(DATABASE, 0.05, execution="auto", share=False))
    assert {run["chosenBy"]["execution"] for run in own()} == {"agent"}
    assert len(atfpm.mineCoverage(DATABASE, 0.2, 0.3, 0.5, maxLength=2, share=False))


def test_a_short_run_stays_as_it_is(monkeypatch):
    plain = atfpm.mine(DATABASE, 0.05)
    monkeypatch.setattr(learning, "SHORTEST", 1e9)
    short = atfpm.mine(DATABASE, 0.05, execution="auto")
    assert short.execution == plain.execution and list(short) == list(plain)
    assert atfpm.mine(DATABASE, 0.05, execution="auto", workers=2).execution["workers"] == 2
    found = atfpm.recommend(DATABASE, 0.05)          # a question is always answered
    assert "too short" not in found["reason"]


@pytest.mark.parametrize("origin, used", [("transfer", 3), ("default", None)])
def test_only_a_learned_setting_replaces_that_of_the_call(monkeypatch, origin, used):
    plain = atfpm.mine(DATABASE, 0.05).execution["workers"]
    setting = reference() | {"workers": 3}
    monkeypatch.setattr(learning, "_choose", lambda *_, **__: {"execution": setting, "origin": origin})
    assert atfpm.mine(DATABASE, 0.05, execution="auto").execution["workers"] == (used or plain)


@pytest.mark.parametrize("statistics, kept, sent", [("server", 1, 1), ("local", 1, 0), ("none", 0, 0)])
def test_where_the_statistics_go(start, statistics, kept, sent):
    server, url = start()
    settings = atfpm.setTransferLearning("latest+local", statistics, server=url, collectData=True)
    assert settings["statistics"] == statistics and settings["model"] == "latest+local"
    atfpm.mine(DATABASE, 0.1)
    atfpm.mine(DATABASE, 0.1, share=False)
    flush()
    assert (len(own()), server.pool.size()) == (kept, sent)


def test_sending_can_wait(start):
    server, url = start()
    atfpm.setTransferLearning(server=url, sendEvery="manual", collectData=True)
    atfpm.mine(DATABASE, 0.1)
    flush()
    assert server.pool.size() == 0 and atfpm.syncTransferLearning() == {"sent": 1, "sentModel": False, "received": None}
    client = Client()
    client._save(sendEvery="hour", uploadAfter=0)
    for expected in (1, 1):                          # the second upload is not due
        atfpm.mine(DATABASE, 0.2 + 0.1 * expected)
        Client().afterExperiment()
    assert server.pool.size() == 2


def test_what_the_models_learn_from(start):
    server, url = start()
    atfpm.setTransferLearning("available", "local")
    atfpm.mine(DATABASE, 0.1)
    everything = len(Experience().runs())
    assert everything > 1000
    atfpm.setTransferLearning("latest", server=url, statistics="local")
    assert len(Experience().runs()) == everything - 1
    atfpm.setTransferLearning("none")
    assert Experience().runs() == [] and atfpm.recommend(DATABASE, 0.1)["origin"] == "default"
    assert atfpm.setTransferLearning("available")["model"] == "available"
    assert len(Experience().runs()) == everything


def test_wrong_settings_are_explained(start):
    for wrong in (dict(model="best"), dict(statistics="cloud"), dict(sendEvery="year"), dict(refreshHours=0)):
        with pytest.raises(ValueError):
            atfpm.setTransferLearning(**wrong)
    with pytest.raises(ValueError, match="name a server"):
        atfpm.setTransferLearning("latest")
    with pytest.raises(ValueError, match="unencrypted"):
        atfpm.setTransferLearning(server="http://192.0.2.1:8765")
    with pytest.warns(UserWarning, match="could not be downloaded"):
        assert atfpm.setTransferLearning(server="127.0.0.1:9")["server"] == "http://127.0.0.1:9"


@pytest.mark.parametrize("given, insecure, url", [
    ("192.0.2.1", False, "https://192.0.2.1:8765"), ("192.0.2.1:9000", True, "http://192.0.2.1:9000"),
    ("::1", False, "http://[::1]:8765"), ("server.example", False, "https://server.example:8765"),
    ("https://a.hf.space", False, "https://a.hf.space")])
def test_addresses(given, insecure, url):
    assert learning._address(given, insecure) == url


def test_the_public_server_needs_a_notice_and_respects_the_environment(start, monkeypatch, capsys):
    server, url = start(public=True)
    monkeypatch.setattr(clients, "DEFAULT", url)
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    atfpm.mine(DATABASE, 0.1)
    assert not capsys.readouterr().err
    monkeypatch.delenv("DO_NOT_TRACK")
    atfpm.mine(DATABASE, 0.1)
    assert "upload off" in capsys.readouterr().err and not (home() / "experience.sqlite").exists() or not own()
    atfpm.mine(DATABASE, 0.1)
    flush()
    assert not capsys.readouterr().err and server.pool.size() == 0 and len(own()) == 1     # kept, but no facts without permission


def test_the_server_of_the_environment_is_used_without_a_notice(start, monkeypatch, capsys):
    server, url = start()
    monkeypatch.setenv(clients.ADDRESS, url)
    atfpm.mine(DATABASE, 0.1)
    flush()
    assert not capsys.readouterr().err and len(own()) == 1 and server.pool.size() == 0


def test_errors_never_reach_the_caller(monkeypatch, capsys):
    atfpm.setTransferLearning("available", "local")
    monkeypatch.setattr(learning, "_record", lambda *_: 1 / 0)
    monkeypatch.setitem(learning._state, "warned", False)
    assert len(atfpm.mine(DATABASE, 0.1)) and len(atfpm.mine(DATABASE, 0.1))
    assert capsys.readouterr().err.count("ZeroDivisionError") == 1
    with pytest.raises(TypeError):
        atfpm.mine(DATABASE)
    with pytest.raises(ValueError):
        atfpm.mine(DATABASE, 0)


def test_a_stopped_search_is_recorded_and_still_raises():
    atfpm.setTransferLearning("available", "local")
    with pytest.raises(atfpm.MiningStopped):
        atfpm.mine(DATABASE, 0.01, maxPatterns=5)
    assert [run["status"] for run in own()] == ["patterns"]


def test_recording_stays_cheap(monkeypatch):
    atfpm.setTransferLearning("available", "local")
    learning._budget.recording = 1e6
    atfpm.mine(DATABASE, 0.1)
    assert not (home() / "experience.sqlite").exists() or not own()


def test_the_signature_and_the_description_stay():
    for function in (atfpm.mine, patterns.periodic, atfpm.mineCoverage):
        assert "share" in inspect.signature(function).parameters and function.__doc__


# -- the server ----------------------------------------------------------------------------------------------------------------
def test_the_runs_survive_the_loss_of_the_disk(tmp_path, start):
    stays = tmp_path / "stays"
    server, url = start("first", persist=stays)
    atfpm.setTransferLearning(server=url, collectData=True)
    for minSup in (0.1, 0.2, 0.3):
        atfpm.mine(DATABASE, minSup)
        Client().upload()
    model = server.pool.collected()[0]
    assert server.pool.size() == 3 and len(list((stays / "runs").iterdir())) == 3
    assert not any(b"minSup" in path.read_bytes() for path in (stays / "runs").iterdir())
    shutil.rmtree(tmp_path / "first")
    again = Pool(tmp_path / "second", KEY, persist=stays)
    assert again.collected()[0] == model
    file = sorted((stays / "runs").iterdir())[0]
    file.write_text(file.read_text()[:50])           # a file that was cut off costs only its own runs
    assert Pool(tmp_path / "third", KEY, persist=stays).size() == 2
    with pytest.raises(ValueError, match="another key"):
        Pool(tmp_path / "fourth", fernet.Fernet.generate_key(), persist=stays)


def test_many_files_are_joined_without_loss(tmp_path, monkeypatch):
    monkeypatch.setattr("atfpm.agent.server.PARTS", 2)
    atfpm.setTransferLearning("available", "local")
    for minSup in (0.1, 0.2, 0.3, 0.4):
        atfpm.mine(DATABASE, minSup)
    pool = Pool(tmp_path / "a", KEY, persist=tmp_path / "stays")
    for _, record in Client().pending(earlier=True):
        pool.add([record])
    files = lambda: len(list((tmp_path / "stays" / "runs").iterdir()))
    assert files() == 4 and Pool(tmp_path / "b", KEY, persist=tmp_path / "stays").size() == 4
    assert files() == 1 and Pool(tmp_path / "c", KEY, persist=tmp_path / "stays").collected() == pool.collected()


def test_a_failing_store_loses_nothing(tmp_path, start, monkeypatch):
    server, url = start(persist=tmp_path / "stays")
    atfpm.setTransferLearning(server=url, sendEvery="manual", collectData=True)
    atfpm.mine(DATABASE, 0.1)
    keep = server.pool._keep
    monkeypatch.setattr(server.pool, "_keep", lambda rows: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(ServerError, match="503"):
        Client().upload()
    assert server.pool.size() == 0
    monkeypatch.setattr(server.pool, "_keep", keep)
    assert Client().upload() == 1 and server.pool.size() == 1


def test_the_server_recommends_and_keeps_its_models(tmp_path, start, monkeypatch):
    server, url = start(adviser=True, persist=tmp_path / "stays")
    client = Client()
    client.connect(url)
    client.allowCollection(True)
    found = features(DATABASE, "frequent", {"minSup": 0.1})
    with pytest.raises(ServerError, match="not trained"):
        client.recommend(found, "frequent", 4)
    assert server.adviser.refresh() and not server.adviser.refresh()
    answer = client.recommend(found, "frequent", 4)
    assert validSettings(answer["execution"]) and answer["execution"]["workers"] <= 4
    kept = (tmp_path / "stays" / "execution.npz.enc").read_bytes()
    monkeypatch.setattr("atfpm.agent.transfer._forest", lambda *_: pytest.fail("trained again after a restart"))
    again = Adviser(Pool(tmp_path / "new disk", KEY, persist=tmp_path / "stays"))
    assert again.refresh() and (tmp_path / "stays" / "execution.npz.enc").read_bytes() == kept
    assert again({"features": found, "family": "frequent", "maxWorkers": 4, "objective": "runtime"})["execution"] == answer["execution"]
    for wrong in ({}, [], {"features": found, "family": "x", "maxWorkers": 4, "objective": "runtime"},
                  {"features": found | {"rows": "many"}, "family": "frequent", "maxWorkers": 4, "objective": "runtime"},
                  {"features": found, "family": "frequent", "maxWorkers": True, "objective": "runtime"}):
        with pytest.raises(urllib.error.HTTPError, match="400"):
            urllib.request.urlopen(urllib.request.Request(url + "/recommend", json.dumps(wrong).encode()), timeout=10)
    client.allowUpload(False)
    with pytest.raises(ServerError, match="without permission"):
        client.recommend(found, "frequent", 4)


def test_models_that_cannot_be_stored_are_used(tmp_path, monkeypatch):
    adviser = Adviser(Pool(tmp_path / "server", KEY))
    monkeypatch.setattr(adviser.pool, "store", lambda *_: (_ for _ in ()).throw(OSError("full")))
    assert adviser.refresh() and adviser({"features": features(DATABASE, "frequent", {"minSup": 0.1}), "family": "frequent",
                                          "maxWorkers": 2, "objective": "memory"})


def test_a_client_without_scikit_learn_asks_the_server(start, monkeypatch):
    server, url = start(adviser=True)
    server.adviser.refresh()
    atfpm.setTransferLearning(server=url, collectData=True)

    def missing():
        raise ImportError("sklearn")
    monkeypatch.setattr(learning, "_configuration", missing)
    monkeypatch.setattr(learning, "_habits", lambda *_: {})
    asked = []
    original = Client.recommend
    monkeypatch.setattr(Client, "recommend", lambda self, *a: asked.append(1) or original(self, *a))
    found = atfpm.recommend(DATABASE, 0.1, workers=2)
    assert asked and found["execution"].workers <= 2
    atfpm.setTransferLearning("available", "local")
    assert atfpm.recommend(DATABASE, 0.1)["origin"] == "default"


def test_the_front_page(start):
    server, url = start()
    with urllib.request.urlopen(url + "/", timeout=10) as reply:
        assert b"0 runs" in reply.read()
    _, closed = start("closed", token="secret")
    with pytest.raises(urllib.error.HTTPError, match="401"):
        urllib.request.urlopen(closed + "/", timeout=10)


def test_a_thread_does_not_delay_the_end_of_the_program(start):
    server, url = start()
    atfpm.setTransferLearning(server=url, collectData=True)
    atfpm.mine(DATABASE, 0.1)
    began = time.monotonic()
    flush()
    assert time.monotonic() - began < 5 and server.pool.size() == 1


def test_the_functions_are_there_after_a_plain_import():
    code = "import atfpm; atfpm.patterns.periodic; atfpm.setTransferLearning; print('good')"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "good\n"
