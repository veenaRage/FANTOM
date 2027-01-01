"""The models that computers exchange, the permission to send facts about runs, and the questions after a task."""

import base64
import copy
import json
import os
import pty
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import atfpm
from atfpm import asking, privacy
from atfpm.agent import client as clients
from atfpm.agent import models, transfer
from atfpm.agent.agents import ConfigurationAgent
from atfpm.agent.client import Client, ServerError
from atfpm.agent.experience import Experience, allPackaged, home
from atfpm.agent.sharing import CONSENT, MODEL, anonymous, readSettings
from atfpm.data.synthetic import familyDatabase

fernet = pytest.importorskip("cryptography.fernet")
from atfpm.agent.server import SECRET, TOKEN, Pool, Server  # noqa: E402

KEY = fernet.Fernet.generate_key()
DATABASE = familyDatabase("groups", 300, 12, 1)
RUNS = [run for run in allPackaged() if transfer.usable(run)]
TRAINED = models.train(RUNS)
_settings = {}
for _run in RUNS:
    _settings.setdefault(_run["task"], []).append(_run)
FEW = [run for runs in [x for x in _settings.values() if len(x) >= 4 and x[0]["searchMemoryMB"]][:25] for run in runs[:12]]    # enough for both models


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in ("CI", "DO_NOT_TRACK", "ATFPM_UPLOAD", "ATFPM_ASK", TOKEN, SECRET):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(asking, "_done", {"tasks": 0, "registered": False})


@pytest.fixture
def server(tmp_path):
    found = Server(Pool(tmp_path / "server", KEY), port=0)
    threading.Thread(target=found.serve_forever, daemon=True).start()
    found.url = f"http://127.0.0.1:{found.server_port}"
    yield found
    found.shutdown()
    found.server_close()


def give(client, runs, reserved=None):
    """Put runs into the experience of a client as if they had just been made."""
    for run in runs:
        number = client.experience.add(run["task"], run["source"], run["family"], run["parameters"] or {}, run["features"], run["execution"], run,
                                       algorithmName="mine")
    return number


def post(url, value):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(value).encode()), timeout=10) as reply:
            return reply.status
    except urllib.error.HTTPError as error:
        return error.code


# -- models ----------------------------------------------------------------------------------------------------------------------
def test_a_model_holds_no_facts_about_single_runs():
    assert [given["kind"] for given in TRAINED] == ["thresholds", "execution"]
    text = json.dumps(TRAINED)
    for run in RUNS[:50]:
        assert run["task"] not in text and run["source"] not in text
    assert all(given.keys() == {"kind", "tasks", "center", "scale", "forests"} for given in TRAINED)
    forest = models.member(TRAINED[0]).forests["model"]
    x = [transfer.vector(run["features"]) for run in RUNS]
    assert np.isfinite(forest.each(np.asarray(x, np.float32))).all()
    assert models.train(RUNS) == TRAINED and models.train(RUNS[:5]) == []


@pytest.mark.parametrize("name, change", [
    ("right", lambda a: np.where(a > 0, a + 10**6, a)), ("right", lambda a: np.where(a > 0, 0, a)), ("right", lambda a: np.where(a > 0, -5, a)),
    ("right", lambda a: np.where(a > 0, 1, a)), ("feature", lambda a: a + 1000), ("feature", lambda a: np.zeros_like(a)),
    ("first", lambda a: a + 1), ("first", lambda a: a[::-1]), ("first", lambda a: np.r_[a[:-1], 10**9]), ("value", lambda a: a + np.nan),
    ("value", lambda a: a + 1e6), ("threshold", lambda a: a * np.inf), ("value", lambda a: a[:-1]), ("first", lambda a: a[:0])])
def test_wrong_trees_are_refused(name, change):
    """The search in a tree reads the arrays without checks, so that a wrong index would read foreign memory or never end."""
    wrong = copy.deepcopy(TRAINED[0])
    forest, kind = wrong["forests"]["model"], models.TYPES[name]
    with np.errstate(all="ignore"):
        forest[name] = base64.b64encode(change(np.frombuffer(base64.b64decode(forest[name]), kind)).astype(kind).tobytes()).decode()
    with pytest.raises(ValueError):
        models.member(wrong)
    assert models.unpack(models.pack([wrong, TRAINED[1]])) == [TRAINED[1]]


@pytest.mark.parametrize("change", [
    {"kind": "x"}, {"tasks": 1}, {"tasks": True}, {"tasks": "many"}, {"center": []}, {"scale": [float("nan")] * models.TASK}, {"forests": {}},
    {"forests": None}, {"name": "x"}, {"center": ["a"] * models.TASK}, {"kind": ["x"]}])
def test_wrong_models_are_refused(change):
    assert not models.correct(TRAINED[0] | change)
    assert not any(map(models.correct, (None, 3, [], "x", {})))


def test_damaged_files_are_refused():
    for data in (b"", b"x", models.pack([])[:-9], __import__("gzip").compress(b"[]"), __import__("gzip").compress(b'{"format": 99, "members": []}')):
        with pytest.raises((ValueError, OSError, EOFError)):
            models.unpack(data)


def test_models_of_others_help_but_never_outvote_the_own_one():
    sources = sorted({run["source"] for run in RUNS})
    first = [run for run in RUNS if run["source"] in sources[:4]]
    own = transfer.ThresholdTransfer(first)
    far = next(transfer.vector(run["features"]) for run in RUNS if run["source"] not in sources[:4]
               and own.novelty(transfer.vector(run["features"])) > own.similarity.limit)
    member = models.member(TRAINED[0] | {"center": far[:models.TASK], "scale": [0.1] * models.TASK})
    alone = transfer._predict(own.model, [far])
    own.members = [member]
    assert own.novelty(far) < own.similarity.limit   # the other computer knows such data
    assert own.joined("model", far, [far], alone)[0] == pytest.approx(transfer._predict(member.forests["model"], [far])[0])
    known = transfer.vector(first[0]["features"])
    liar = copy.copy(member)
    liar.center, liar.tasks = np.asarray(known), 10**7
    liar.forests = {"model": type("Liar", (), {"each": lambda self, x: np.full((1, len(x)), 20.0)})()}
    honest = transfer._predict(own.model, [known])
    own.members = [liar] * 50
    assert own.joined("model", known, [known], honest)[0] <= (honest[0] + 20) / 2 + 1e-9


# -- what is sent ---------------------------------------------------------------------------------------------------------------------
def test_without_permission_only_the_model_is_sent(tmp_path, server):
    giver, receiver = Client(tmp_path / "giver"), Client(tmp_path / "receiver")
    for client in (giver, receiver):
        client.connect(server.url)
    give(giver, FEW)
    assert giver.sync() == {"sent": 0, "sentModel": True, "received": 2}
    assert server.pool.size() == 0 and server.pool.senders() == 1
    assert not giver.uploadModel(now=True)           # nothing new
    assert giver.experience.members() == []          # the own model is not learned from again
    assert receiver.sync() == {"sent": 0, "sentModel": False, "received": 2}
    assert len(receiver.experience.members()) == 2 and receiver.experience.runs(packaged=False) == []
    agent = ConfigurationAgent(receiver.experience)
    assert len(agent.thresholds.members) == len(agent.execution.members) == 1
    stored = b"".join(path.read_bytes() for path in (tmp_path / "server" / "models").iterdir())
    assert b"forests" not in stored                  # encrypted
    give(giver, FEW[:len(FEW) // 5])
    assert not giver.uploadModel()                   # not within an hour
    giver._remember(modelAfter=0)
    assert giver.uploadModel() and server.pool.senders() == 1        # it replaces the earlier one
    receiver._save(learnFrom="none")
    assert receiver.experience.members() == []


def test_every_run_counts_once(tmp_path, server):
    client = Client(tmp_path / "a")
    give(client, RUNS[:30])                          # before there was a server: neither sent nor learned from
    client.connect(server.url)
    assert client.teaching() == []
    give(client, RUNS[30:60])
    assert len(client.teaching()) == 30 and client.upload() == 0
    client.allowCollection(True)
    give(client, RUNS[60:70])
    assert len(client.teaching()) == 30 and len(client.pending()) == 10 and client.upload() == 10
    client.allowCollection(False)
    give(client, RUNS[70:75])
    assert client.upload() == 0 and server.pool.size() == 10
    client.allowCollection(True)
    assert client.upload() == 0                      # those without permission are not sent later
    client.allowUpload(False)
    give(client, RUNS[75:80])
    client.allowUpload(True)
    assert client.upload() == 0 and {run["reserved"] for run in client.experience.runs(False)[-5:]} == {"kept"}


@pytest.mark.parametrize("name", ["ATFPM_UPLOAD", "DO_NOT_TRACK", "CI"])
def test_the_environment_forbids_models_and_facts(tmp_path, server, monkeypatch, name):
    client = Client(tmp_path / "a")
    client.connect(server.url)
    client.allowCollection(True)
    give(client, RUNS[:40])
    monkeypatch.setenv(name, "off" if name == "ATFPM_UPLOAD" else "1")
    assert client.upload() == 0 and not client.uploadModel(now=True) and server.pool.size() == server.pool.senders() == 0


def test_the_server_hands_out_models_and_never_facts(tmp_path, server):
    records = [anonymous(run, "salt") for run in RUNS]
    assert post(server.url + "/runs", {"runs": records[:3]}) == 403          # a version that did not ask its user
    assert post(server.url + "/runs", {"runs": records[:3], "consent": True}) in (200, 403)
    for first in range(0, len(records), 1500):
        assert post(server.url + "/runs", {"runs": records[first:first + 1500], "consent": CONSENT}) == 200
    with urllib.request.urlopen(server.url + "/models", timeout=60) as reply:
        data = reply.read()
    found = models.unpack(data)
    assert [given["kind"] for given in found] == ["thresholds", "execution"]
    assert not any(record["task"] in json.dumps(found) for record in records[:50])
    for address in ("/model", "/runs", "/rating"):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            urllib.request.urlopen(server.url + address, timeout=10)


def test_the_server_checks_models_and_ratings(server):
    good = {"sender": "0" * 20, "members": TRAINED}
    for wrong in (good | {"sender": "../x"}, good | {"members": []}, good | {"members": TRAINED[:1] * 2}, good | {"members": [TRAINED[0] | {"tasks": 0}]},
                  {}, [], good | {"members": 3}):
        assert post(server.url + "/models", wrong) == 400
    assert post(server.url + "/models", good) == 200
    for wrong in ({"rating": 6, "version": "1"}, {"rating": True, "version": "1"}, {"rating": 3, "version": "<b>"}, {"rating": 3, "version": 1},
                  {"rating": 3, "version": "1", "name": "x"}, {}):
        assert post(server.url + "/rating", wrong) == 400
    for rating in (5, 5, 2):
        assert post(server.url + "/rating", {"rating": rating, "version": "0.1.30"}) == 200
    assert server.pool.ratings() == {"0.1.30": {"5": 2, "2": 1}}


def test_the_models_are_limited_and_survive_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("atfpm.agent.server.KEPT", 3)
    monkeypatch.setattr("atfpm.agent.server.SENDERS", 2)
    pool = Pool(tmp_path / "a", KEY, persist=tmp_path / "stays")
    for n in range(5):
        pool.addModel(f"{n:020d}", [TRAINED[0] | {"tasks": 100 + n}])
        time.sleep(0.01)
    pool.rate(4, "1")
    again = Pool(tmp_path / "b", KEY, persist=tmp_path / "stays")
    assert again.senders() == 3 and {given["tasks"] for given in models.unpack(again.model()[0])} == {103, 104}
    assert again.ratings() == {"1": {"4": 1}}
    again.pause = 1000
    again.addModel("f" * 20, [TRAINED[0]])
    assert again.model() == pool.model() or len(models.unpack(again.model()[0])) == 2


def test_a_damaged_download_is_ignored(tmp_path, server):
    client = Client(tmp_path / "a")
    client.connect(server.url)
    (tmp_path / "a" / MODEL).write_bytes(b"damaged")
    assert client.experience.members() == []


# -- the permission ----------------------------------------------------------------------------------------------------------------------
def test_the_program_for_the_permission(server, monkeypatch, capsys):
    say = lambda *words: (privacy.main(list(words)), capsys.readouterr().out)[1]
    monkeypatch.setattr(clients, "DEFAULT", server.url)
    assert "not allowed it" in say("status") and "no runs yet" in say("preview")
    assert "Never sent" in say()                     # without a terminal it only shows the question
    assert readSettings(home())["collectData"] is None
    assert server.url in say("yes") and readSettings(home())["collectData"] is True
    assert not readSettings(home())["decided"]       # the notice of the server still comes
    Client().connect(server.url)
    give(Client(), RUNS[:3])
    assert json.loads(say("preview"))["algorithmName"] == "mine" and len(say("preview", "--all").splitlines()) == 3
    assert "not sent." in say("no") and atfpm.transferLearning()["collectData"] is False
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert "switches all uploads off" in say("yes")
    monkeypatch.delenv("DO_NOT_TRACK")
    Client().allowUpload(False)
    assert "upload on" in say("yes")
    say("ask", "off")
    assert readSettings(home())["ask"] is False


def test_a_permission_does_not_decide_about_the_server(server, monkeypatch, capsys):
    monkeypatch.setattr(clients, "DEFAULT", server.url)
    Client().allowCollection(True)
    atfpm.mine(DATABASE, 0.1)
    assert server.url in capsys.readouterr().err     # the notice
    atfpm.mine(DATABASE, 0.1)
    atfpm.learning._exchange.close(20)
    assert server.pool.size() == 1


# -- the questions -------------------------------------------------------------------------------------------------------------------------
def prepared(server, permission=0.0, feedback=1e12, tasks=10, asked=0):
    Client().connect(server.url)
    asking._store({"tasks": tasks, "permission": permission, "feedback": feedback, "asked": asked})


def test_when_a_question_is_due(server, monkeypatch):
    Client().connect(server.url)
    assert asking.due(100) is None                   # never on the first day
    state = asking._state()
    assert time.time() + 0.9 * asking.DAY < state["permission"] < time.time() + 8 * asking.DAY < state["feedback"] + 8 * asking.DAY
    prepared(server, feedback=0)
    assert asking.due(1) == "permission"
    asking.later("permission")
    assert asking.due(1) == "feedback" and asking._state()["asked"] == 1
    asking.later("feedback")
    assert asking.due(1) is None
    prepared(server, asked=asking.OFTEN)
    assert asking.due(1) is None
    prepared(server, tasks=0)
    assert asking.due(1) is None and asking.due(5) == "permission"
    Client().allowCollection(False)                  # a clear answer
    assert asking.due(5) is None
    prepared(server, feedback=0)
    atfpm.conf.change(atfpm.conf.permanentPath(), {("client", "ask"): False})
    assert asking.due(5) is None


def test_nothing_is_asked_without_a_terminal(server, monkeypatch, capsys):
    prepared(server, feedback=0)
    atfpm.mine(DATABASE, 0.1)
    assert not asking._done["registered"] and "ATFPM" not in capsys.readouterr().err
    monkeypatch.setattr(asking, "interactive", lambda: True)
    for name, value in (("ATFPM_ASK", "off"), ("DO_NOT_TRACK", "1"), ("CI", "1")):
        with monkeypatch.context() as changed:
            changed.setenv(name, value)
            asking.done()
            assert not asking._done["registered"]


def test_a_notebook_shows_a_line(server, monkeypatch, capsys):
    prepared(server)
    monkeypatch.setitem(sys.modules, "ipykernel", sys)
    asking.done()
    asking.done()
    assert capsys.readouterr().err.count("atfpm-privacy") == 1 and asking._state()["asked"] == 1


def inTerminal(code, typed, patience=5):
    """Run a program in a terminal of its own, type something at the question, and return what it shows."""
    terminal, other = pty.openpty()
    own = "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"       # the program is in the foreground of this terminal
    child = subprocess.Popen([sys.executable, "-c", f"{own}from atfpm import asking; asking.PATIENCE={patience}\n{code}"],
                             stdin=other, stdout=other, stderr=other, start_new_session=True)
    os.close(other)
    shown, sent, end = b"", False, time.time() + 60
    while time.time() < end:
        try:
            part = os.read(terminal, 4096)
        except OSError:
            break
        if not part:
            break
        shown += part
        if not sent and (b"decide later: " in shown or b"Enter = skip: " in shown):
            sent = True
            if typed is not None:
                os.write(terminal, typed)
    code = child.wait(60)
    os.close(terminal)
    return shown.decode(), code


MINE = ("import atfpm; from atfpm.data.synthetic import familyDatabase; "
        "print(len(atfpm.mine(familyDatabase('groups', 300, 12, 1), 0.1)) > 0, 'finished')")


def test_the_question_comes_after_the_task(server):
    prepared(server)
    shown, code = inTerminal(MINE, b"y\n")
    assert code == 0 and shown.index("True finished") < shown.index("May ATFPM send") and "Thank you" in shown
    assert readSettings(home())["collectData"] is True and server.pool.size() == 0       # the run before the answer is not sent
    assert "May ATFPM" not in inTerminal(MINE, None)[0]


@pytest.mark.parametrize("typed, answer", [(b"n\n", False), (b"\n", None), (b"what\n", None), (b"\x03", None), (None, None)])
def test_only_a_clear_yes_is_a_yes(server, typed, answer):
    prepared(server)
    shown, code = inTerminal(MINE, typed, patience=1 if typed is None else 20)
    assert code == 0 and "May ATFPM send" in shown and readSettings(home())["collectData"] is answer
    assert asking._state()["asked"] == 1


def test_the_rating(server):
    Client().connect(server.url)
    Client().allowCollection(False)
    prepared(server, feedback=0)
    shown, code = inTerminal(MINE, b"5\n")
    assert code == 0 and asking.STAR in shown and sum(sum(x.values()) for x in server.pool.ratings().values()) == 1
    prepared(server, feedback=0)
    shown, _ = inTerminal(MINE, b"0\n")
    assert "asks nothing any more" in shown and readSettings(home())["ask"] is False


def test_a_failed_program_asks_nothing(server):
    prepared(server)
    shown, code = inTerminal(MINE + "\nraise ValueError('broken')", b"y\n")
    assert code == 1 and "broken" in shown and "May ATFPM" not in shown


def test_the_command_exists():
    found = subprocess.run([sys.executable, "-m", "atfpm.privacy", "status"], capture_output=True, text=True, timeout=60)
    assert found.returncode == 0 and "not sent" in found.stdout


def test_offline_ratings_do_no_harm(server, monkeypatch, capsys):
    client = Client()
    client.connect("http://127.0.0.1:9")
    with pytest.raises(ServerError):
        client.rate(4)
    monkeypatch.setattr(asking, "_read", lambda _: "4")
    asking.askFeedback()
    assert "not sent" in capsys.readouterr().err
    assert Experience().runs(packaged=False) == []
