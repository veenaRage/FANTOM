"""No test may read or change the experience and the settings of the person who runs it, or talk to a server of theirs."""

import pytest

from atfpm import learning
from atfpm.agent import client


@pytest.fixture(autouse=True)
def _isolated(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("ATFPM_HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.delenv("ATFPM_SERVER_URL", raising=False)
    monkeypatch.delenv("ATFPM_CONF", raising=False)
    monkeypatch.setattr(client, "DEFAULT", None)     # the tests of the public server name one of their own
    monkeypatch.setenv("DO_NOT_TRACK", "1")          # for the programs that a test starts
    monkeypatch.setenv("ATFPM_ASK", "off")           # nobody is there to answer
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("user")))
    monkeypatch.setattr(learning, "_exchange", learning._Exchange())
    yield
    learning._exchange.close(30)                     # its thread must not outlive the environment of the test
    assert learning._exchange._thread is None or not learning._exchange._thread.is_alive()
