"""Two questions that ATFPM asks now and then, after a task is done: for the permission to collect facts, and for feedback.

They come at random times, at most one at the end of a program, and only to a person: in a terminal in the foreground, never in a script
without one, nor if the program failed. Without an answer the program ends after :data:`PATIENCE` seconds. A notebook shows a line
instead. ``atfpm-privacy ask off``, ATFPM_ASK=off, DO_NOT_TRACK=1 and CI switch the questions off.

The permission is asked for (see :mod:`atfpm.privacy`) until there is an answer, but at most :data:`OFTEN` times. The rating goes to the
server of transfer learning with the version of ATFPM and nothing else. PyPI has no ratings; on GitHub, a star or a public comment needs
an account there, so that the addresses are only shown.
"""

import atexit
import json
import os
import random
import sys
import time

DAY = 86400
TASKS, OFTEN, PATIENCE = 3, 3, 30                    # tasks before the first question, requests for permission, seconds to answer
DAYS = {"permission": ((1, 7), (14, 45)), "feedback": ((7, 30), (45, 120))}      # until the first and until every later question
STAR = "https://github.com/veenaRage/atfpm"
RATE = "How do you find ATFPM? 1 = very poor ... 5 = very good, 0 = never ask again, Enter = skip: "

_done = {"tasks": 0, "registered": False}


def forbidden() -> bool:
    """Whether the environment switches the questions off."""
    from atfpm.agent.client import uploadsForbidden
    return os.environ.get("ATFPM_ASK", "").lower() in ("off", "0", "no", "false") or uploadsForbidden()


def interactive() -> bool:
    """Whether a person can answer: there is a terminal, and this program is in its foreground."""
    try:
        return sys.stdin.isatty() and sys.stderr.isatty() and os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except (AttributeError, OSError, ValueError):    # Windows, or a closed input
        return False


def done() -> None:
    """A task was completed. It never raises, and asks nothing yet, unless this is a notebook."""
    try:
        if forbidden():
            return
        _done["tasks"] += 1
        if "ipykernel" in sys.modules:
            if _done["tasks"] == 1 and (kind := due(1)):
                later(kind)
                print({"permission": "ATFPM: may it collect anonymous facts about your runs? Nothing is sent without a yes. Read and "
                                     "answer in a terminal: atfpm-privacy",
                       "feedback": f"ATFPM: how do you like it? Tell us: {_form()}      or star it: {STAR}"}[kind], file=sys.stderr)
        elif not _done["registered"] and interactive():
            _done["registered"] = True
            atexit.register(_finish, os.getpid())
    except Exception:                                # noqa: BLE001 - a question must never disturb the work
        pass


def _form(rating: int | None = None) -> str:
    from atfpm.feedback import feedbackLink
    return feedbackLink(rating=rating)


def _path():
    from atfpm.agent.experience import home
    return home() / "asked.json"


def _state() -> dict:
    try:
        found = json.loads(_path().read_text(encoding="utf-8"))
        return {"tasks": int(found["tasks"]), "permission": float(found["permission"]), "feedback": float(found["feedback"]),
                "asked": int(found["asked"])}
    except (OSError, ValueError, KeyError, TypeError):
        first = lambda kind: time.time() + DAY * random.uniform(*DAYS[kind][0])
        return {"tasks": 0, "permission": first("permission"), "feedback": first("feedback"), "asked": 0}


def _store(state: dict) -> None:
    from atfpm.conf.files import writeSafely
    writeSafely(_path(), json.dumps(state).encode())


def due(tasks: int) -> str | None:
    """Count the tasks, and return the question whose time has come: ``permission``, ``feedback`` or None."""
    from atfpm.agent.experience import home
    from atfpm.agent.sharing import readSettings
    settings, state = readSettings(home()), _state()
    state["tasks"] += tasks
    _store(state)
    if not settings["ask"] or settings["temporary"] or state["tasks"] < TASKS:
        return None
    shares = settings["connected"] and settings["upload"]        # else the answer would change nothing
    if shares and settings["collectData"] is None and state["asked"] < OFTEN and time.time() >= state["permission"]:
        return "permission"
    return "feedback" if time.time() >= state["feedback"] else None


def later(kind: str) -> None:
    """The next question of this kind comes at another random time."""
    state = _state()
    state[kind] = time.time() + DAY * random.uniform(*DAYS[kind][1])
    if kind == "permission":
        state["asked"] += 1
    else:                                            # not both questions on two days in a row
        state["permission"] = max(state["permission"], time.time() + DAY)
    _store(state)


def _read(question: str) -> str:
    """The line that the user types, or an empty one after a while."""
    import select
    print(question, end="", file=sys.stderr, flush=True)
    if not select.select([sys.stdin], [], [], PATIENCE)[0]:
        print(file=sys.stderr)
        return ""
    return sys.stdin.readline().strip()


def askPermission() -> None:
    """Ask whether facts about runs may be sent."""
    from atfpm import privacy
    from atfpm.agent.client import Client
    client = Client(timeout=10)
    print("\n" + privacy.TEXT.format(url=privacy.server(client)), file=sys.stderr)
    found = privacy.answer(_read(privacy.QUESTION))
    if found is not None:
        client.allowCollection(found)
        print(privacy.effect(client), file=sys.stderr)


def askFeedback() -> None:
    """Ask for a rating, send it, and tell where more can be said."""
    from atfpm import conf
    from atfpm.agent.client import Client, ServerError
    client = Client(timeout=5)
    sends = client.settings["connected"] and client.settings["upload"]
    if sends:
        print(f"\nYour rating goes to {client.settings['url']} with the version of ATFPM, and nothing else.", file=sys.stderr)
    found = _read(("" if sends else "\n") + RATE)
    if found == "0":
        conf.change(conf.permanentPath(client.folder), {("client", "ask"): False})
        print("ATFPM asks nothing any more. Ask for it again with: atfpm-privacy ask on", file=sys.stderr)
    if found not in tuple("12345"):
        return
    rating = int(found)
    if sends:
        try:
            client.rate(rating)
        except (ServerError, OSError):
            print("The server could not be reached, so that the rating was not sent.", file=sys.stderr)
    print("Thank you! " + (f"A star helps others to find ATFPM: {STAR}\n" if rating >= 4 else "")
          + f"Tell us more, in public on GitHub: {_form(rating)}", file=sys.stderr)


def _finish(process: int) -> None:
    """At the end of the program."""
    try:
        if os.getpid() != process or hasattr(sys, "last_exc") or forbidden() or not interactive():
            return
        if kind := due(_done["tasks"]):
            later(kind)
            {"permission": askPermission, "feedback": askFeedback}[kind]()
    except (Exception, KeyboardInterrupt):           # noqa: BLE001 - the work is done; the question does not matter
        print(file=sys.stderr)
