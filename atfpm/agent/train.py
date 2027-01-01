"""The daily training: bring the models of this computer up to date with the runs of all its users.

    python -m atfpm.agent.train                                  read all runs, train, and store the models
    python -m atfpm.agent.train --merge /home/*/.cache/atfpm/experience.sqlite      first add the runs of other files
    python -m atfpm.agent.train --check                          also test whether your runs improve the prediction

The agents also learn after every experiment. This command is for many users: it collects their runs, exchanges them with a
server if there is one, and leaves models that every agent in the same folder can load at once. To run it every night at
two, add this line with ``crontab -e``:

    0 2 * * * /path/to/python -m atfpm.agent.train
"""

import argparse
import math
import sqlite3
import sys

import numpy as np

from atfpm.agent.agents import ConfigurationAgent
from atfpm.agent.client import Client, ServerError
from atfpm.agent.experience import Experience, home
from atfpm.agent.transfer import ThresholdTransfer, _predict, usable, vector


def check(runs: list[dict], own: list[dict]) -> dict | None:
    """How well the number of patterns is predicted for databases that the model has not seen: with and without the runs of
    the other databases of this computer. None if there are fewer than four databases to test with."""
    tested = [run for run in own if usable(run) and run["patterns"] is not None and not run["features"]["coverage"]]
    sources = sorted({run["source"] for run in tested})
    if len(sources) < 4:
        return None
    mine, errors = set(sources), {"with": {}, "without": {}}
    foreign = ThresholdTransfer([run for run in runs if run["source"] not in mine])
    for fold in range(min(4, len(sources))):
        held = set(sources[fold::4])
        model = ThresholdTransfer([run for run in runs if run["source"] not in held])
        tasks = {run["task"]: run for run in tested if run["source"] in held}
        for name, found in (("with", model), ("without", foreign)):
            if not found.ready:
                return None
            mean, _ = _predict(found.model, [vector(run["features"]) for run in tasks.values()])
            for run, value in zip(tasks.values(), mean):
                errors[name].setdefault(run["source"], []).append(abs(value - math.log10(1 + run["patterns"])))
    middle = lambda x: float(np.mean([np.mean(e) for e in x.values()]))
    return {"databases": len(sources), "with": 10 ** middle(errors["with"]), "without": 10 ** middle(errors["without"])}


def train(folder=None, merge=(), exchange: bool = True, test: bool = False, say=print) -> ConfigurationAgent:
    """What the command does; returns the agent with the new models."""
    folder = folder or home()
    experience = Experience(folder / "experience.sqlite")
    for path in merge:
        try:
            say(f"{path}: {experience.merge(path)} new runs")
        except (OSError, ValueError, sqlite3.Error) as error:
            say(f"{path}: skipped, {error}")
    if exchange:
        try:
            client = Client(folder)
            if client.settings["connected"]:
                found = client.sync()
                say(f"server ({client.mode}): " + ("the model of this computer was sent, " if found["sentModel"] else "")
                    + (f"facts about {found['sent']} runs were sent, " if client.collects else "")
                    + ("no new models" if found["received"] is None else f"{found['received']} models received"))
        except (ServerError, OSError, ValueError) as error:
            say(f"server: skipped, {error}")
    agent = ConfigurationAgent(experience)
    agent.train()
    own = experience.runs(packaged=False)
    for user, counts in experience.users().items():
        say(f"{user}: " + ", ".join(f"{number} {name}" for name, number in counts.items()))
    say(f"trained from {sum(map(usable, agent.runs))} runs, {len(own)} of them in {experience.path}")
    if test:
        found = check(agent.runs, own)
        say("check: at least four databases of your own are needed" if found is None else
            f"check on {found['databases']} databases, each held out: the predicted number of patterns is wrong by a factor of "
            f"{found['with']:.2f} with your other runs and {found['without']:.2f} without them")
    return agent


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m atfpm.agent.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merge", nargs="+", default=[], metavar="FILE", help="experience files of other users")
    parser.add_argument("--no-server", action="store_true", help="do not exchange runs with a server")
    parser.add_argument("--check", action="store_true", help="test the prediction on databases that are held out")
    options = parser.parse_args(arguments)
    train(merge=options.merge, exchange=not options.no_server, test=options.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
