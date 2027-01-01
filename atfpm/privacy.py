"""The permission to collect anonymous facts about runs. Without a yes, nothing of this kind leaves the computer.

    atfpm-privacy                show what is allowed, and ask
    atfpm-privacy yes            allow it for the runs from now on
    atfpm-privacy no             forbid it
    atfpm-privacy preview        show exactly the facts that would be sent (--all: of every run)
    atfpm-privacy ask off        never ask after a task, neither for permission nor for feedback (on: ask again)

``python -m atfpm.privacy`` is the same. The answer is kept as ``collectData`` in the configuration (see :mod:`atfpm.conf`).
Transfer learning is another matter: it exchanges models, and works with either answer.
"""

import argparse
import json
import sys

TEXT = """May ATFPM send anonymous facts about your runs to {url}?

  Sent         the size and shape of the data as numbers, the thresholds and settings, the kind and number of patterns, runtime, memory
               and energy, and the processor, memory, graphics card and system of the computer
  Never sent   your data, the names of items, the patterns, file names, your name, the name of the computer
  Used for     better recommendations of ATFPM for everybody. The server hands out only the models that it learns, not the facts.

The facts can hint at something, for example how large your data is. Only runs from now on are sent. You can change your answer at any
time with: atfpm-privacy no. What was sent before cannot be deleted then, since nobody can tell which facts are yours.
See them first with: atfpm-privacy preview"""
QUESTION = "Do you allow it? y = yes, n = no, Enter = decide later: "


def server(client) -> str:
    """The address of the server to which the facts go."""
    from atfpm.agent import client as clients
    return client.settings["url"] or clients.DEFAULT or "the server that you connect to"


def effect(client) -> str:
    """What the present answer means, in words."""
    allowed, settings = client.settings["collectData"], client.settings
    if not allowed:
        return "Facts about runs are not sent" + ("." if allowed is False else ", since you have not allowed it.") + (
            " The model that your runs teach is sent; switch that off with: python -m atfpm.agent.client upload off" if settings["upload"] else "")
    from atfpm.agent.client import uploadsForbidden
    if uploadsForbidden():
        return "You have allowed to send facts about runs, but the environment switches all uploads off."
    if not settings["upload"] and settings["decided"]:
        return ("You have allowed to send facts about runs, but uploads are switched off. Switch them on with: "
                "python -m atfpm.agent.client upload on")
    return f"Anonymous facts about the runs from now on are sent to {server(client)}. Thank you!"


def answer(text: str) -> bool | None:
    """True or False for a clear yes or no, else None."""
    return {"y": True, "yes": True, "n": False, "no": False}.get(text.strip().lower())


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="atfpm-privacy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("yes", help="allow it")
    commands.add_parser("no", help="forbid it")
    commands.add_parser("status", help="show what is allowed")
    preview = commands.add_parser("preview", help="show the facts that would be sent")
    preview.add_argument("--all", action="store_true", help="of every run, not only of the last one")
    ask = commands.add_parser("ask", help="whether ATFPM may ask after a task")
    ask.add_argument("switch", choices=("on", "off"))
    options = parser.parse_args(arguments)
    from atfpm import conf
    from atfpm.agent.client import Client, ServerError
    try:
        client = Client()
        if options.command == "preview":
            runs = [record for _, record in client.pending(earlier=True)]
            if not runs:
                print("There are no runs yet that could be shown.")
            for record in runs if options.all else runs[-1:]:
                print(json.dumps(record, indent=None if options.all else 1))
            return 0
        if options.command == "ask":
            conf.change(conf.permanentPath(client.folder), {("client", "ask"): options.switch == "on"})
            print("ATFPM asks now and then after a task." if options.switch == "on" else "ATFPM asks nothing any more.")
            return 0
        if options.command in ("yes", "no"):
            client.allowCollection(options.command == "yes")
        elif options.command is None:
            print(TEXT.format(url=server(client)) + f"\n\nNow: {effect(client)}\n")
            if not sys.stdin.isatty():
                print("Answer with: atfpm-privacy yes, or: atfpm-privacy no")
                return 0
            try:
                found = answer(input(QUESTION))
            except (EOFError, KeyboardInterrupt):
                found = None
                print()
            if found is None:
                print("Nothing was changed.")
                return 0
            client.allowCollection(found)
        print(effect(client))
    except (OSError, ValueError, ServerError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
