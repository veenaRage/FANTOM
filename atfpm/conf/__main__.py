"""The program ``atfpm-conf``, also ``python -m atfpm.conf``: shows and changes the configuration.

    atfpm-conf                                   show what is in force, and where each value comes from
    atfpm-conf set model=latest statistics=local     change the permanent file
    atfpm-conf set server.port=8766              a setting of the server program
    atfpm-conf set --conf my.conf sendEvery=day  change or make another file
    atfpm-conf unset sendEvery                   go back to the default
    atfpm-conf load my.conf                      take over the values of another file, permanently
    atfpm-conf run my.conf -- python script.py   use another file only while this program runs
    atfpm-conf check my.conf                     look for mistakes in a file
    atfpm-conf keys                              all settings and their meaning
    atfpm-conf path                              the place of the permanent file
"""

import argparse
import os
import subprocess
import sys

from atfpm import conf


def _show(path) -> None:
    permanent = conf.read(path) if path.exists() else {}
    print(f"{path}" + ("" if permanent else " (nothing is set)"))
    if os.environ.get(conf.VARIABLE):
        print(f"temporarily: {os.environ[conf.VARIABLE]}")
    from atfpm.agent.experience import home
    from atfpm.agent.sharing import readSettings
    now = conf.fromClient(readSettings(home())) | {k: v for k, v in conf.inForce().items() if k[0] == "server"}
    temporary = conf.temporary()
    for (section, name), value in now.items():
        origin = "temporary" if (section, name) in temporary else "file" if (section, name) in permanent else "default"
        print(f"  {section + '.' + name:24} {conf._write(value):44} {origin}")


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="atfpm-conf", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    for name in ("show", "keys", "path"):
        commands.add_parser(name)
    for name, what in (("set", "NAME=VALUE"), ("unset", "NAME")):
        command = commands.add_parser(name)
        command.add_argument("settings", nargs="+", metavar=what)
        command.add_argument("--conf", metavar="FILE", help="change this file instead of the permanent one")
    for name in ("load", "check"):
        commands.add_parser(name).add_argument("file")
    run = commands.add_parser("run")
    run.add_argument("file")
    run.add_argument("program", nargs=argparse.REMAINDER, metavar="-- PROGRAM ...")
    options = parser.parse_args(arguments)
    path = conf.permanentPath()
    try:
        if options.command in (None, "show"):
            _show(path)
        elif options.command == "path":
            print(path)
        elif options.command == "keys":
            for section, keys in conf.KEYS.items():
                for name, (_, meaning) in keys.items():
                    print(f"{section + '.' + name:24} {meaning}")
        elif options.command == "check":
            print(f"{options.file}: {len(conf.read(options.file))} settings, no mistakes")
        elif options.command == "run":
            conf.read(options.file)
            program = options.program[1:] if options.program[:1] == ["--"] else options.program
            if not program:
                raise ValueError("name the program: atfpm-conf run my.conf -- python script.py")
            return subprocess.call(program, env=os.environ | {conf.VARIABLE: os.path.abspath(options.file)})
        else:
            if options.command == "load":
                values = conf.read(options.file)
            elif options.command == "unset":
                values = dict.fromkeys(map(conf.split, options.settings))
            else:
                if wrong := [x for x in options.settings if "=" not in x]:
                    raise ValueError(f"{wrong[0]!r} must look like NAME=VALUE")
                values = {conf.split(name.strip()): value.strip()
                          for name, _, value in (x.partition("=") for x in options.settings)}
            other = getattr(options, "conf", None)
            if not other and any(section == "client" for section, _ in values):
                _checkClient(path, values)
            conf.change(other or path, values)
            print(f"changed {other or path}")
            if not other:
                _show(path)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _checkClient(path, values) -> None:
    """Refuse settings that need a server without naming one; the public one is filled in."""
    from atfpm.agent.client import DEFAULT
    now = (conf.read(path) if path.exists() else {}) | values
    get = lambda name: now.get(("client", name))
    if (get("statistics") == "server" or str(get("model")).startswith("latest")) and not get("server"):
        if not DEFAULT:
            raise ValueError("model=latest and statistics=server need the address of a server: server=https://...")
        values["client", "server"] = DEFAULT


if __name__ == "__main__":
    sys.exit(main())
