"""python -m atfpm database.txt [--minSup 0.1 ...]; without --minSup it describes the database and its parameters.

python -m atfpm feedback opens the feedback form on GitHub."""

import argparse
import sys

from atfpm import FuzzyDatabase, Neighbours, mine, mineTopK, parameters
from atfpm.engine.execution import describeOptional


def number(text: str) -> int | float:
    """An int, or a float if the text has a decimal point or an exponent."""
    return float(text) if set(text) & set(".eE") else int(text)


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    given = sys.argv[1:] if arguments is None else list(arguments)
    if given[:1] == ["feedback"]:
        from atfpm.feedback import main as feedback
        return feedback(given[1:])
    parser = argparse.ArgumentParser(prog="python -m atfpm", description="Mine patterns in a fuzzy database.")
    parser.add_argument("database")
    parser.add_argument("--sep", default="\t")
    for name in ("minSup", "minPS"):
        parser.add_argument(f"--{name}", type=number)
    parser.add_argument("--minAllConf", type=float)
    for name in ("maxPer", "maxIAT", "termsPerItem", "maxLength", "workers"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--neighbours", metavar="FILE")
    parser.add_argument("--top", type=int, metavar="K", help="the K strongest patterns, instead of --minSup")
    parser.add_argument("--minLength", type=int, default=1, help="with --top: only patterns with at least so many labels")
    parser.add_argument("--output", metavar="FILE", help="file for the patterns; by default the top ten are printed")
    options = vars(parser.parse_args(given))
    path, sep, output = options.pop("database"), options.pop("sep"), options.pop("output")
    try:
        database = FuzzyDatabase.fromFile(path, sep)
        print(database)
        top, minLength = options.pop("top"), options.pop("minLength")
        if top and options["minSup"] is not None:
            raise ValueError("--top and --minSup exclude each other")
        if options["minSup"] is None and not top:
            for parameter in parameters(database):
                print(f"{parameter.name:15} {parameter.status:12} {parameter.reason}")
            return 0
        if options["neighbours"]:
            options["neighbours"] = Neighbours.fromFile(options["neighbours"], sep)
        minSup = options.pop("minSup")
        found = mineTopK(database, top, minLength=minLength, **options) if top else mine(database, minSup, **options)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(found)
    print(f"Energy: {found.energy}" + ("; see \"Energy\" in the README" if found.energy.joules is None else ""))
    print("Optional features " + describeOptional(found.optional))
    if output:
        found.save(output, sep)
    else:
        for labels, measures in found.top(10):
            print("  ".join(labels), measures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
