"""python -m atfpm.agent database.txt "periodic patterns, about 200 patterns"
python -m atfpm.agent database.txt --minSup 0.05 --maxPer 100
python -m atfpm.agent table.csv --table --time hour --unit "µg/m³" --shared
python -m atfpm.agent --history

Without --minSup one is advised. The plan is shown and must be approved; --yes approves everything that is asked."""

import argparse
import sys

from atfpm.agent import AnthropicProvider, AtfpmAgent, LocalProvider, Policy, ProviderError, terminalApproval
from atfpm.agent.agent import AUTONOMY
from atfpm.agent.schema import COOCCURRENCE, REQUIRED
from atfpm.agent.state import Memory


def number(text: str):
    """An int, or a float if the text has a decimal point or an exponent."""
    return float(text) if set(text) & set(".eE") else int(text)


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m atfpm.agent", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("database", nargs="?")
    add("request", nargs="?", help="the task in words")
    add("--family", choices=list(REQUIRED))
    for name in sorted({*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"}):
        add(f"--{name}", type=number)
    add("--neighbours", metavar="FILE")
    add("--distance", type=float, metavar="KM", help="points at most this far apart are neighbours")
    add("--sep", default="\t")
    add("--patterns", nargs=2, type=int, metavar=("LOW", "HIGH"), help="wanted number of patterns")
    add("--objective", choices=("runtime", "memory", "balanced"))
    add("--maxRuntime", type=float, metavar="SECONDS")
    add("--maxMemory", type=float, metavar="MB")
    add("--table", action="store_true", help="the file is a table of numbers (csv) and not a fuzzy database")
    add("--time", metavar="COLUMN", help="with --table: the column of integer timestamps")
    add("--unit", default="", help="with --table: the unit of the columns")
    add("--shared", action="store_true", help="with --table: all columns share their membership functions")
    add("--autonomy", choices=AUTONOMY, default="semi")
    add("--yes", action="store_true", help="approve every step that is asked for")
    add("--recommend", action="store_true", help="stop before the full run")
    add("--local", metavar="URL", help="language model on a server with the chat interface of OpenAI")
    add("--model", help="name of the model for --local or --claude")
    add("--claude", action="store_true", help="use Claude as the language model")
    add("--allow-remote", action="store_true", help="the request and aggregates may be sent to a remote model")
    add("--threads", type=int, metavar="N", help="at most so many threads")
    add("--user", help="name that is stored with the runs, only on this computer (default: the login name)")
    add("--steps", type=int, metavar="N", help="pursue the request over up to N experiments, instead of stopping at the first")
    add("--history", action="store_true", help="list the experiments")
    options = parser.parse_args(arguments)
    if options.history:
        for entry in Memory().entries():
            print(entry["id"], entry["state"], entry["objective"])
        return 0
    if options.database is None:
        parser.error("a database is needed")
    parameters = {name: getattr(options, name) for name in {*COOCCURRENCE, *REQUIRED["coverage"]} - {"neighbours"}
                  if getattr(options, name) is not None}
    try:
        named = {"model": options.model} if options.model else {}
        model = (AnthropicProvider(**named) if options.claude else LocalProvider(options.local, **named) if options.local
                 else None)
        agent = AtfpmAgent(model, Policy(autonomy=options.autonomy, allowRemote=options.allow_remote, maxWorkers=options.threads),
                            approve=(lambda q: print(q["summary"]) or True) if options.yes else terminalApproval, user=options.user)
        data, table = options.database, {}
        if options.table:
            import pandas
            data = pandas.read_csv(options.database)
            stamps = data.pop(options.time) if options.time else None
            data = data.select_dtypes("number")
            table = {"stamps": stamps, "units": options.unit,
                     "groups": {str(c): "all columns" for c in data.columns} if options.shared else None}
        call = agent.recommend if options.recommend else agent.run
        if options.steps:
            if options.recommend or not options.request:
                raise ValueError("--steps needs a request in words, and excludes --recommend")
            call = lambda data, request, **more: agent.pursue(data, request, maxSteps=options.steps, **more)
        result = call(data, request=options.request, family=options.family, parameters=parameters, sep=options.sep,
                      neighbours=options.neighbours or options.distance, targetPatterns=tuple(options.patterns) if options.patterns else None,
                      objective=options.objective, maxRuntime=options.maxRuntime, maxMemory=options.maxMemory, **table)
    except (OSError, KeyError, ValueError, ProviderError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if options.steps:
        print(result.summary() + "\n")
        result = result.result
    print(result.summary())
    if result.explanation:
        print("\n" + result.explanation)
    return 0 if result.state in ("COMPLETED", "RECOMMENDED") else 1


if __name__ == "__main__":
    sys.exit(main())
