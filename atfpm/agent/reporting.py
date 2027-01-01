"""The Reporting agent: explanations and the report. All numbers are computed; the text around them is fixed.

If a language model words an explanation, every number in it must occur in the computed facts, or it is discarded.
"""

import json
import platform
import re
import sys

import numpy

from atfpm.engine.execution import describeOptional

EXPLAIN_SYSTEM = """Explain fuzzy patterns to a domain expert in at most 150 words. Use only the facts given, and copy \
numbers exactly as they are written. State co-occurrence, never causation, and give no reason that the facts do not \
contain."""


def describe(labels, measures: dict, rows: int) -> str:
    """A sentence about one pattern."""
    terms = [label.rpartition(".") for label in labels]
    what = " and ".join(f"{item} is {term}" if item else term for item, _, term in terms)
    if "coverage" in measures:
        return f"{what}: together they cover {measures['coverage']:.6g} of {rows} rows ({measures['coverage'] / rows:.1%})."
    text = f"{what}: the fuzzy support is {measures['support']:.6g}, or {measures['support'] / rows:.1%} of {rows} rows"
    if "allConf" in measures:
        text += f"; its all-confidence is {measures['allConf']:.3g}"
    if "periodicity" in measures:
        text += f"; it is never absent for more than {measures['periodicity']} time units"
    if "periodicSupport" in measures:
        text += f"; it returned within maxIAT {measures['periodicSupport']} times"
    return text + ". This is co-occurrence, not causation."


def checkNumbers(text: str, facts: str) -> list[str]:
    """The numbers of ``text`` that do not occur in ``facts``."""
    numbers = lambda x: {float(n.replace(",", "")) for n in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", x)}
    return [f"{n:g}" for n in sorted(numbers(text) - numbers(facts))]


def explain(top, rows: int, model=None) -> tuple[str, str]:
    """(text, note)"""
    facts = "\n".join("- " + describe(labels, measures, rows) for labels, measures in top)
    if model is None or not top:
        return facts, "computed"
    try:
        text = model.chat([{"role": "user", "content": facts}], EXPLAIN_SYSTEM)
    except Exception as error:                       # noqa: BLE001 - the result does not depend on a model
        return facts, f"computed; the language model failed ({type(error).__name__})"
    if wrong := checkNumbers(text, facts):
        return facts, f"computed; the text of the language model was discarded, since it gave the numbers {', '.join(wrong)}"
    return text, f"worded by {model.name}; its numbers were checked"


def manifest(experiment, specification: dict, execution: dict, model) -> dict:
    """The versions and settings that are needed to repeat an experiment."""
    from atfpm.agent import VERSION
    import numba
    return {"experiment": experiment.id, "specification": specification, "execution": execution,
            "versions": {"atfpm.agent": VERSION, "python": sys.version.split()[0], "numpy": numpy.__version__,
                         "numba": numba.__version__}, "system": platform.system(), "processor": platform.machine(),
            "languageModel": None if model is None else {"name": model.name, "remote": model.remote},
            "ledgerVerified": experiment.ledger.verify()}


def write(experiment, result, description: dict, entries: dict, model=None):
    """Write ``report.md`` and ``manifest.json``, and return the path of the report."""
    cite = lambda name: f"[{entries[name]}]" if name in entries else ""
    run, plan, spec = result.run, result.recommendation, result.specification
    lines = [f"# Experiment {experiment.id}", "", f"Request: {experiment.objective}", "", f"## Database {cite('profile')}", "",
             f"- {description['kind']}; {description['rows']} rows, {description['items']} items, {description['labels']} "
             f"fuzzy labels, {description['entries']} entries",
             f"- Labels per row: {description['rowLength'][0]} to {description['rowLength'][2]}, "
             f"{description['rowLength'][1]:.4g} on average"]
    if result.partitions:
        lines += ["", f"## Membership functions {cite('partitions')}", ""]
        lines += [f"- {name}: {', '.join(p.terms)}; boundaries {', '.join(f'{b:.4g}' for b in p.bounds)}; {reason}"
                  for name, (p, reason) in result.partitions.items()]
    lines += ["", f"## Plan {cite('plan')}", "", f"- Patterns: {spec['family']}, with {spec['parameters']}"]
    if result.advice:
        lines.append(f"- minSup {cite('advice')}: advised for {result.advice['target'][0]} to {result.advice['target'][1]} "
                     f"patterns after {len(result.advice['trail'])} runs; the start was {result.advice['reason']}")
    lines += [f"- Execution: {plan['execution']} ({plan['origin']}): {plan['reason']}", "",
              f"## Result {cite('run')}", "",
              f"- {run['patterns']} patterns in {run['seconds']:.4g} s; peak memory {run['peakMemoryMB']} MB",
              f"- Patterns by length: {run['lengths']}", f"- Optional features {describeOptional(result.optional)}",
              "- Energy: " + ("not measured, since this computer does not let ATFPM read a counter" if run.get("energyJoule") is None
                              else f"{run['energyJoule']} J by this run: its part of what the processors used"), "", result.explanation, "",
              f"(Explanation: {result.explanationNote}.)", "", f"## Validation {cite('validation')}", ""]
    if result.validation is None:
        lines.append("Not validated, since the policy disables it.")
    else:
        lines += [f"Status: **{result.validation['status']}**; certificate: {result.validation['certificate']}", ""]
        lines += [f"- {c['check']}: {'passed' if c['passed'] else 'FAILED'}; {c['details']}" for c in result.validation["checks"]]
    lines += ["", f"The numbers in brackets are entries of `ledger.jsonl` (unchanged: {experiment.ledger.verify()}); "
              "`manifest.json` holds the versions.", ""]
    path = experiment.folder / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (experiment.folder / "manifest.json").write_text(json.dumps(manifest(experiment, spec, plan["execution"], model),
                                                                indent=1), encoding="utf-8")
    return path
