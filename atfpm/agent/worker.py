"""The process in which searches run: ``python -m atfpm.agent.worker database.npz``.

It loads the database once, reads one job per line from the standard input, and runs each in a fork of its own, so that
a run can be stopped at a time or memory limit without harm to anything else, and its peak memory is its own.
"""

import json
import os
import resource
import select
import signal
import sys
import time

from atfpm.agent.schema import toExecution
from atfpm.data.database import FuzzyDatabase
from atfpm.data.neighbours import Neighbours
from atfpm.data.synthetic import randomDatabase
from atfpm.engine.coverage import mineCoverage
from atfpm.engine.search import MiningStopped, mine

PAGE = os.sysconf("SC_PAGE_SIZE")
MB = 2**20


def residentMB(pid="self") -> float:
    """The memory that a process uses now."""
    with open(f"/proc/{pid}/statm") as file:
        return int(file.read().split()[1]) * PAGE / MB


def peakMB() -> float:
    """The largest memory that this process has used."""
    with open("/proc/self/status") as file:
        return next(int(line.split()[1]) / 1024 for line in file if line.startswith("VmHWM"))


def execute(job, database, neighbours, send):
    """In the fork: search, report the measurements, and then write the patterns."""
    try:
        with open("/proc/self/clear_refs", "w") as file:
            file.write("5")                          # the peak memory starts again from here
    except OSError:
        pass
    before, base = resource.getrusage(resource.RUSAGE_SELF), residentMB()
    parameters, settings = dict(job["parameters"]), toExecution(job["execution"])
    limits = {"timeout": job.get("timeout"), "maxPatterns": job.get("maxPatterns") or 50_000_000}
    try:
        if job["family"] == "coverage":
            found = mineCoverage(database, **parameters, workers=settings.workers, **limits)
        else:
            parameters.pop("neighbours", None)
            found = mine(database, **parameters, neighbours=neighbours, execution=settings, **limits)
    except MiningStopped as error:
        return send({"status": "patterns" if "patterns" in str(error) else "timeout", "message": str(error)})
    except Exception as error:                       # noqa: BLE001 - reported to the agent, which decides
        return send({"status": "error", "message": f"{type(error).__name__}: {error}"})
    after = resource.getrusage(resource.RUSAGE_SELF)
    peak = peakMB()
    send({"status": "ok", "patterns": len(found), "seconds": found.runtime, "peakMemoryMB": round(peak, 1),
          "searchMemoryMB": round(max(peak - base, 0.1), 1),
          "cpuSeconds": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
          "energyJoule": found.energy.measured,
          "communicationMB": 0.0,                    # the threads share the memory; no data are sent
          "lengths": found.lengths(), "digest": found.digest()})
    if job.get("output"):
        temporary = job["output"] + ".tmp"
        with open(temporary, "w", encoding="utf-8") as out:
            for labels, measures in found:
                out.write(json.dumps({"items": labels, "values": measures}) + "\n")
        os.replace(temporary, job["output"])


def supervise(job, database, neighbours) -> dict:
    """Run a job in a child process, and stop it at the limits of time and memory."""
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(reader)
        code = 1
        try:
            execute(job, database, neighbours, lambda x: os.write(writer, json.dumps(x).encode() + b"\n"))
            code = 0
        finally:
            os._exit(code)
    os.close(writer)
    deadline = None if job.get("timeout") is None else time.monotonic() + job["timeout"] + 1
    text, verdict = b"", None
    while True:
        if select.select([reader], [], [], 0.02)[0]:
            block = os.read(reader, 65536)
            if not block:
                break
            text += block
            deadline = None                          # the search has ended; writing the patterns is not limited
        elif not text:
            try:
                if job.get("memoryMB") and residentMB(child) > job["memoryMB"]:
                    verdict = {"status": "memory", "message": f"more than {job['memoryMB']} MB"}
            except (OSError, IndexError):
                pass
            if deadline is not None and time.monotonic() > deadline:
                verdict = {"status": "timeout", "message": f"longer than {job['timeout']} s"}
            if verdict:
                os.kill(child, signal.SIGKILL)
                break
    os.close(reader)
    _, status = os.waitpid(child, 0)
    if verdict:
        return verdict
    result = json.loads(text) if text else {"status": "error", "message": "the process ended without a result"}
    if status and result["status"] == "ok":
        result = {"status": "error", "message": "the patterns could not be written"}
    return result


def main():
    """Serve the jobs that arrive on the standard input, one JSON object per line."""
    database = FuzzyDatabase.fromBinary(sys.argv[1])
    small = randomDatabase(20, 3, temporal=True, seed=0)
    mine(small, 1, maxPer=100)                       # compiled before anything is measured
    mineCoverage(small, 0.1, 0.1, 0.5)
    neighbours = None
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        if "neighbours" in job:
            neighbours = Neighbours(job["neighbours"], "either") if job["neighbours"] else None
            continue
        print(json.dumps(supervise(job, database, neighbours)), flush=True)


if __name__ == "__main__":
    main()
