"""Original live 128-evaluation handoff and common clock."""

import json
import math
import signal
import subprocess
import time
from pathlib import Path


def clock_probe(binary):
    if time.get_clock_info("perf_counter").implementation != "clock_gettime(CLOCK_MONOTONIC)":
        raise RuntimeError("unsupported Python monotonic clock")
    before = time.perf_counter_ns()
    result = subprocess.run(
        [str(binary), "--clock-ns"], text=True, capture_output=True, check=True, timeout=5
    )
    after = time.perf_counter_ns()
    native = int(result.stdout.strip())
    if not before <= native <= after:
        raise RuntimeError("C++/Python monotonic epochs differ")
    return {"python_before_ns": before, "native_ns": native, "python_after_ns": after}


class Controller:
    name = "AT-ILS"

    def __init__(self, binary, instance, work, seed):
        self.binary, self.instance, self.work, self.seed = binary, instance, work, seed
        self.best_order = None
        self.best = math.inf
        self.count = 0

    def record(self, order, value):
        self.count += 1
        if value < self.best:
            self.best = value
            self.best_order = tuple(order)

    def search(self, run):
        self.started_ns = run.start
        self.finished_ns = time.perf_counter_ns()
        return at_search(
            self.binary, self.instance, self.work, self, run, run.deadline, run.seconds, self.seed
        )


def write_handoff(path, recorder, initial):
    if len(initial) != 128 or recorder.count != 128:
        raise ValueError("formal handoff requires 128 on-time initial evaluations")
    best = math.inf
    improvements = []
    for index, row in enumerate(initial):
        if row[1] < best:
            best = row[1]
            improvements.append((recorder.started_ns + row[0], int(row[1]), index + 1))
    lines = [
        (
            f"BCND_COMMON_C1 {recorder.started_ns} {recorder.finished_ns} 128 "
            f"{len(recorder.best_order)} {len(improvements)}"
        ),
        " ".join(map(str, recorder.best_order)),
        *[f"{completed} {value} {count}" for completed, value, count in improvements],
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def at_search(binary, instance, out, recorder, search, deadline, seconds, seed):
    signal.setitimer(signal.ITIMER_REAL, 0)
    initial = list(search.trace)
    if len(initial) != 128 or time.perf_counter_ns() >= deadline:
        return {"native_search_started": False, "reason": "initialization_deadline"}
    handoff = out / "handoff.txt"
    write_handoff(handoff, recorder, initial)
    command = [
        str(binary),
        str(instance),
        str(handoff),
        str(seconds),
        str(seed),
        str(out / "native.json"),
        str(out / "native.csv"),
        str(out / "unused_initial_log"),
    ]
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        capture_output=True,
        timeout=max(5.0, (deadline - time.perf_counter_ns()) / 1e9 + 10.0),
    )
    if completed.returncode:
        raise RuntimeError(f"AT common-clock execution failed: {completed.stderr}")
    native = json.loads((out / "native.json").read_text())
    events_path = out / "native.csv.events.jsonl"
    for line in events_path.read_text().splitlines():
        event = json.loads(line)
        ns = round(event["seconds"] * 1e9)
        if not 0 < ns <= round(seconds * 1e9):
            raise ValueError("native late/fabricated reporting event")
        search.trace.append([ns, event["LCC"], False, event["removed"], 0])
    if min(row[1] for row in search.trace) != native["LCC"]:
        raise ValueError("native endpoint differs from imported on-time trace")
    return {
        "native_search_started": True,
        "native_elapsed_s": native["elapsed_s"],
        "native_accepted_LCC": native["accepted_LCC"],
        "command": command,
    }
