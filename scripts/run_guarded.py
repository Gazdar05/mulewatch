"""Run long steps one after another, outside any chat window: stay awake, log memory, stop before the laptop runs out.

  python scripts/run_guarded.py LOG STEP [STEP ...]     each STEP is one quoted command for this Python
  python scripts/run_guarded.py data/hi_medium/overnight.log "scripts/hi_medium_gnn.py fit" "scripts/hi_medium_gnn.py shuffled"
LOG gets the output of the steps, LOG.memory.csv one line every 30 seconds, LOG.state the last known state.
Only the step's own process and its children are ever stopped. The training scripts save their state after each epoch.
"""

import ctypes
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MIN_FREE_MIB, MAX_OWN_MIB, IN_A_ROW, EVERY = 500, 12_000, 4, 30


def too_low(samples: list[tuple[int, int]]) -> str:
    """samples: (free memory of the computer, memory held by the step) in MiB. A reason to stop, or ''.
    One bad moment is not enough: the last IN_A_ROW samples must all be bad."""
    last = samples[-IN_A_ROW:]
    if len(last) < IN_A_ROW:
        return ""
    if all(free < MIN_FREE_MIB for free, _ in last):
        return f"less than {MIN_FREE_MIB} MiB free"
    if all(own > MAX_OWN_MIB for _, own in last):
        return f"the step holds more than {MAX_OWN_MIB} MiB"
    return ""


def family(pid: int) -> list:
    import psutil

    try:
        p = psutil.Process(pid)
        return [p, *p.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def held(processes) -> int:
    import psutil

    total = 0
    for p in processes:
        try:
            m = p.memory_info()
            total += getattr(m, "private", m.rss)
        except psutil.NoSuchProcess:
            pass
    return total >> 20


def run(log: Path, steps: list[str]) -> int:
    import psutil

    log.parent.mkdir(parents=True, exist_ok=True)
    state = lambda text: Path(f"{log}.state").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}\n", encoding="utf-8")
    memory = Path(f"{log}.memory.csv")
    for step in steps:
        with open(log, "a", encoding="utf-8") as out, open(memory, "a", encoding="utf-8") as mem:
            out.write(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} start: {step}\n")
            out.flush()
            child = subprocess.Popen([sys.executable, "-u", "-W", "ignore", *shlex.split(step)], stdout=out, stderr=subprocess.STDOUT)
            samples = []
            while child.poll() is None:
                if sys.platform == "win32":
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # do not fall asleep
                mine = family(child.pid)
                samples.append((psutil.virtual_memory().available >> 20, held(mine)))
                mem.write(f"{datetime.now():%Y-%m-%d %H:%M:%S},{samples[-1][0]},{samples[-1][1]}\n")
                mem.flush()
                state(f"running: {step}")
                why = too_low(samples)
                if why:
                    for p in reversed(mine):
                        try:
                            p.kill()
                        except psutil.NoSuchProcess:
                            pass
                    child.wait()
                    out.write(f"--- stopped: {why}\n")
                    state(f"STOPPED ({why}): {step}")
                    return 3
                try:
                    child.wait(EVERY)
                except subprocess.TimeoutExpired:
                    pass
            out.write(f"--- {datetime.now():%Y-%m-%d %H:%M:%S} end, exit code {child.returncode}: {step}\n")
        if child.returncode:
            state(f"FAILED (exit code {child.returncode}): {step}")
            return child.returncode
    state("ALL DONE")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(run(Path(sys.argv[1]), sys.argv[2:]))
