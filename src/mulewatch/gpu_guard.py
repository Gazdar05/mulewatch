"""Refuse to start GPU work when the GPU is not free (Day 11).

Rule from CLAUDE.md: Ollama and GNN training never share the 8 GB GPU.

Main check: free GPU memory must be at least a floor. It works whatever the
process lists show.

Second check: known GPU-compute programs (ollama, another python) are refused,
whether nvidia-smi lists them or the Windows process list (tasklist) does.

What this machine shows (measured Day 11, Windows 11, WDDM driver mode):
nvidia-smi --query-compute-apps lists EVERY app that draws on screen
(explorer, chrome, VS Code ...), gives no memory figure ([N/A]) and names some
processes only as "[Insufficient Permissions]". So the list cannot tell
compute work from desktop drawing; desktop apps are allowed, and the memory
floor catches anything hidden.
"""

import csv
import io
import os
import subprocess

DEFAULT_FLOOR_MIB = 5000  # see docs/gpu_check.md for why
COMPUTE_NAMES = ("ollama", "python")  # matched in the lower-cased file name


class GpuBusy(RuntimeError):
    pass


def parse_memory(text: str) -> tuple[int, int]:
    """'free, total' in MiB, from --query-gpu=memory.free,memory.total."""
    free, total = (part.strip() for part in text.strip().splitlines()[0].split(","))
    return int(free), int(total)


def parse_apps(text: str) -> list[tuple[int, str]]:
    """(pid, name) pairs from --query-compute-apps=pid,process_name,used_memory."""
    apps = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue  # blank or "No running processes found"
        apps.append((int(parts[0]), parts[1]))
    return apps


def parse_tasklist(text: str) -> list[str]:
    """Image names from `tasklist /FO CSV /NH`."""
    return [row[0] for row in csv.reader(io.StringIO(text)) if row]


def _is_compute(name: str) -> bool:
    base = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return any(word in base for word in COMPUTE_NAMES)


def check(memory_text: str, apps_text: str, floor_mib: int = DEFAULT_FLOOR_MIB,
          own_pid: int | None = None, running: list[str] = ()) -> int:
    """Raise GpuBusy unless the GPU looks free. Returns free MiB."""
    try:
        free, total = parse_memory(memory_text)
    except (ValueError, IndexError) as err:
        raise GpuBusy(f"could not read free GPU memory: {memory_text!r}") from err
    if free < floor_mib:
        raise GpuBusy(f"only {free} MiB free of {total}; the floor is {floor_mib} MiB")
    on_gpu = [f"{pid} {name}" for pid, name in parse_apps(apps_text)
              if pid != own_pid and _is_compute(name)]
    if on_gpu:
        raise GpuBusy(f"a compute process is using the GPU: {'; '.join(on_gpu)}")
    ollama = [name for name in running if "ollama" in name.lower()]
    if ollama:
        raise GpuBusy(f"ollama is running: {', '.join(ollama)}")
    return free


def _run(args: list[str]) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def check_now(floor_mib: int = DEFAULT_FLOOR_MIB) -> int:
    """Run nvidia-smi (and tasklist on Windows) and check. Call first in every GPU script."""
    smi = ["nvidia-smi", "--format=csv,noheader,nounits"]
    running = parse_tasklist(_run(["tasklist", "/FO", "CSV", "/NH"])) if os.name == "nt" else []
    return check(
        _run(smi + ["--query-gpu=memory.free,memory.total"]),
        _run(smi + ["--query-compute-apps=pid,process_name,used_memory"]),
        floor_mib=floor_mib,
        own_pid=os.getpid(),
        running=running,
    )


# ---------- G10 (Day 26): the reverse check, run before the investigator starts its local model

LLM_NEED_MIB = 2600  # granite4:3b added 2,498 MiB on Day 26 (docs/ollama_measure.json), rounded up
GNN_NAMES = ("python",)  # a GNN job is a Python process using CUDA


def llm_check(memory_text: str, apps_text: str, model_loaded: bool, need_mib: int = LLM_NEED_MIB,
              own_pid: int | None = None) -> int:
    """Raise GpuBusy if a GNN job (another Python process) uses the GPU, or if the model is not loaded
    yet and there is not enough free memory for it. Ollama and desktop apps are allowed. Returns free MiB."""
    try:
        free, total = parse_memory(memory_text)
    except (ValueError, IndexError) as err:
        raise GpuBusy(f"could not read free GPU memory: {memory_text!r}") from err
    gnn = [f"{pid} {name}" for pid, name in parse_apps(apps_text)
           if pid != own_pid and any(w in name.replace("\\", "/").rsplit("/", 1)[-1].lower() for w in GNN_NAMES)]
    if gnn:
        raise GpuBusy(f"a Python process (a GNN job?) is using the GPU: {'; '.join(gnn)}")
    if not model_loaded and free < need_mib:
        raise GpuBusy(f"only {free} MiB free of {total}; the local model needs {need_mib} MiB")
    return free


def llm_check_now(model_loaded: bool) -> int:
    smi = ["nvidia-smi", "--format=csv,noheader,nounits"]
    return llm_check(_run(smi + ["--query-gpu=memory.free,memory.total"]),
                     _run(smi + ["--query-compute-apps=pid,process_name,used_memory"]),
                     model_loaded=model_loaded, own_pid=os.getpid())
