"""Day 26: GPU memory, determinism and bind address of granite4:3b in the local Ollama (measurement only).

    python scripts/measure_ollama.py

Talks only to http://127.0.0.1:11434. Refuses if a tracing switch is on. Sends one fixed, data-free
request 3 times (temperature 0, seed 0, context 4096), reads `ollama ps` and nvidia-smi before and after,
reads the listening address of port 11434, then unloads the model (keep_alive 0) so the GPU is given back.
Writes docs/ollama_measure.json. The pass lines are in docs/investigator_fallback_rule.json (committed first).
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

HOST = "http://127.0.0.1:11434"
MODEL = "granite4:3b"
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}
PROMPT = "In one short sentence, say what a ledger is."  # fixed, holds no project data
TRACING = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")


def gpu_used() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    used, total = (int(x) for x in out.strip().splitlines()[0].split(","))
    return used, total


def listeners(port: int) -> list[str]:
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, check=True).stdout
    return sorted({m.group(1) for m in re.finditer(rf"^\s*TCP\s+(\S+):{port}\s+\S+\s+LISTENING", out, re.M)})


def main() -> int:
    on = [k for k in TRACING if os.environ.get(k, "").lower() in ("1", "true", "yes")]
    if on:
        sys.exit(f"REFUSED: tracing switch on: {on}")
    import ollama

    client = ollama.Client(host=HOST)
    before_used, total = gpu_used()
    loaded_before = [m.model for m in client.ps().models]
    texts, timings = [], []
    for _ in range(3):
        r = client.generate(model=MODEL, prompt=PROMPT, options=OPTIONS, keep_alive="5m")
        texts.append(r.response)
        timings.append({"load_s": round(r.load_duration / 1e9, 3), "total_s": round(r.total_duration / 1e9, 3),
                        "tokens_out": r.eval_count})
    time.sleep(1)
    loaded = [m for m in client.ps().models if m.model.startswith(MODEL)]
    after_used, _ = gpu_used()
    m = loaded[0] if loaded else None
    size, vram = (int(m.size), int(m.size_vram)) if m else (0, 0)
    bind = listeners(11434)
    client.generate(model=MODEL, prompt="", keep_alive=0)  # unload: give the GPU back
    time.sleep(2)
    released_used, _ = gpu_used()
    out = {"model": MODEL, "host": HOST, "options": OPTIONS, "prompt": PROMPT,
           "gpu_total_mib": total, "gpu_used_before_mib": before_used, "models_loaded_before": loaded_before,
           "gpu_used_with_model_mib": after_used, "gpu_used_after_unload_mib": released_used,
           "model_added_mib": after_used - before_used,
           "ollama_ps_size_mib": round(size / 2**20), "ollama_ps_vram_mib": round(vram / 2**20),
           "share_on_gpu": round(vram / size, 4) if size else None,
           "fit_line_mib": 6500, "F1_fit_pass": bool(size and vram == size and after_used <= 6500),
           "identical_text_3_runs": len(set(texts)) == 1, "F2_determinism_pass": len(set(texts)) == 1,
           "response": texts[0], "timings": timings,
           "listening_on_11434": bind, "bind_loopback_only": bind == ["127.0.0.1"],
           "ollama_no_cloud": "not readable: the running server was started by Zayyan's tray app, whose environment this script cannot read or set"}
    (ROOT / "docs" / "ollama_measure.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
