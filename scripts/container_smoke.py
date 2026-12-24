"""Smoke check of a running service (Day 22): run INSIDE the container, or next to a local run.

    python scripts/container_smoke.py [--port 8000] [--timeout 180]

Waits for /health, then checks: the files are the toy ones (CI never has the real data), release 2 is served,
its days answer with the in-sample warning, a closed day is refused, the reasons add up, and
torch is not installed. On Linux it also reads the kernel's socket table and fails unless every
listening TCP socket is 127.0.0.1 on the service port (nothing on 0.0.0.0 or any other address).
Exit code 0 only if every check passes.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import httpx

LOOPBACK_HEX = "0100007F"  # 127.0.0.1 as /proc/net/tcp writes it (little-endian)
LISTEN = "0A"


def listeners(text: str) -> list[tuple[str, int]]:
    """(address hex, port) of every LISTEN socket in a /proc/net/tcp or tcp6 table."""
    out = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) > 3 and parts[3] == LISTEN:
            address, port = parts[1].split(":")
            out.append((address, int(port, 16)))
    return out


def socket_problems(tables: list[str], port: int) -> list[str]:
    found = [x for t in tables for x in listeners(t)]
    bad = [f"listening on {a}:{p}" for a, p in found if (a, p) != (LOOPBACK_HEX, port)]
    if (LOOPBACK_HEX, port) not in found:
        bad.append(f"nothing listens on 127.0.0.1:{port}")
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)
    base = f"http://127.0.0.1:{args.port}"
    deadline, health = time.time() + args.timeout, None
    while time.time() < deadline:
        try:
            health = httpx.get(base + "/health", timeout=5).json()
            break
        except httpx.HTTPError:
            time.sleep(1)
    problems = []
    check = lambda ok, what: ok or problems.append(what)  # noqa: E731
    if health is None:
        print(f"FAIL: no answer from {base}/health within {args.timeout:.0f} s")
        return 1
    check(health.get("status") == "ok", "health status is not ok")
    check(health.get("toy") is True, "the service is not serving the toy folder")
    a = httpx.get(base + "/alerts", params={"day": "2022-09-07", "k": 5}, timeout=30).json()
    check(health.get("release") == "release 2" and health.get("ranks") == "partner", "release 2 is not served")
    check(a.get("sample") == "in-sample" and "warning" in a and a.get("returned", 0) >= 5, "Sep 7 alerts or their warning missing")
    i = httpx.get(base + "/alerts", params={"day": "2022-09-03", "k": 1}, timeout=30).json()
    check(i.get("sample") == "in-sample" and "warning" in i, "Sep 3 has no in-sample warning")
    for closed in ("2022-09-09", "2022-09-11", "2022-09-02"):
        check(httpx.get(base + "/alerts", params={"day": closed, "k": 5}, timeout=30).status_code == 422, f"{closed} not refused")
    e = httpx.get(base + "/explain", params={"node_id": a["alerts"][0]["node_id"], "day": "2022-09-07"}, timeout=30).json()
    check(abs(e["base_value"] + e["contributions_total"] - e["score_partner"]) < 1e-6, "reasons do not add up")
    q = httpx.get(base + "/ask", params={"q": "top 3 on Sep 7"}, timeout=30).json()
    check(q.get("status") == "answer" and len(q["outputs"][0]["alerts"]) >= 3, "the investigator does not answer")
    q = httpx.get(base + "/ask", params={"q": "top 3 on Sep 12"}, timeout=30).json()
    check(q.get("status") == "refused", "the investigator answers a closed day")
    check(httpx.get(base + "/health", headers={"host": "evil.example"}, timeout=30).status_code == 400, "another host name is answered")
    check(httpx.get(base + "/metrics", timeout=30).json().get("failures") == 0, "the service had failures")
    check(importlib.util.find_spec("torch") is None, "torch is installed")
    tables = [Path(p).read_text() for p in ("/proc/net/tcp", "/proc/net/tcp6") if Path(p).exists()]
    if tables:
        problems += socket_problems(tables, args.port)
    else:
        print("note: no /proc/net/tcp here (not Linux), socket table not checked")
    for p in problems:
        print("FAIL:", p)
    print("SMOKE CHECK:", "PASS" if not problems else f"FAIL ({len(problems)})")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
