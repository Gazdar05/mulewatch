"""G9 (Day 28): the investigator runs locally or not at all.

start_problems() is called before the investigator starts: every tracing switch must be off (LangSmith
and LangChain tracing would send runs to a cloud service) and the model's URL must be exactly the local
Ollama. The investigator never calls the Ollama client's web_search or web_fetch (a test reads the
source). Tests also fail any socket connection beyond 127.0.0.1 while a whole question runs.
"""

from __future__ import annotations

import os

OLLAMA_URL = "http://127.0.0.1:11434"
TRACING = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2")
OFF = ("", "0", "false", "no", "off")


def start_problems(env=None, url: str = OLLAMA_URL) -> list[str]:
    env = os.environ if env is None else env
    found = [f"G9 tracing switch {k} is on" for k in TRACING if str(env.get(k, "")).strip().lower() not in OFF]
    if url != OLLAMA_URL:
        found.append(f"G9 the model URL must be {OLLAMA_URL}, not {url!r}")
    return found


def switch_tracing_off(env=None) -> None:
    """Set every tracing switch to false (called before langgraph is imported)."""
    env = os.environ if env is None else env
    for k in TRACING:
        env[k] = "false"
