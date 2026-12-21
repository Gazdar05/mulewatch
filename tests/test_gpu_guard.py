"""The GPU guard: free-memory floor first, other compute processes second.

All tests feed made-up nvidia-smi text, so they run without a GPU (CI).
"""

import pytest

from mulewatch import gpu_guard as gg

MEMORY_OK = "7029, 8151\n"
MEMORY_LOW = "2500, 8151\n"
NO_APPS = ""
OLLAMA = "4242, C:\\Program Files\\Ollama\\ollama.exe, 4800\n"
OTHER = "5151, python.exe, [N/A]\n"


def test_parse_memory():
    assert gg.parse_memory(MEMORY_OK) == (7029, 8151)


def test_parse_apps_reads_pid_and_name():
    assert gg.parse_apps(OLLAMA + OTHER) == [
        (4242, "C:\\Program Files\\Ollama\\ollama.exe"),
        (5151, "python.exe"),
    ]


def test_parse_apps_empty_and_no_running_message():
    assert gg.parse_apps(NO_APPS) == []
    assert gg.parse_apps("No running processes found\n") == []


def test_enough_memory_and_no_apps_passes():
    gg.check(MEMORY_OK, NO_APPS, floor_mib=6000)


def test_low_memory_refused_even_with_empty_process_list():
    # Main check: on Windows the process list may be empty although the GPU is busy.
    with pytest.raises(gg.GpuBusy, match="free"):
        gg.check(MEMORY_LOW, NO_APPS, floor_mib=6000)


def test_ollama_refused_even_with_enough_memory():
    with pytest.raises(gg.GpuBusy, match="ollama"):
        gg.check(MEMORY_OK, OLLAMA, floor_mib=6000)


def test_other_compute_process_refused():
    with pytest.raises(gg.GpuBusy, match="python.exe"):
        gg.check(MEMORY_OK, OTHER, floor_mib=6000)


def test_own_process_is_allowed():
    gg.check(MEMORY_OK, OTHER, floor_mib=6000, own_pid=5151)


DESKTOP = (
    "13152, C:\\Windows\\explorer.exe, [N/A]\n"
    "13744, C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe, [N/A]\n"
    "15096, [Insufficient Permissions], [N/A]\n"
)


def test_desktop_graphics_apps_allowed():
    # Measured on this Windows laptop (Day 11): nvidia-smi lists every app that
    # draws on screen, with no memory figure. They must not block GPU work.
    gg.check(MEMORY_OK, DESKTOP, floor_mib=6000)


def test_ollama_in_windows_process_list_refused():
    # Ollama may be hidden from nvidia-smi (service, no permission to see it).
    with pytest.raises(gg.GpuBusy, match="ollama"):
        gg.check(MEMORY_OK, DESKTOP, floor_mib=6000, running=["chrome.exe", "ollama.exe"])


def test_parse_tasklist_csv():
    text = '"chrome.exe","13744","Console","1","250,000 K"\n"ollama.exe","4242","Services","0","90,000 K"\n'
    assert gg.parse_tasklist(text) == ["chrome.exe", "ollama.exe"]


def test_unreadable_memory_refused():
    with pytest.raises(gg.GpuBusy, match="read"):
        gg.check("[N/A], 8151\n", NO_APPS, floor_mib=6000)


# ---------- G10: the reverse check, before the investigator starts (Day 26)

def test_llm_refused_while_a_gnn_job_uses_the_gpu():
    with pytest.raises(gg.GpuBusy, match="python.exe"):
        gg.llm_check(MEMORY_OK, OTHER, model_loaded=False)
    with pytest.raises(gg.GpuBusy, match="python.exe"):  # also when the model is already loaded
        gg.llm_check(MEMORY_OK, OTHER, model_loaded=True)


def test_llm_allows_itself_desktop_apps_and_ollama():
    assert gg.llm_check(MEMORY_OK, OTHER, model_loaded=False, own_pid=5151) == 7029
    gg.llm_check(MEMORY_OK, DESKTOP + OLLAMA, model_loaded=False)


def test_llm_needs_room_unless_the_model_is_already_loaded():
    low = f"{gg.LLM_NEED_MIB - 1}, 8151\n"
    with pytest.raises(gg.GpuBusy, match="free"):
        gg.llm_check(low, NO_APPS, model_loaded=False)
    gg.llm_check(low, NO_APPS, model_loaded=True)
    gg.llm_check(f"{gg.LLM_NEED_MIB}, 8151\n", NO_APPS, model_loaded=False)


def test_llm_unreadable_memory_refused():
    with pytest.raises(gg.GpuBusy, match="could not read"):
        gg.llm_check("[N/A], 8151\n", NO_APPS, model_loaded=False)
