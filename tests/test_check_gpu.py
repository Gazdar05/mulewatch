"""GPU check script: the report writer runs everywhere; the GPU part only where torch and CUDA exist."""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_gpu  # noqa: E402

GOOD = {
    "torch": "2.14.1+cu130", "cuda_build": "13.0", "torch_geometric": "2.8.1", "pyg_lib": "0.10.0",
    "cuda_available": True, "device": "NVIDIA GeForce RTX 5060 Laptop GPU",
    "capability": [12, 0], "sm_120_in_build": True,
    "matmul_max_rel_error": {"fp32": 1e-6, "fp16": 1e-3, "bf16": 5e-3},
    "pyg_forward_backward": True, "peak_mib": 300.0, "guard_free_mib": 6500,
}


def test_report_passes_good_result():
    passed, failures = check_gpu.verdict(GOOD)
    assert passed and failures == []


@pytest.mark.parametrize("key, bad, word", [
    ("cuda_available", False, "cuda"),
    ("capability", [8, 9], "capability"),
    ("sm_120_in_build", False, "sm_120"),
    ("pyg_forward_backward", False, "pyg"),
])
def test_each_failure_is_named(key, bad, word):
    passed, failures = check_gpu.verdict({**GOOD, key: bad})
    assert not passed
    assert any(word in f.lower() for f in failures)


def test_matmul_error_too_large_fails():
    bad = {**GOOD, "matmul_max_rel_error": {"fp32": 0.5, "fp16": 1e-3, "bf16": 5e-3}}
    passed, failures = check_gpu.verdict(bad)
    assert not passed and any("fp32" in f for f in failures)


def test_render_lists_every_field_and_verdict():
    text = check_gpu.render(GOOD)
    assert "PASS" in text
    for key in GOOD:
        assert key in text


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed (CI)")
def test_collect_on_this_machine():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    result = check_gpu.collect()
    assert check_gpu.verdict(result)[0], check_gpu.verdict(result)[1]
