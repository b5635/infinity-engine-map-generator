"""Tests for error texts and the hardware check."""
from __future__ import annotations

import pytest

from app.utils.errors import UserFacingError, describe_error
from app.utils.system import probe


def test_describe_error_oom():
    exc = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    title, message, hint = describe_error(exc)
    assert "memory" in title.lower()
    assert hint  # a suggestion must exist


def test_describe_error_network():
    exc = ConnectionError("connection reset by peer")
    title, message, hint = describe_error(exc)
    assert "internet" in title.lower() or "connection" in title.lower()


def test_describe_error_permission():
    exc = PermissionError("access is denied")
    title, message, hint = describe_error(exc)
    assert hint


def test_describe_error_unknown_still_readable():
    exc = ValueError("something odd happened")
    title, message, hint = describe_error(exc)
    assert "something odd happened" in message


def test_user_facing_error_str():
    err = UserFacingError("Title", "Message body", "Fix it this way")
    assert "Title" in str(err)
    assert "Message body" in str(err)


def test_probe_reports_disk_and_ram():
    info = probe(gpu_check=False)
    assert info.system_ram_total_gb > 0
    assert info.disk_free_gb  # at least one drive reported
    assert not info.gpu.available  # skipped


@pytest.mark.gpu
def test_probe_detects_cuda_gpu():
    info = probe(gpu_check=True)
    if info.gpu.available:
        assert info.gpu.vram_gb > 0
        assert info.gpu.name
    else:
        pytest.skip(f"No CUDA GPU on this machine: {info.gpu.error}")
