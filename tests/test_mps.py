# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Apple's GPU (MPS): the memory macOS gives without swapping, the allocator's cap, and the choices made there."""

import time

import pytest
import torch

from meepsquared import _allocator, _liger, _mps

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   300549.
Pages active:                                 149958.
Pages inactive:                               144141.
Pages speculative:                              5382.
Pages wired down:                             253066.
Pages purgeable:                                  52.
File-backed pages:                            129826.
Anonymous pages:                              169655.
"""


def test_vm_stat_counts_free_file_backed_and_purgeable_pages():
    assert _mps.vm_stat_bytes(VM_STAT) == (300549 + 129826 + 52) * 16384


def test_vm_stat_without_the_pages_it_needs_is_refused():
    with pytest.raises(ValueError, match="File-backed pages"):
        _mps.vm_stat_bytes("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 1.\n"
                           "Pages purgeable: 1.\n")


def test_out_of_memory_recognizes_mps_errors():
    assert _mps.out_of_memory(RuntimeError("MPS backend out of memory (MPS allocated: 13.06 GiB)"))
    assert _mps.out_of_memory(torch.OutOfMemoryError("CUDA out of memory"))
    assert not _mps.out_of_memory(RuntimeError("something else"))


def test_allocator_off_on_macos(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(_allocator.os, "name", "posix")
    environ = {}
    decided = _allocator.decide(environ=environ, cuda_started=False)
    assert decided.startswith("off (not supported on macOS")
    assert "PYTORCH_ALLOC_CONF" not in environ


def test_liger_off_on_mps(monkeypatch):
    monkeypatch.setattr(_mps, "available", lambda: True)
    on, why = _liger.wanted()
    assert not on and "Triton" in why


@pytest.mark.skipif(not _mps.available(), reason="needs Apple's GPU (MPS)")
def test_cap_stays_below_what_macos_gives():
    cap = _mps.cap_allocator()
    assert _mps.driver_held() < cap <= _mps.working_set()
    free, total = _mps.free_memory()
    assert free <= cap - _mps.allocated()


@pytest.mark.skipif(not _mps.available(), reason="needs Apple's GPU (MPS)")
def test_peak_is_sampled():
    with _mps.Peak(interval=0.001) as peak:
        x = torch.ones(64 * 2**20, dtype=torch.uint8, device="mps")
        _mps.synchronize()
        time.sleep(0.05)
        del x
    assert peak.bytes >= 64 * 2**20
