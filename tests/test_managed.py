# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""The managed allocator counts the bytes it holds and their peak, and torch.cuda's statistics read those counts:
PyTorch keeps none for a pluggable allocator, and Transformers' model load and Meep²'s measurements read them. The
allocator's library is built with the machine's C compiler and driven here with stand-ins for cudaMallocManaged and
cudaFree."""

import ctypes
import itertools

import pytest
import torch

from meepsquared import _managed

MALLOC = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
FREE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


@pytest.fixture
def shim(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    library = ctypes.CDLL(str(_managed._library()))
    addresses = itertools.count(0x1000, 0x1000)

    @MALLOC
    def malloc_managed(pointer, size, flags):
        pointer[0] = next(addresses)
        return 0

    @FREE
    def cuda_free(pointer):
        return 0

    library.meep_managed_set(ctypes.cast(malloc_managed, ctypes.c_void_p), ctypes.cast(cuda_free, ctypes.c_void_p))
    library.meep_managed_alloc.restype = ctypes.c_void_p
    library._keep = (malloc_managed, cuda_free)
    return library


def alloc(shim, size):
    return shim.meep_managed_alloc(ctypes.c_size_t(size), 0, None)


def free(shim, pointer, size):
    shim.meep_managed_free(ctypes.c_void_p(pointer), ctypes.c_size_t(size), 0, None)


def test_the_allocator_counts_what_it_holds_and_its_peak(shim):
    stats, reset_peak = _managed.counted(shim)
    a = alloc(shim, 100)
    b = alloc(shim, 50)
    free(shim, a, 100)
    found = stats()
    assert (found["allocated_bytes.all.current"], found["allocated_bytes.all.peak"]) == (50, 150)
    assert (found["reserved_bytes.all.current"], found["reserved_bytes.all.peak"]) == (50, 150)
    reset_peak()
    assert stats()["allocated_bytes.all.peak"] == 50
    free(shim, b, 50)
    assert stats()["allocated_bytes.all.current"] == 0


def test_torch_cuda_reads_the_counts_once_installed(shim, monkeypatch):
    stats, reset_peak = _managed.counted(shim)
    for module in (torch.cuda, torch.cuda.memory):
        monkeypatch.setattr(module, "memory_stats", stats)
        monkeypatch.setattr(module, "reset_peak_memory_stats", reset_peak)
    alloc(shim, 300)
    # torch.cuda.memory's own readers, which Transformers and Meep² call, go through memory_stats
    assert torch.cuda.memory_allocated(0) == 300 and torch.cuda.memory_reserved(0) == 300
    assert torch.cuda.max_memory_allocated(0) == 300 and torch.cuda.max_memory_reserved(0) == 300
    torch.cuda.reset_peak_memory_stats(0)
    assert torch.cuda.max_memory_allocated(0) == 300


def test_meep_squared_finds_no_cap_on_the_managed_allocator(monkeypatch):
    from meepsquared import _checkpointing

    for module in (torch.cuda, torch.cuda.memory):
        monkeypatch.setattr(module, "get_per_process_memory_fraction", _managed.uncapped)
    assert _checkpointing.allocator_cap_bytes(torch.device("cuda", 0)) is None
