# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch's allocations in CUDA managed memory, for a training the person chose to swap.

On a GPU with memory of its own, memory from cudaMallocManaged may be more than the GPU has: the pages the GPU
lacks stay in the host's memory and move over PCIe as they are used, and the host's memory may swap in turn. So a
training that does not fit trains, many times slower. PyTorch takes an allocator from a shared library
(torch.cuda.memory.CUDAPluggableAllocator); this module builds a small one with the machine's C compiler, which
Triton needs as well, and gives it the addresses of cudaMallocManaged and cudaFree of the CUDA runtime PyTorch has
loaded, so that it links to no CUDA library of its own. PyTorch keeps no memory statistics for such an allocator,
which Transformers' model load and Meep²'s measurements read: the allocator counts the bytes it holds and their
peak, and torch.cuda's statistics read those counts (one GPU a process, as Meep² trains); nor its cap, which is
none. It must be installed
before PyTorch's first allocation on the GPU: any use of the GPU through PyTorch initializes its allocator, and
PyTorch then refuses another one.
"""

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

SOURCE = r"""
#include <stddef.h>
#include <pthread.h>
typedef int (*malloc_managed_t)(void **, size_t, unsigned int);
typedef int (*free_t)(void *);
static malloc_managed_t malloc_managed;
static free_t cuda_free;
static size_t held, peak;
static pthread_mutex_t counts = PTHREAD_MUTEX_INITIALIZER;
void meep_managed_set(void *m, void *f) { malloc_managed = (malloc_managed_t)m; cuda_free = (free_t)f; }
/* cudaMemAttachGlobal: the memory may be used from any stream */
void *meep_managed_alloc(size_t size, int device, void *stream) {
    void *p = NULL;
    if (malloc_managed(&p, size, 1) != 0) return NULL;
    pthread_mutex_lock(&counts);
    held += size;
    if (held > peak) peak = held;
    pthread_mutex_unlock(&counts);
    return p;
}
void meep_managed_free(void *p, size_t size, int device, void *stream) {
    cuda_free(p);
    pthread_mutex_lock(&counts);
    held -= size;
    pthread_mutex_unlock(&counts);
}
/* the bytes held, and their peak since the last reset */
void meep_managed_counts(size_t *out) {
    pthread_mutex_lock(&counts);
    out[0] = held;
    out[1] = peak;
    pthread_mutex_unlock(&counts);
}
void meep_managed_reset_peak(void) {
    pthread_mutex_lock(&counts);
    peak = held;
    pthread_mutex_unlock(&counts);
}
"""


def _cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "meepsquared" / "managed"


def _library() -> Path:
    """The allocator's shared library, built once for its source."""
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()[:16]
    folder = _cache()
    library = folder / f"managed-{digest}.so"
    if library.exists():
        return library
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / f"managed-{digest}.c"
    source.write_text(SOURCE)
    compiler = os.environ.get("CC", "cc")
    partial = library.with_suffix(".so.partial")
    built = subprocess.run([compiler, "-O2", "-shared", "-fPIC", str(source), "-o", str(partial)],
                           capture_output=True, text=True)
    if built.returncode != 0:
        raise RuntimeError(f"swap needs a C compiler to build its allocator ({compiler}): {built.stderr.strip()}")
    partial.rename(library)
    return library


def _cuda_runtime() -> str:
    """The path of the CUDA runtime library this process has loaded, from /proc/self/maps."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if "libcudart.so" in os.path.basename(path):
                return path
    raise RuntimeError("swap: this process has not loaded the CUDA runtime (libcudart); PyTorch loads it with CUDA")


# cudaDevAttrIntegrated: the GPU shares the system's memory
INTEGRATED = 18


def _runtime() -> ctypes.CDLL:
    """The CUDA runtime PyTorch loaded when it was imported."""
    import torch  # noqa: F401  (loads the CUDA runtime it links to)

    return ctypes.CDLL(_cuda_runtime())


def integrated(device: int) -> bool:
    """Whether the GPU shares the system's memory, asked of the CUDA runtime, so that PyTorch's allocator is not
    initialized."""
    value = ctypes.c_int()
    code = _runtime().cudaDeviceGetAttribute(ctypes.byref(value), INTEGRATED, device)
    if code != 0:
        raise RuntimeError(f"the CUDA runtime did not say whether GPU {device} shares the system's memory: error "
                           f"{code}")
    return bool(value.value)


def install() -> None:
    """Make PyTorch allocate CUDA managed memory in this process; before its first use of the GPU."""
    import torch

    runtime = _runtime()
    library = _library()
    shim = ctypes.CDLL(str(library))
    shim.meep_managed_set(ctypes.cast(runtime.cudaMallocManaged, ctypes.c_void_p),
                          ctypes.cast(runtime.cudaFree, ctypes.c_void_p))
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(library), "meep_managed_alloc", "meep_managed_free")
    torch.cuda.memory.change_current_allocator(allocator)
    stats, reset_peak = counted(shim)
    for module in (torch.cuda, torch.cuda.memory):
        module.memory_stats = stats
        module.reset_peak_memory_stats = reset_peak
        module.get_per_process_memory_fraction = uncapped


def uncapped(device=None) -> float:
    """torch.cuda.get_per_process_memory_fraction, which PyTorch does not answer for a pluggable allocator: the
    managed allocator takes no cap, and 1.0 is PyTorch's fraction for an allocator without one."""
    return 1.0


def counted(shim) -> tuple:
    """torch.cuda.memory_stats and reset_peak_memory_stats read from the allocator's counts. The allocator caches
    nothing, so what it holds is both allocated and reserved; torch.cuda.memory_allocated, memory_reserved and their
    peaks read these keys."""

    def stats(device=None) -> dict:
        counts = (ctypes.c_size_t * 2)()
        shim.meep_managed_counts(counts)
        held, peak = counts[0], counts[1]
        return {f"{kind}_bytes.all.{which}": value for kind in ("allocated", "reserved", "active")
                for which, value in (("current", held), ("peak", peak))} | {"num_alloc_retries": 0, "num_ooms": 0}

    def reset_peak(device=None) -> None:
        shim.meep_managed_reset_peak()

    return stats, reset_peak
