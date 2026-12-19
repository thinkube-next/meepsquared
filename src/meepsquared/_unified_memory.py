# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Loading a large checkpoint onto a GPU that shares the system's memory.

Transformers opens every safetensors shard with mmap and builds the GPU
tensors while the mapped pages are still in memory. On a GPU that shares the
system's memory (an NVIDIA GB10, a DGX Spark) the page cache and the GPU's
tensors come out of the same memory, so a checkpoint is held twice: a 67 GB
model needs some 134 GB and the load runs out of memory. While meepsquared loads a
model onto such a GPU, each shard is read straight to the GPU and its pages are
dropped from the page cache, so at most one shard is held twice.

On such a GPU the kernel's out-of-memory killer, not the GPU, ends a process
that takes too much: it kills whatever it picks, this process or another, and
the machine may freeze first. So before loading, PyTorch's allocator is
capped at the memory the system has available less HEADROOM: what the page
cache needs for the files a training reads and writes, and the growth of the
machine's own daemons, which do not grow with the machine. An overflow is then
PyTorch's OutOfMemoryError in this process, which a plan or a caller can act on.
A container's memory cgroup does not hold the GPU's memory: on a GB10 a
container limited to 4 GiB allocates 8 GiB with PyTorch and its cgroup counts
0.4 GiB. What limits a container's GPU memory is the GPU's: HAMi-core, which
the Thinkube Scheduler puts into a job that shares a GPU, reports its limit as
the GPU's total memory. So the cap is the system's available memory less the
headroom, and never more than the GPU's total memory.

HAMi-core counts against its limit all the GPU memory the job's processes
hold: PyTorch's allocator, and what is outside it (the CUDA context, the
libraries' handles and kernels). When the allocator asks for more than is
left, HAMi-core refuses it. So under a HAMi limit, the cap is also at most
what PyTorch holds plus what the limit leaves free, less LIMIT_HEADROOM for
what grows outside the allocator. An overflow is then PyTorch's own
OutOfMemoryError at its cap, before HAMi-core refuses anything.
"""

import contextlib
import os

HEADROOM = 4 * 2**30
# HAMi-core's variable for a job's GPU memory limit: CUDA_DEVICE_MEMORY_LIMIT, or CUDA_DEVICE_MEMORY_LIMIT_<index>
LIMIT_VARIABLE = "CUDA_DEVICE_MEMORY_LIMIT"
# Under a HAMi limit, kept free for what the process's memory outside the allocator grows by after the cap is set:
# the kernels and the library handles the first steps load
LIMIT_HEADROOM = 1 * 2**30


def shares_system_memory(device: int = 0) -> bool:
    import torch

    return bool(torch.cuda.get_device_properties(device).is_integrated)


def available_memory() -> int:
    """What the system can give without swapping, in bytes: its MemAvailable, the page cache included."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                system = int(line.split()[1]) * 1024
                break
        else:
            raise RuntimeError("/proc/meminfo has no MemAvailable line")
    return system


def allocator_cap(available: int, total: int) -> int:
    """The bytes PyTorch may allocate on a GPU that shares the system's memory: the available memory less the headroom."""
    cap = available - HEADROOM
    if cap <= 0:
        raise RuntimeError(f"the system has {available / 2**30:.1f} GiB available of {total / 2**30:.1f} GiB, "
                           f"less than the {HEADROOM / 2**30:.0f} GiB kept for the page cache and the machine's daemons; "
                           "free memory on the machine before loading a model")
    return cap


def under_limit(device: int = 0) -> bool:
    """Whether HAMi-core limits this job's memory on the GPU: it sets LIMIT_VARIABLE, for every GPU or for this one."""
    return LIMIT_VARIABLE in os.environ or f"{LIMIT_VARIABLE}_{device}" in os.environ


def limited_cap(held: int, free: int) -> int:
    """The bytes PyTorch may allocate under a HAMi limit: what its allocator holds (`held`) plus what the limit leaves
    free (`free`, CUDA's free memory, which HAMi-core reports within the limit), less LIMIT_HEADROOM."""
    if free <= LIMIT_HEADROOM:
        raise RuntimeError(f"the GPU's memory limit leaves {free / 2**30:.2f} GiB free beside the "
                           f"{held / 2**30:.2f} GiB PyTorch holds, not more than the {LIMIT_HEADROOM / 2**30:.0f} GiB "
                           "kept for the memory outside PyTorch's allocator; give the job a larger GPU memory limit")
    return held + free - LIMIT_HEADROOM


def recap_allocator(device: int = 0) -> int:
    """Cap PyTorch's allocator again, at what this process holds now plus what the system has available less the
    headroom: after something in the process has taken memory outside the allocator (a shared vLLM, the tokenized
    data of a large dataset, which is host memory), the cap set before it would let the process take more than the
    machine has left. Called before the GPU work that fills the memory: the plan's measurement and the training.
    Returns the cap in bytes."""
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    held = torch.cuda.memory_reserved(device)
    # Three times the headroom: 4 GiB for the page cache and the daemons, 8 GiB for what grows after this cap, the
    # training's own host memory (its loader's workers, its kernels' compilation) and the machine's other processes
    cap = min(held + allocator_cap(available_memory() - 2 * HEADROOM, total), total)
    if under_limit(device):
        free, _ = torch.cuda.mem_get_info(device)
        cap = min(cap, limited_cap(held, free))
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    return cap


def cap_allocator(device: int = 0) -> int:
    """Cap PyTorch's allocator on a GPU that shares the system's memory; returns the cap in bytes."""
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    cap = min(allocator_cap(available_memory(), total), total)
    if under_limit(device):
        free, _ = torch.cuda.mem_get_info(device)
        cap = min(cap, limited_cap(torch.cuda.memory_reserved(device), free))
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    return cap


class _ShardOnGpu:
    """A safetensors shard read whole to the GPU, standing in for the mmap handle Transformers opens."""

    def __init__(self, safe_open, filename: str, device: str):
        with safe_open(filename, framework="pt", device=device) as f:
            self.tensors = {key: f.get_tensor(key) for key in f.keys()}
        fd = os.open(filename, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

    def keys(self):
        return self.tensors.keys()

    def get_slice(self, key):
        return self.tensors[key]

    def get_tensor(self, key):
        return self.tensors[key]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.tensors = {}


@contextlib.contextmanager
def shards_to_gpu(device: str = "cuda:0"):
    """While inside, Transformers' shard loading reads each shard to the GPU and drops its pages.

    Only the call that loads model shards (it passes a backend) is replaced;
    every other use of safe_open goes to safetensors.
    """
    from transformers import modeling_utils

    real = modeling_utils.safe_open

    def safe_open(filename, *args, **kwargs):
        if "backend" in kwargs:
            return _ShardOnGpu(real, filename, device)
        return real(filename, *args, **kwargs)

    modeling_utils.safe_open = safe_open
    try:
        yield
    finally:
        modeling_utils.safe_open = real


def job_cores() -> int:
    """The CPU cores this process may use: its affinity, within its cgroup's CPU quota.

    macOS has no CPU affinity: every core, unless this process runs other
    Python threads. The data is preprocessed in forked processes, and on macOS
    a child forked while another thread holds a lock waits for it forever
    (seen in the test suite: the child stuck in an at-fork handler); with
    other threads running, the data is preprocessed in this process alone.
    """
    if not hasattr(os, "sched_getaffinity"):
        import threading

        return 1 if threading.active_count() > 1 else os.cpu_count() or 1
    cores = len(os.sched_getaffinity(0))
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            cores = min(cores, max(1, int(quota) // int(period)))
    except FileNotFoundError:
        pass
    return cores
