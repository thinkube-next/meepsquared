# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Apple silicon's GPU, through PyTorch's MPS backend.

On a Mac the GPU and the CPU share one memory, as on a DGX Spark, but macOS
swaps where Linux would end the process: a training that does not fit
does not fail, it slows down by orders of magnitude and takes the rest of the
machine with it. So the memory meepsquared counts as free on MPS is the least of:

- what Metal lets this process hold, its recommended working set
  (torch.mps.recommended_max_memory) less what the driver holds already;
- what macOS can give without compressing or swapping anything: the free
  pages, the file-backed pages (the page cache, which it drops on demand)
  and the purgeable pages (vm_stat).

PyTorch's MPS allocator lets a process allocate up to 1.7 times Metal's
working set (PYTORCH_MPS_HIGH_WATERMARK_RATIO): 20 GiB on a Mac with 16 GB,
far into swap. So before a model loads, and again before the measurement,
the allocator is capped (cap_allocator) at what this process holds plus what
macOS can give without swapping, less HEADROOM for macOS itself and this
process's memory outside the allocator (the tokenized data, Python). An
overflow is then this process's out-of-memory error, which the plan acts on,
not swap.

PyTorch's MPS allocator keeps no peak statistics (no max_memory_allocated),
so the peak of a few steps is sampled from another thread (Peak). A sample
misses short allocations, such as the tiles of a chunked loss's backward
pass, so the plan's timed steps run with the allocator held to the budget
they must fit (limit): a step that needs more fails there, in the plan, and
more layers are recomputed, rather than in the training.

What runs on MPS, and what meepsquared chooses there:
- weights in float16: Apple's GPUs compute in half precision natively; the
  M1's GPU has no bfloat16;
- PyTorch's SDPA attention, on padded batches: FlashAttention and the
  memory-efficient kernel meepsquared packs sequences with are CUDA kernels;
- no Liger, no fused LoRA kernels, no FLA, no compiled layers: they are
  Triton kernels, and Triton has no macOS build;
- AdamW in 32 bits (adamw_torch): bitsandbytes' 8-bit optimizers have no
  MPS kernel (optimizer_update_8bit_blockwise).
"""

import re
import subprocess
import threading
from typing import Optional

# Kept out of the allocator's cap: macOS's own growth, the page cache, and this process's memory outside the
# allocator
HEADROOM = 2 * 2**30
# The cap cap_allocator set last, in bytes; None before
CAP = {"bytes": None}
# float16 on an Apple GPU: the reason, for the plan
DTYPE_REASON = "Apple's GPU computes in float16; the M1's has no bfloat16"
# The optimizer on MPS, and why
OPTIMIZER = "adamw_torch"
OPTIMIZER_REASON = ("bitsandbytes' 8-bit AdamW has no MPS kernel (optimizer_update_8bit_blockwise); "
                    "PyTorch's AdamW, 32-bit state")
TRITON_REASON = "Triton kernels, and Triton has no macOS build"


def available() -> bool:
    """Whether this process trains on MPS: PyTorch sees Apple's GPU and no CUDA GPU."""
    import torch

    return (not torch.cuda.is_available()) and torch.backends.mps.is_available()


def is_mps(device) -> bool:
    return getattr(device, "type", device) == "mps"


def device_name() -> str:
    """The chip's name and its GPU, e.g. "Apple M1 GPU (MPS)"."""
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        chip = ""
    return f"{chip or 'Apple'} GPU (MPS)"


def synchronize() -> None:
    import torch

    torch.mps.synchronize()


def allocated() -> int:
    """The bytes PyTorch's tensors hold on the GPU."""
    import torch

    return torch.mps.current_allocated_memory()


def driver_held() -> int:
    """The bytes Metal's driver holds for this process: the tensors and what the allocator keeps cached."""
    import torch

    return torch.mps.driver_allocated_memory()


def working_set() -> int:
    """The most Metal recommends this process hold on the GPU."""
    import torch

    return torch.mps.recommended_max_memory()


def vm_stat_bytes(text: str) -> int:
    """The bytes macOS can give without compressing or swapping, from the text of vm_stat: the free, file-backed
    and purgeable pages."""
    size = re.search(r"page size of (\d+) bytes", text)
    if size is None:
        raise ValueError("vm_stat gives no page size")
    pages = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        rest = rest.strip().rstrip(".")
        if rest.isdigit():
            pages[name.strip().strip('"')] = int(rest)
    missing = [n for n in ("Pages free", "File-backed pages", "Pages purgeable") if n not in pages]
    if missing:
        raise ValueError(f"vm_stat gives no {', '.join(missing)}")
    return (pages["Pages free"] + pages["File-backed pages"] + pages["Pages purgeable"]) * int(size.group(1))


def system_available() -> int:
    return vm_stat_bytes(subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout)


def free_memory() -> tuple[int, int]:
    """(free, total) bytes for this process on the GPU (see the module's text). The allocator's cached blocks count
    as free: this process allocates from them first."""
    total = working_set()
    held = driver_held()
    cached = max(0, held - allocated())
    free = min(total - held, system_available()) + cached
    if CAP["bytes"] is not None:
        # The allocator's cap (cap_allocator): this process may allocate at most the cap less what it holds
        free = min(free, CAP["bytes"] - allocated())
    return free, total


def cap_allocator() -> int:
    """Cap PyTorch's MPS allocator at what this process holds plus what macOS gives without swapping, less
    HEADROOM, and at most Metal's working set; returns the cap in bytes."""
    import torch

    total = working_set()
    held = driver_held()
    cap = min(held + system_available() - HEADROOM, total)
    if cap <= held:
        raise RuntimeError(f"macOS has {system_available() / 2**30:.1f} GiB to give without swapping, less than the "
                           f"{HEADROOM / 2**30:.0f} GiB kept for itself; free memory on the Mac before training")
    torch.mps.set_per_process_memory_fraction(cap / total)
    CAP["bytes"] = cap
    return cap


def limit(bytes_: int) -> None:
    """Hold PyTorch's MPS allocator to `bytes_` for a while, without changing the cap (CAP) it goes back to."""
    import torch

    torch.mps.set_per_process_memory_fraction(bytes_ / working_set())


def out_of_memory(error: BaseException) -> bool:
    """Whether `error` is an allocation that did not fit: PyTorch's OutOfMemoryError, or MPS's RuntimeError."""
    import torch

    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "MPS backend out of memory" in str(error))


def empty_cache() -> None:
    import torch

    torch.mps.empty_cache()


class Peak:
    """The most PyTorch allocated on the GPU while inside, sampled every `interval` seconds from another thread, and
    at the exit. MPS keeps no peak itself; a sample can miss a peak shorter than the interval."""

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.bytes = 0
        self._stop: Optional[threading.Event] = None

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self.bytes = max(self.bytes, allocated())

    def __enter__(self):
        self.bytes = allocated()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        synchronize()
        self.bytes = max(self.bytes, allocated())
