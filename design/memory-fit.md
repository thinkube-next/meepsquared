# A training fits the memory it has

The owner's decision (Thinkube's `desktop/docs/09-decisions-and-open-points.md`):
a training fits the memory it has. Meep²'s plan chooses QLoRA, gradient
checkpointing, the batch and the sequence length to fit. When nothing fits, the
plan says before the run how much memory it needs, that it will swap and may be
many times slower, and the person chooses. Forge shows memory pressure and step
time while it runs. Swap during a training is never silent.

## What Meep² does today

- The method is the caller's: `lora` unless another is given.
- The plan loads the model, then measures one layer on the largest
  micro-batch, and chooses the checkpointed layers and the micro-batch that
  fit the free memory (`_checkpointing`, `TrainingJob._prepare`).
- When the smallest micro-batch does not fit with every layer checkpointed,
  the plan raises an error: "lower recipe.max_length or use method='qlora'".
- When the weights do not fit, the load itself runs out of memory: PyTorch's
  `OutOfMemoryError` on a GPU of its own memory, and on a GPU that shares the
  system's memory the allocator's cap (`_unified_memory`) turns it into the
  same error.

## What changes

### 1. An estimate before the load (`_fit.py`)

From the model's config and the size of its safetensors files, before any
weight is loaded, the memory a training needs for each method:

- the weights: 2 bytes a parameter in 16 bits, 1 in FP8, about 0.55 in 4-bit
  NF4 (the quantization state included);
- LoRA's parameters, their gradients and AdamW's state, from the rank and the
  targets;
- the activations of one micro-batch of one row of `max_length` tokens with
  every layer checkpointed: each layer's input kept, one layer's whole forward
  recomputed;
- the margin `_checkpointing.margin` keeps.

The free memory is the one the plan reads today: the GPU's free memory, or on
a GPU that shares the system's memory, what the system has available less
`_unified_memory.HEADROOM`. The estimate decides only what is tried; the
measurement after the load stays the judge.

### 2. The method is chosen when none is given

`method=None` (in YAML: `method: auto`) is auto mode's: LoRA when its estimate
fits, else QLoRA. FP8 is not chosen by auto mode: it changes the loss, and the
person asks for it. A method given is kept, and the plan shows auto mode's
choice beside it, as for every other decision. The decision `method` gives its
reason in figures: "LoRA needs about 31 GiB, 22 GiB free; QLoRA needs about
12 GiB".

### 3. The sequence length is lowered when nothing else fits

When the person gave no `max_length` and QLoRA's smallest micro-batch does not
fit at Meep²'s default, the plan lowers `max_length` to the largest multiple of
256 that fits, never under 512 tokens. The data is cut again at that length,
and the decision says how many examples it cuts: "1,024 tokens, the most that
fits; cuts 312 of 9,800 examples (3.2%)". A `max_length` given is kept.

### 4. Nothing fits: the plan says so, and the person chooses

When QLoRA at 512 tokens does not fit, or the person's choices do not fit, the
plan does not raise and does not load the model. It returns a plan with:

- `fits: false`;
- `needed_bytes`, the estimate, and `free_bytes`;
- the decision `memory`, in words: "needs about 41 GiB, 22 GiB free. It would
  swap, and may be many times slower".

`train` refuses such a plan unless `Overrides(swap=True)` is given. With it the
training runs, and the plan says "the person chose to swap". The same holds for
a measured plan that does not fit after the load.

What swap means depends on the GPU, and the plan says which:

| GPU | With `swap` |
|---|---|
| Its own memory (RTX 3090) | PyTorch allocates CUDA managed memory: what the GPU lacks stays in the host's memory and moves over PCIe as it is used |
| Shares the system's memory (GB10) | Not possible: the plan refuses swap and says why (see below) |
| Apple (MPS) | macOS swaps; the cap of MPS's allocator is lifted. Part of the Mac's work (milestone 7) |

#### Why the GB10 cannot swap a training

NVIDIA's DGX Spark Porting Guide (CUDA) names `cudaMalloc`, which PyTorch's
allocator uses, a "pinned device memory allocator" on the DGX Spark. Pinned
memory is page-locked: the kernel never moves it to swap. NVIDIA's DGX Spark
Known Issues say only that the CPU can free DRAM by swapping pages out, and
that `cudaMemGetInfo` does not count that memory. So swap on a GB10 can take the
page cache and other processes' memory, never the training's tensors. NVIDIA's
documentation says nothing of managed memory (`cudaMallocManaged`) being paged
out there, so Meep² does not rely on it.

Reports on NVIDIA's forum agree: an allocation past the memory a GB10 has
freezes the machine instead of failing, and swap makes the freeze more likely.
This is why `_unified_memory` caps the allocator.

On a GB10 the plan with `swap` is refused: "the GB10 cannot swap a training: its
GPU memory is pinned system memory (NVIDIA, DGX Spark Porting Guide)", with
what the training needs and what is free.

Sources, read on 2026-12-17:

- https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/porting/cuda.html
- https://docs.nvidia.com/dgx/dgx-spark/known-issues.html
- https://forums.developer.nvidia.com/t/dgx-spark-becomes-unresponsive-zombie-instead-of-throwing-cuda-oom/353752

## 5. While it runs

The status file gains `memory`: the GPU's reserved memory, the system's
available memory, and the swap in use, written with each step. With
`seconds_per_step`, which it has today, Forge shows memory pressure and step
time on the run's page.

## In Forge

- The form's method gains "Auto (Meep² chooses)", the default.
- The plan view shows a plan that does not fit: what it needs, what is free,
  that it would swap and may be many times slower, and a button "Train with
  swap", which plans again with `swap` and leaves the choice on the run.
- The run's page shows the memory in use and the swap beside the step time.

## The check (task t4, on tkspark)

1. A model whose LoRA does not fit and whose QLoRA does: auto mode chooses
   QLoRA, and the run trains.
2. A model whose QLoRA does not fit at all: the plan says what it needs and
   that it would swap, before any load; the run does not start.
3. On tkspark, "Train with swap" is refused, saying why.

And on tkamd2 (RTX 3090), before it joins the cluster (c1a), with a swap file the
machines lane adds for the check and removes after it:

4. A training that does not fit one GPU, with "Train with swap": it trains on
   CUDA managed memory, and Forge shows the memory, the swap and the step time.

tkspark cannot hold a swap file while it is a node of the cluster: the kubelet
refuses to start with swap on.
