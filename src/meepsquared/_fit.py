# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""What a training needs in memory before its model loads, and the method and the sequence length that fit.

The plan measures the memory once the model is loaded (meepsquared._checkpointing); this module decides what is
loaded. From the model's config, on PyTorch's meta device, it counts the parameters of the decoder's linear layers,
which LoRA's methods hold in 16 bits, FP8 or 4 bits, and the rest, held in 16 bits by all of them. A training needs:

- the weights: WEIGHT_BYTES a parameter of the linear layers, 2 bytes a parameter of the rest;
- the trained parameters: LoRA's on the targets, or with full fine-tuning every one (meepsquared._full); each with its
  gradient and the optimizer's state (TRAINABLE_BYTES and meepsquared._checkpointing.optimizer_state_bytes);
- the activations of one row of max_length tokens (DPO, KTO and ORPO: two) with every layer
  checkpointed: each layer's input kept, and one layer's whole forward held while it is recomputed
  (layer_activation_bytes); the logits too where the loss builds them (SFT and GRPO without Liger);
- the margin of meepsquared._checkpointing.margin.

The free memory is the GPU's, or on a GPU that shares the system's memory the system's available memory less
meepsquared._unified_memory.HEADROOM, as the allocator's cap will be.

Auto mode (no method given) trains with LoRA where it fits, else with QLoRA. FP8 changes the loss and is the
person's to ask for. Where the person gave no max_length, a training that does not fit at MAX_LENGTH is
cut to the longest multiple of LENGTH_STEP that fits, down to MIN_LENGTH. When nothing fits, the Fit says so with
what it needs, and the training runs only if the person chose to swap (Overrides(swap=True)).
"""

import dataclasses
from typing import Optional

# Bytes a parameter of the decoder's linear layers takes under each method: 16 bits; FP8 with its scales; NF4 with
# double quantization (4 bits and some 0.13 bits of quantization state); NVFP4 with a scale per 16 values
WEIGHT_BYTES = {"lora": 2.0, "full": 2.0, "fp8": 1.0, "qlora": 0.52, "nvfp4": 0.57}
# Bytes of the parameters held in 16 bits by every method: embeddings, norms, the output layer
OTHER_BYTES = 2
# A LoRA parameter and its gradient, in 32 bits each at most
TRAINABLE_BYTES = 8
# A whole layer's forward, per token: the attention's projections, its output and the norms, about ATTENTION_WIDTHS
# hidden widths; the gated MLP's gate, up, activation and product, MLP_WIDTHS widths of its intermediate size; in
# 16 bits
ATTENTION_WIDTHS = 10
MLP_WIDTHS = 4
ACTIVATION_BYTES = 2
# The sequence lengths auto mode lowers to
LENGTH_STEP = 256
MIN_LENGTH = 512
# Auto mode's methods, in the order tried
AUTO_METHODS = ("lora", "qlora")


@dataclasses.dataclass(frozen=True)
class Shape:
    """What the estimate reads of a model: parameter counts, and the widths of its layers."""

    linear: int  # parameters of the decoder's linear layers
    other: int  # every other parameter
    lora_per_rank: int  # LoRA parameters a unit of rank adds on the targets
    layers: int
    hidden: int
    intermediate: int  # the MLP's intermediate size a token goes through (all of its routed experts')
    vocab: int
    embedding: int = 0  # parameters of the embeddings, counted in `other` too


@dataclasses.dataclass(frozen=True)
class Need:
    """The bytes a training needs, by part."""

    weights: int
    trainable: int
    activations: int
    margin: int
    trained: str = "LoRA"  # what the trainable bytes are of

    @property
    def total(self) -> int:
        return self.weights + self.trainable + self.activations + self.margin

    def text(self) -> str:
        return (f"{_gib(self.total)}: weights {_gib(self.weights)}, {self.trained} and optimizer "
                f"{_gib(self.trainable)}, activations {_gib(self.activations)}, margin {_gib(self.margin)}")


@dataclasses.dataclass(frozen=True)
class Fit:
    """What is loaded, and whether it fits: the method, the sequence length, the estimate, the free memory."""

    method: str
    max_length: int
    fits: bool
    need: Need
    free: int
    method_reason: str
    length_reason: str
    swap: Optional[str] = None  # how the training swaps, where it does not fit and the person chose it

    def memory_text(self) -> str:
        if self.fits:
            return f"needs about {self.need.text()}; {_gib(self.free)} free"
        return (f"needs about {self.need.text()}; {_gib(self.free)} free. It does not fit: it would swap, and may "
                "be many times slower")


def _gib(n: float) -> str:
    return f"{n / 2**30:.1f} GiB"


def shape(model, targets, vision: bool = False) -> Shape:
    """The Shape of a model built on the meta device: its linear layers counted apart, LoRA's parameters per rank on
    the modules whose name ends in one of `targets`. With `vision`, the model trains on images: its vision tower
    stays in 16 bits under every method, so its layers count among the other parameters."""
    import torch

    from meepsquared import _full, _vision

    linear = lora = 0
    output = model.get_output_embeddings()
    apart = {output} | (_vision.outside_4_bits(model) if vision else set())
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and module not in apart:
            linear += module.weight.numel()
            if name.rsplit(".", 1)[-1] in targets:
                lora += module.in_features + module.out_features
    total = sum(p.numel() for p in model.parameters())
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    routed = getattr(config, "num_experts_per_tok", None)
    expert_size = getattr(config, "moe_intermediate_size", None)
    intermediate = routed * expert_size if routed and expert_size else config.intermediate_size
    return Shape(linear=linear, other=total - linear, lora_per_rank=lora, layers=config.num_hidden_layers,
                 hidden=config.hidden_size, intermediate=intermediate, vocab=config.vocab_size,
                 embedding=sum(w.numel() for w in _full.embeddings(model)))


def model_shape(model_name: str, targets, trust_remote_code: bool = False, vision: bool = False) -> Shape:
    """The Shape of a model id or path, read from its config with no weight loaded; `vision`: with its vision tower."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    from meepsquared import _vision

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if vision:
        _vision.check_family(config)
    with torch.device("meta"):
        model = (AutoModelForImageTextToText if vision else AutoModelForCausalLM).from_config(
            config, trust_remote_code=trust_remote_code)
    return shape(model, targets, vision)


def layer_activation_bytes(s: Shape, tokens: int) -> int:
    """One layer's whole forward for `tokens` tokens."""
    return tokens * (ATTENTION_WIDTHS * s.hidden + MLP_WIDTHS * s.intermediate) * ACTIVATION_BYTES


def need(s: Shape, method: str, max_length: int, rank: int, optimizer_state: int, margin: int,
         liger: bool = True, rows: int = 1) -> Need:
    """What a training of `rows` rows of `max_length` tokens needs with every layer checkpointed."""
    from meepsquared import _full

    weights = int(s.linear * WEIGHT_BYTES[method] + s.other * OTHER_BYTES)
    if method == "full":
        # A 16-bit gradient, the weight's low bits and the optimizer's state, the embeddings' in 32 bits
        each = OTHER_BYTES + _full.LOW_BYTES + optimizer_state
        trainable = ((s.linear + s.other) * each
                     + s.embedding * (_full.wide_state_bytes(optimizer_state) - optimizer_state))
    else:
        trainable = s.lora_per_rank * rank * (TRAINABLE_BYTES + optimizer_state)
    tokens = rows * max_length
    activations = s.layers * tokens * s.hidden * ACTIVATION_BYTES + layer_activation_bytes(s, tokens)
    if not liger:
        activations += tokens * s.vocab * 4
    return Need(weights, trainable, activations, margin, "gradients" if method == "full" else "LoRA")


def lengths(start: int) -> list:
    """The sequence lengths tried below `start`: multiples of LENGTH_STEP, down to MIN_LENGTH."""
    top = (start - 1) // LENGTH_STEP * LENGTH_STEP
    return list(range(top, MIN_LENGTH - 1, -LENGTH_STEP))


def choose(s: Shape, free: int, margin: int, method: Optional[str], max_length: Optional[int], default_length: int,
           rank: int, optimizer_state: int, liger: bool = True, may_cut: bool = True,
           methods: tuple = AUTO_METHODS, rows: int = 1) -> Fit:
    """The method and the sequence length to load: the person's where given, else the first of `methods` that fits,
    then the longest length that fits where `may_cut` and no max_length was given. When nothing fits, the Fit
    says so, with the method and length asked for, or auto mode's last."""
    length = max_length if max_length is not None else default_length
    tried = [method] if method is not None else list(methods)

    def estimate(m: str, n: int) -> Need:
        return need(s, m, n, rank, optimizer_state, margin, liger, rows)

    def fits(n: Need) -> bool:
        return n.total <= free

    def method_reason(chosen: str) -> str:
        if method is not None:
            return "the person's"
        figures = "; ".join(f"{m.upper() if m != 'lora' else 'LoRA'} needs about {_gib(estimate(m, length).total)}"
                            for m in tried)
        return f"{figures}; {_gib(free)} free"

    for m in tried:
        n = estimate(m, length)
        if fits(n):
            return Fit(m, length, True, n, free, method_reason(m),
                       "the person's" if max_length is not None else "meepsquared's default")
    last = tried[-1]
    if max_length is None and may_cut:
        for shorter in lengths(length):
            n = estimate(last, shorter)
            if fits(n):
                return Fit(last, shorter, True, n, free, method_reason(last),
                           f"the longest that fits: {length} tokens need about {_gib(estimate(last, length).total)}, "
                           f"{_gib(free)} free")
    return Fit(last, length, False, estimate(last, length), free, method_reason(last),
               "the person's" if max_length is not None else "meepsquared's default")


def free_before_load(device_index: int) -> tuple:
    """(free, total) bytes for a model not yet loaded: the GPU's free memory, or on a GPU that shares the system's
    memory what the system has available less the headroom the allocator's cap keeps, and no more than the GPU's
    total memory, which is a job's share of the GPU where HAMi-core limits it."""
    import torch

    from meepsquared import _unified_memory

    if _unified_memory.shares_system_memory(device_index):
        total = torch.cuda.get_device_properties(device_index).total_memory
        return min(max(_unified_memory.available_memory() - _unified_memory.HEADROOM, 0), total), total
    return torch.cuda.mem_get_info(device_index)


GB10_REFUSAL = ("this GPU cannot swap a training: it shares the system's memory, and its allocations are pinned "
                "memory, which the kernel never moves to swap (NVIDIA, DGX Spark Porting Guide, CUDA)")


# The plan's allocator line for a training the person chose to swap
MANAGED_ALLOCATOR = "CUDA managed memory (the person chose to swap)"


def swap_way(device_index: int) -> str:
    """Set up swap for a training the person chose to swap, and say how it swaps on this GPU; raises where it cannot.
    Called before PyTorch's first use of the GPU, which initializes its allocator: the GPU is asked of the CUDA
    runtime itself."""
    from meepsquared import _allocator, _managed

    if _managed.integrated(device_index):
        raise RuntimeError(GB10_REFUSAL)
    _managed.install()
    _allocator.DECISION = MANAGED_ALLOCATOR
    return ("CUDA managed memory: what the GPU lacks stays in the host's memory and moves over PCIe as it is used; "
            "one row a micro-batch, every layer recomputed")
