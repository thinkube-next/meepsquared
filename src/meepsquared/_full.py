# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Full fine-tuning: every weight of the model trains, with no adapter.

The model stays in bfloat16, as it does under LoRA, so the kernels, the
compiled layers and the memory measurement are the same. A bfloat16 number has
8 significant bits: an update below about a 500th of a weight rounds away, and
at the learning rates of full fine-tuning (near 1e-5) most updates are. So each
weight's exact value is a float32 number, kept in two halves:

- the weight itself, the float32 number rounded to bfloat16, which the model computes with;
- its low bits, the 16 bits the rounding left out, an int16 tensor in the optimizer's state.

The two make the float32 number exactly (join, split). MasterWeights updates
that number with the optimizer the training asks for, and splits it again. A
weight takes 2 bytes, its low bits 2, its gradient 2 and 8-bit AdamW's state 2:
8 bytes a parameter, where float32 weights with float32 gradients take 10.

A tensor is updated CHUNK numbers at a time, so that a step holds the float32
copies of one chunk and not of a whole embedding. The chunks have optimizers of
their own, so the update must be elementwise: Adam's, Lion's and SGD's are;
Adafactor's and Muon's read the tensor's shape and are refused.

bitsandbytes recommends 32-bit optimizer state for embeddings, whose gradients
have outliers that 8 bits hold badly, and Transformers' Trainer follows it;
MasterWeights does too.
"""

import types
from typing import Any

import torch

# The numbers of a tensor updated at once: 256 MiB of float32
CHUNK = 2**26
# The bytes of a weight's low bits
LOW_BYTES = 2
# The optimizers whose update is elementwise, by Transformers' names
OPTIMIZERS = ("adamw_8bit", "adamw_bnb_8bit", "adamw_torch", "adamw_torch_fused", "lion_8bit", "lion", "sgd")
# The tasks that train without a second, frozen copy of the model
TASKS = ("sft", "orpo")


def is_full(model) -> bool:
    """Whether every weight of the model trains (see prepare)."""
    return bool(getattr(model, "_meepsquared_full", False))


def join(high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
    """The float32 numbers whose bfloat16 rounding is `high` and whose bits left out are `low` (see split)."""
    return ((high.view(torch.int16).to(torch.int32) << 16) + low.to(torch.int32)).view(torch.float32)


def split(values: torch.Tensor, high: torch.Tensor, low: torch.Tensor) -> None:
    """Write float32 `values` into `high`, rounded to the nearest bfloat16, and `low`, what join needs to give them
    back exactly: the difference of their bits, a signed 16-bit number."""
    bits = values.view(torch.int32)
    rest = ((bits & 0xFFFF) ^ 0x8000) - 0x8000
    low.copy_(rest)
    high.view(torch.int16).copy_((bits - rest) >> 16)


def wide_state_bytes(state: int) -> int:
    """The bytes of optimizer state an embedding's number takes where another weight's takes `state`: an 8-bit
    optimizer's moments are held in 32 bits."""
    return 4 * state if 0 < state < 4 else state


class MasterWeights(torch.optim.Optimizer):
    """An elementwise optimizer that updates the float32 values of bfloat16 weights (see the module's docstring).

    inner: the class of the optimizer that updates them, made with `kwargs`.
    in_32_bits: the parameters whose state an 8-bit bitsandbytes optimizer
    keeps in 32 bits. A parameter already in float32 is updated in place.
    """

    def __init__(self, params, inner, in_32_bits=(), **kwargs):
        self._inner, self._kwargs = inner, dict(kwargs)
        self._in_32_bits = {id(p) for p in in_32_bits}
        # Each parameter's chunks: (an optimizer, the parameter it updates)
        self._chunks: dict = {}
        super().__init__(params, dict(kwargs))
        for group in self.param_groups:
            for p in group["params"]:
                if p.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"full fine-tuning updates bfloat16 and float32 weights, not {p.dtype}")

    def _chunks_of(self, p) -> list:
        if p not in self._chunks:
            kwargs = dict(self._kwargs)
            if id(p) in self._in_32_bits and kwargs.get("optim_bits") == 8:
                kwargs["optim_bits"] = 32
            made = []
            for _ in range(0, max(1, p.numel()), CHUNK):
                values = torch.nn.Parameter(torch.empty(0, dtype=torch.float32, device=p.device))
                made.append((self._inner([values], **kwargs), values))
            self._chunks[p] = made
        return self._chunks[p]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, group)
        return loss

    def _update(self, p, group: dict) -> None:
        weights, grads = p.data.view(-1), p.grad.reshape(-1)
        in_place = p.dtype == torch.float32
        state = self.state[p]
        if not in_place and "low" not in state:
            state["low"] = torch.zeros(p.numel(), dtype=torch.int16, device=p.device)
        for i, (optimizer, values) in enumerate(self._chunks_of(p)):
            here = slice(i * CHUNK, (i + 1) * CHUNK)
            inner_group = optimizer.param_groups[0]
            # The schedule sets the learning rate on this optimizer's groups
            inner_group.update({k: v for k, v in group.items() if k in inner_group and k != "params"})
            values.data = weights[here] if in_place else join(weights[here], state["low"][here])
            values.grad = grads[here].to(torch.float32)
            optimizer.step()
            if not in_place:
                split(values.data, weights[here], state["low"][here])
            values.grad = None
            values.data = torch.empty(0, dtype=torch.float32, device=p.device)

    def _numbered(self):
        return enumerate(p for group in self.param_groups for p in group["params"])

    def state_dict(self) -> dict:
        """Each parameter's low bits and its chunks' optimizers, by the parameter's number, and the groups."""
        state, start, groups = {}, 0, []
        for i, p in self._numbered():
            if p in self._chunks:
                state[i] = {"chunks": [optimizer.state_dict() for optimizer, _ in self._chunks[p]],
                            **({"low": self.state[p]["low"]} if "low" in self.state[p] else {})}
        for group in self.param_groups:
            count = len(group["params"])
            groups.append({**{k: v for k, v in group.items() if k != "params"},
                           "params": list(range(start, start + count))})
            start += count
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: dict) -> None:
        saved = state_dict["param_groups"]
        if [len(g["params"]) for g in saved] != [len(g["params"]) for g in self.param_groups]:
            raise ValueError("the optimizer's state is of another model: its groups hold other numbers of parameters")
        for group, was in zip(self.param_groups, saved):
            group.update({k: v for k, v in was.items() if k != "params"})
        self._chunks.clear()
        self.state.clear()
        for i, p in self._numbered():
            held = state_dict["state"].get(i)
            if held is None:
                continue
            chunks = self._chunks_of(p)
            if len(chunks) != len(held["chunks"]):
                raise ValueError(f"the optimizer's state holds parameter {i} in {len(held['chunks'])} chunks, and this "
                                 f"one makes {len(chunks)}")
            for (optimizer, _), inner_state in zip(chunks, held["chunks"]):
                optimizer.load_state_dict(inner_state)
            if "low" in held:
                self.state[p]["low"] = held["low"].to(p.device, copy=True)


def embeddings(model) -> list:
    """The weights of the model's embeddings; a tied output layer's is one of them."""
    return [m.weight for m in model.modules() if isinstance(m, torch.nn.Embedding)]


def trainable_bytes(model, state: int) -> int:
    """What training every weight adds to the weights: the gradients, the low bits, and `state` bytes a parameter of
    optimizer state, the embeddings' in 32 bits."""
    wide = {id(p) for p in embeddings(model)}
    return sum(p.numel() * (p.element_size() + (LOW_BYTES if p.dtype == torch.bfloat16 else 0)
                            + (wide_state_bytes(state) if id(p) in wide else state))
               for p in model.parameters() if p.requires_grad)


def check_trainer(kind: str, args, info: dict) -> None:
    """Refuse the trainers and the settings full fine-tuning does not train with."""
    if kind not in TASKS:
        raise NotImplementedError(f"full fine-tuning trains SFT and ORPO, not {kind.upper()}: "
                                  + ("vLLM and the trainer exchange adapters" if kind == "grpo" else
                                     "its loss compares the model with the one it started from, which without an "
                                     "adapter is a second copy of the model") + "; train it with LoRA")
    if getattr(args, "fsdp", None):
        raise NotImplementedError("full fine-tuning does not train under FSDP; with several GPUs it trains under DDP")
    if info.get("split"):
        raise NotImplementedError("full fine-tuning does not train a model spread over several GPUs; each process "
                                  "trains on one GPU")
    check_optimizer(args.optim)


def check_optimizer(name: Any) -> None:
    name = str(getattr(name, "value", name))
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer {name!r}: full fine-tuning updates the weights in pieces, which takes an "
                         f"elementwise optimizer: {', '.join(OPTIMIZERS)}")


def optimizer_of(trainer) -> tuple:
    """The optimizer's class and arguments the trainer trains with."""
    from transformers import Trainer

    given = getattr(trainer, "optimizer_cls_and_kwargs", None)
    return given if given is not None else Trainer.get_optimizer_cls_and_kwargs(trainer.args, trainer.model)


def install(trainer) -> None:
    """Make the trainer update the float32 values of the weights."""
    if getattr(trainer, "optimizer", None) is not None or trainer.optimizer_cls_and_kwargs is not None:
        raise ValueError("full fine-tuning wraps the optimizer named in the config's optim; leave optimizers and "
                         "optimizer_cls_and_kwargs out")
    inner, kwargs = optimizer_of(trainer)
    trainer.optimizer_cls_and_kwargs = (MasterWeights, {"inner": inner, "in_32_bits": embeddings(trainer.model),
                                                        **kwargs})


def prepare(model, use_gradient_checkpointing: Any = "auto", compile_layers: Any = "auto"):
    """The model from meepsquared's from_pretrained, set to train every weight; returns it."""
    from meepsquared import _checkpointing, _compile, _save, _selective
    from meepsquared.models import _use_cache

    info = getattr(model, "_meepsquared", None)
    if info is None:
        raise TypeError("full fine-tuning takes a model loaded with meepsquared's from_pretrained")
    if hasattr(model, "peft_config"):
        raise ValueError("the model has adapters; full fine-tuning trains a model without them")
    if getattr(model, "is_loaded_in_4bit", False) or info.get("fp8") or info.get("nvfp4"):
        raise ValueError("full fine-tuning trains 16-bit weights; load the model without load_in_4bit, load_in_fp8 "
                         "and load_in_nvfp4")
    if info.get("vision"):
        raise NotImplementedError("full fine-tuning trains on text; train on images with LoRA")
    if info.get("engine") is not None:
        raise ValueError("full fine-tuning changes the expert stacks, which shared_vllm holds for vLLM too")
    dtypes = {p.dtype for p in model.parameters()}
    if not dtypes <= {torch.bfloat16, torch.float32}:
        raise ValueError("full fine-tuning trains bfloat16 weights, and this model has "
                         f"{', '.join(sorted(str(d).removeprefix('torch.') for d in dtypes))}")
    if compile_layers == "auto":
        compile_layers = (next(model.parameters()).device.type == "cuda"
                          and _compile.wanted(model.config, model.config._attn_implementation))
    if use_gradient_checkpointing == "selective":
        refusal = _selective.refusal(model, bool(compile_layers))
        if refusal:
            raise ValueError(f"use_gradient_checkpointing='selective': {refusal}")
    _use_cache(model, False)
    model.requires_grad_(True)
    model._meepsquared_full = True
    model._meepsquared_gradient_checkpointing = use_gradient_checkpointing
    model._meepsquared_compile_layers = bool(compile_layers)
    model._meepsquared_parameter_targets = False
    model._meepsquared_fused_lora = False
    _checkpointing.set_checkpointed(model, _checkpointing.recompute(use_gradient_checkpointing,
                                                                    len(_checkpointing.layers(model))))
    model.save_pretrained_merged = types.MethodType(_save.save, model)
    model.push_to_hub_merged = types.MethodType(_save.push, model)
    return model
