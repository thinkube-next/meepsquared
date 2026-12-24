# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""DPO: training on pairs of answers to one prompt, a chosen one and a rejected one, with TRL's DPOTrainer.

A step computes the log-probability of both answers under the model that
trains and under the reference model, and the loss is TRL's, unchanged. What
Meep² adds is how the model computes them:

- Packed batches. TRL's collator pads the 2 x pairs sequences of a batch to
  the longest. pack() wraps the forward that TRL's fused LM head put on the
  model: the padding is taken out, the sequences run end to end in one row
  with position ids that restart at each, as SFT's padding-free batches do,
  and each token's figures go back to its place in the padded batch, where
  TRL's loss reads them.
- The reference. TRL copies a PEFT model's adapter into a second, frozen
  adapter, "ref". A new LoRA adapter changes nothing (its B factors are
  zero), so its copy is the base model: drop_new_reference() removes it, and
  TRL then computes the reference with the adapters switched off. An adapter
  trained before keeps its copy.
- The checkpointed layers. The reference pass needs no recomputation, and
  TRL switches checkpointing off for it and on again for every layer.
  layout_kept() switches off the layers that recompute, and back on those
  alone, so the layout measured for the memory stays (meepsquared._checkpointing).
- The compiled layers. torch.compile makes one version of a layer for a pass
  with gradients and another for a pass without, and in 16 bits the two round
  differently: a new adapter's log-ratios come out up to 2 nats from zero on
  Gemma 4. as_training() runs the reference pass through the version that
  trains, keeping nothing for a backward pass.

The data is tokenized by TRL's own preparation, run without a trainer (see
tokenized), into prompt_ids, chosen_ids and rejected_ids. The two sequences of
pair i are the lengths 2i and 2i + 1 of one flat list (lengths), so that the
memory of a batch of pairs is measured as a batch of sequences.
"""

import contextlib
import dataclasses
import functools
import hashlib
from typing import Optional

PROMPT_IDS, CHOSEN_IDS, REJECTED_IDS = "prompt_ids", "chosen_ids", "rejected_ids"
IDS = (PROMPT_IDS, CHOSEN_IDS, REJECTED_IDS)
# The columns of a pair as the data gives it; without a prompt, it is what the two answers start with
COLUMNS = ("prompt", "chosen", "rejected")
# The figures of each token TRL's fused LM head returns
_FIGURES = ("log_probs", "entropy", "log_sum_sq_probs", "mean_logits", "is_top1", "label_mask")
# The preprocessing's own column: a pair whose two answers are the same tokens
SAME = "_same"


# The model's side

def pack(base) -> None:
    """Make the fused forward of `base`, the Transformers model TRL's fused LM head was added to, compute a padded
    batch as one row without the padding."""
    import torch

    from meepsquared import _vision

    padded_forward = base.forward

    @functools.wraps(padded_forward)
    def packed_forward(*args, **kwargs):
        if not kwargs.get("fused_lm_head") or kwargs.get("attention_mask") is None:
            return padded_forward(*args, **kwargs)
        ids, labels = kwargs.pop("input_ids"), kwargs.pop("labels")
        kept = kwargs.pop("attention_mask").bool()
        places = (kept.cumsum(1) - 1)[kept]
        # A sequence's first token follows none of its own: it is not scored from the sequence before
        row = _vision._with_boundaries({"input_ids": ids[kept][None], "position_ids": places[None],
                                        "labels": labels[kept].masked_fill(places == 0, -100)[None]})
        out = padded_forward(*args, **row, **kwargs)
        for name in _FIGURES:
            figures = getattr(out, name)
            if figures is not None:
                # The figure at t is of the token t + 1; no figure is of the row's first token
                of_tokens = torch.cat([figures.new_zeros((1, 1)), figures], dim=1)[0]
                in_place = figures.new_zeros(kept.shape).masked_scatter(kept.to(figures.device), of_tokens)
                setattr(out, name, in_place[:, 1:])
        return out

    base.forward = packed_forward


def drop_new_reference(model) -> bool:
    """Remove the frozen copy TRL made of an adapter that changes nothing yet; returns whether it was removed."""
    from peft import LoraConfig

    if "ref" not in getattr(model, "peft_config", {}) or not isinstance(model.peft_config["ref"], LoraConfig):
        return False
    changing = [p for name, p in model.named_parameters()
                if (".lora_B." in name or ".lora_embedding_B." in name) and ".ref" in name]
    if not changing or any(bool(p.detach().any()) for p in changing):
        return False
    model.delete_adapter("ref")
    return True


def _not_kept(_):
    """What autograd keeps of a tensor it would save for the backward pass of a pass that has none."""


@contextlib.contextmanager
def as_training(model):
    """Inside the context, a pass without gradients of a model in training runs its compiled layers in the version a
    pass with gradients runs. Autograd saves nothing of it, and its outputs carry no gradient."""
    import torch

    from meepsquared import _compile

    if not model.training or not _compile.compiled(model):
        yield
        return
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    forward = base.forward

    @functools.wraps(forward)
    def recorded(*args, **kwargs):
        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(_not_kept, _not_kept):
            out = forward(*args, **kwargs)
        for field in dataclasses.fields(out):
            value = getattr(out, field.name)
            if isinstance(value, torch.Tensor):
                setattr(out, field.name, value.detach())
        return out

    base.forward = recorded
    try:
        yield
    finally:
        base.forward = forward


def layout_kept(disable_checkpointing, reference: bool = False):
    """TRL's disable_gradient_checkpointing, for a module that holds it: on a meepsquared model, the layers that
    recompute stop doing so inside the context, and those alone start again after it. `reference`: the context holds
    a reference pass alone, which then runs as_training."""

    @contextlib.contextmanager
    def disabled(model, gradient_checkpointing_kwargs=None):
        if getattr(model, "_meepsquared", None) is None:
            with disable_checkpointing(model, gradient_checkpointing_kwargs):
                yield
            return
        recomputing = [module for module in model.modules() if getattr(module, "gradient_checkpointing", False)]
        for module in recomputing:
            module.gradient_checkpointing = False
        try:
            with as_training(model) if reference else contextlib.nullcontext():
                yield
        finally:
            for module in recomputing:
                module.gradient_checkpointing = True

    return disabled


def check_model(info: dict, args) -> None:
    """Refuse what DPO does not train."""
    for name, what in (("fp8", "weights in FP8"), ("nvfp4", "weights in NVFP4"),
                       ("split", "a model spread over several GPUs")):
        if info.get(name):
            raise NotImplementedError(f"DPO does not train {what}; it trains LoRA on 16-bit or 4-bit weights, each "
                                      "process on one GPU")
    if getattr(args, "fsdp", None):
        raise NotImplementedError("DPO does not train under FSDP; with several GPUs it trains under DDP")


def skip_tokenized(prepare):
    """TRL's DPOTrainer._prepare_dataset, which returns a dataset that holds its tokens and not its text as it is."""

    @functools.wraps(prepare)
    def prepared(self, dataset, *args, **kwargs):
        columns = getattr(dataset, "column_names", None) or []
        if set(IDS) <= set(columns) and not set(COLUMNS) & set(columns):
            return dataset
        return prepare(self, dataset, *args, **kwargs)

    return prepared


# The batches

def lengths(dataset, max_length: Optional[int]) -> list:
    """The tokens of each sequence of a tokenized dataset of pairs, cut to max_length: those of pair i, its prompt
    with the chosen answer and with the rejected one, at 2i and 2i + 1."""
    import pyarrow.compute as pc

    missing = [name for name in IDS if name not in dataset.column_names]
    if missing:
        raise ValueError(f"the tokenized pairs have no column {missing}; the dataset has {dataset.column_names}")
    table = dataset.with_format("arrow")
    prompts, chosen, rejected = (pc.list_value_length(table[name]).to_pylist() for name in IDS)
    flat = [prompt + answer for prompt, *answers in zip(prompts, chosen, rejected) for answer in answers]
    return flat if max_length is None else [min(n, max_length) for n in flat]


def sequences(batches) -> list:
    """Batches of pairs, as batches of their sequences in the flat list of lengths."""
    return [[place for pair in batch for place in (2 * pair, 2 * pair + 1)] for batch in batches]


def longest_pairs(flat: list, micro: int, padding_free: bool, multiple: Optional[int] = None):
    """The largest batch of `micro` pairs any order of the data can make (an meepsquared._checkpointing.Shape)."""
    import heapq

    from meepsquared import _checkpointing

    def size(pair: int) -> int:
        two = flat[2 * pair], flat[2 * pair + 1]
        return sum(two) if padding_free else max(two)

    pairs = heapq.nlargest(micro, range(len(flat) // 2), key=size)
    return _checkpointing.largest_batch(sequences([pairs]), flat, padding_free, multiple)


def answer_share(dataset) -> float:
    """The share of the sequences' tokens that are an answer's, which the loss scores."""
    import pyarrow.compute as pc

    table = dataset.with_format("arrow")
    prompts, chosen, rejected = (pc.sum(pc.list_value_length(table[name])).as_py() for name in IDS)
    return (chosen + rejected) / (2 * prompts + chosen + rejected)


def inputs_of(share: float):
    """How a batch of a Shape is made for the timed steps (see meepsquared._sessions.time_steps): the padded batch
    TRL's collator gives for sequences of those lengths, the last `share` of each an answer."""

    def make(shape, device) -> dict:
        import torch

        held = shape.lengths if shape.lengths is not None else (shape.length,) * shape.rows
        places = torch.arange(max(held), device=device).expand(len(held), -1)
        ends = torch.tensor(held, device=device)[:, None]
        # At least the last token is an answer's, and the first is the prompt's
        starts = torch.tensor([min(max(round(n * (1 - share)), 1), n - 1) for n in held], device=device)[:, None]
        mask = (places < ends).long()
        return {"input_ids": torch.zeros_like(mask), "attention_mask": mask,
                "completion_mask": mask * (places >= starts)}

    return make


# The data's side

class _Tokenizing:
    """Stands in for TRL's DPOTrainer in its _prepare_dataset, which reads the tokenizer of the trainer."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer


def with_one_prompt(dataset, where: str):
    """The pairs without a prompt of text beside conversations: the conversations hold their prompt themselves."""
    first = dataset[0]
    conversations = [name for name in ("chosen", "rejected") if isinstance(first[name], list)]
    if len(conversations) == 1:
        raise ValueError(f"{where}: 'chosen' and 'rejected' are both conversations or both text; {conversations[0]!r} "
                         "alone is a conversation")
    if conversations and isinstance(first.get("prompt"), str):
        return dataset.remove_columns("prompt")
    if not conversations and "prompt" in first and not isinstance(first["prompt"], str):
        raise ValueError(f"{where}: 'prompt' is a conversation, and 'chosen' and 'rejected' are text; give all three "
                         "alike")
    return dataset


def render_failures(batch: dict, tokenizer) -> dict:
    """Per row: the error of TRL's prompt extraction, the chat template or the tokenizer, or "" where it renders."""
    from trl.data_utils import maybe_extract_prompt

    from meepsquared import _data_checks, _preprocess

    failures = []
    for row in _data_checks._rows_of(batch):
        failure = ""
        try:
            pair = maybe_extract_prompt({name: row[name] for name in COLUMNS if name in row})
            for answer in (pair["chosen"], pair["rejected"]):
                if isinstance(answer, str):
                    tokenizer(pair["prompt"] + answer)
                else:
                    tokenizer.apply_chat_template(pair["prompt"] + answer, tokenize=True)
        except Exception as error:  # noqa: BLE001 (any error of the template or the tokenizer names the row)
            failure = f"{type(error).__name__}: {error}"
        failures.append(failure)
    return {_preprocess.FAILURE: failures}


def tokenized(build, dataset, where: str, args):
    """The pairs tokenized as TRL's DPOTrainer tokenizes them, without a trainer or a model. `build`: the
    meepsquared._preprocess.Building the passes run in."""
    from trl import DPOTrainer
    from trl.trainer import dpo_trainer

    from meepsquared import _preprocess

    dataset = with_one_prompt(dataset, where)
    # TRL runs its tokenization main process first, behind process-group barriers every process must enter; a
    # preprocessing runs in one process, so the barriers are left out
    ordered = dpo_trainer.global_then_local_main_first
    dpo_trainer.global_then_local_main_first = contextlib.nullcontext
    try:
        return DPOTrainer._prepare_dataset(_Tokenizing(build.tokenizer), dataset, build.tokenizer, args, where)
    except Exception as error:  # noqa: BLE001 (TRL tokenizes a set at once: each row is rendered alone)
        rendered = _preprocess._map(dataset, render_failures, build.folder, f"{where}: rendering", build.cores,
                                    fn_kwargs={"tokenizer": build.tokenizer})
        rendering = set(_preprocess.where(rendered, _preprocess.FAILURE, ""))
        failed = [i for i in range(len(rendered)) if i not in rendering]
        if not failed:
            raise
        raise ValueError(f"pairs that do not render through the chat template or the tokenizer: {where} rows "
                         f"{_preprocess.rows_text(_preprocess.named(rendered, failed))} "
                         f"({rendered[failed[0]][_preprocess.FAILURE]})") from error
    finally:
        dpo_trainer.global_then_local_main_first = ordered


def _cut_pairs(batch: dict, max_length: int) -> dict:
    """Each pair with its answers cut to what max_length leaves after the prompt, and the facts of the checks: the
    tokens of its two sequences, whether one was longer, whether the prompt is empty or leaves an answer no token,
    and whether the two answers are the same."""
    from meepsquared import _preprocess

    out = {name: [] for name in (CHOSEN_IDS, REJECTED_IDS, _preprocess.LENGTH, _preprocess.EMPTY, _preprocess.LONGER,
                                 _preprocess.NO_ANSWER, SAME)}
    for prompt, chosen, rejected in zip(*(batch[name] for name in IDS)):
        room = max(max_length - len(prompt), 0)
        kept = chosen[:room], rejected[:room]
        out[CHOSEN_IDS].append(kept[0])
        out[REJECTED_IDS].append(kept[1])
        out[_preprocess.LENGTH].append(2 * len(prompt) + len(kept[0]) + len(kept[1]))
        out[_preprocess.EMPTY].append(not prompt)
        out[_preprocess.LONGER].append(max(len(chosen), len(rejected)) > room)
        out[_preprocess.NO_ANSWER].append(not kept[0] or not kept[1])
        out[SAME].append(bool(kept[0]) and kept[0] == kept[1])
    return out


def facts(build, dataset, where: str) -> tuple:
    """(the tokenized pairs cut to max_length, without those that teach nothing, the facts of the checks)."""
    from meepsquared import _preprocess as p

    counted = p._map(dataset, _cut_pairs, build.folder, f"{where}: pairs and lengths", build.cores,
                     fn_kwargs={"max_length": build.max_length})
    empty = p.where(counted, p.EMPTY)
    if empty:
        raise ValueError(f"pairs without a prompt: {where} rows {p.rows_text(p.named(counted, empty))}; give a "
                         "'prompt' column, or two answers that start with the same prompt")
    longer, none, same = (p.where(counted, name) for name in (p.LONGER, p.NO_ANSWER, SAME))
    left_out = set(none) | set(same)
    if len(left_out) == len(counted):
        raise ValueError(f"{where}: no pair has two different answers within {build.max_length} tokens")
    found = {"rows": len(counted), "longer": p.named(counted, longer),
             "answers_cut": p.named(counted, longer), "no_answer": p.named(counted, none),
             "same_answers": p.named(counted, same)}
    if left_out:
        counted = counted.select([i for i in range(len(counted)) if i not in left_out])
    return counted.remove_columns([p.EMPTY, p.LONGER, p.NO_ANSWER, SAME]), found


def text_hashes(batch: dict, tokenizer) -> dict:
    """Per pair: a 16-byte hash of its prompt and its two answers, decoded and normalized, for the overlap check."""
    from meepsquared import _data_checks, _preprocess

    parts = [tokenizer.batch_decode(batch[name]) for name in IDS]
    texts = ("\n".join(_data_checks.normalized(part) for part in row) for row in zip(*parts))
    return {_preprocess.HASH: [hashlib.blake2b(text.encode(), digest_size=16).digest() for text in texts]}


def checks_text(found: dict, max_length: int) -> str:
    """What the checks found, for the plan's line."""
    return (f"{found['rows']:,} pairs render; {found['longer']['count']:,} with an answer cut at {max_length} tokens; "
            f"{found['no_answer']['count']:,} whose prompt leaves an answer no token and "
            f"{found['same_answers']['count']:,} with two answers alike, left out")
