# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""DPO, KTO and ORPO: training on which answers are better, with TRL's DPOTrainer, KTOTrainer and ORPOTrainer.

DPO and ORPO learn from pairs of answers to one prompt, a chosen one and a
rejected one; KTO from single answers, each marked desirable or not. DPO and
KTO compare the log-probabilities of the model that trains with those of a
reference model; ORPO has no reference, and learns to write the chosen answer
at the same time. The losses are TRL's, unchanged. What Meep² adds is how the
model computes the log-probabilities:

- Packed batches. TRL's collators pad the sequences of a batch to the
  longest. pack() wraps the forward that TRL's fused LM head put on the
  model: the padding is taken out, the sequences run end to end in one row
  with position ids that restart at each, as SFT's padding-free batches do,
  and each token's figures go back to its place in the padded batch, where
  TRL's loss reads them.
- The reference. TRL copies a PEFT model's adapter into a second, frozen
  adapter, "ref". A new LoRA adapter changes nothing (its B factors are
  zero), so its copy is the base model: drop_new_reference() removes it, and
  TRL then computes the reference with the adapters switched off. An adapter
  trained before keeps its copy.
- The reference of full fine-tuning. Without an adapter the model it started
  from is gone after the first step, and a second copy would take as much
  memory again. So the model scores the answers once, before its first step
  (score_ahead), and TRL reads the scores from the data, as its
  precompute_ref_log_probs does. Scored are the examples the training's laid
  out micro-batches train, and the evaluation's.
- The checkpointed layers. The reference pass needs no recomputation, and
  TRL switches checkpointing off for it and on again for every layer.
  layout_kept() switches off the layers that recompute, and back on those
  alone, so the layout measured for the memory stays (meepsquared._checkpointing).
- The compiled layers. torch.compile makes one version of a layer for a pass
  with gradients and another for a pass without, and in 16 bits the two round
  differently: a new adapter's log-ratios come out up to 2 nats from zero on
  Gemma 4. as_training() runs the reference pass through the version that
  trains, keeping nothing for a backward pass.
- KTO's mismatched answers. KTO compares each answer's figures with those of
  answers to other prompts: each prompt of a micro-batch with the answer of
  the example before it. TRL pairs them ahead, for batches in the data's
  order; WithMismatched pairs them in the micro-batch as it is collated, so
  any order trains. Their pass without gradients also runs as_training().
  Scored ahead, each example keeps one mismatched answer (mismatched_ahead).
- ORPO's logits. TRL's ORPOTrainer builds the logits of every token, prompt
  and padding included; fused_forward computes the same figures with TRL's
  fused LM head, a tile at a time.

The data is tokenized by TRL's own preparation, run without a trainer (see
tokenized), into prompt_ids, chosen_ids and rejected_ids, or prompt_ids,
completion_ids and label. The two sequences of pair i are the lengths 2i and
2i + 1 of one flat list (lengths), so that the memory of a batch of pairs is
measured as a batch of sequences.
"""

import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect
from typing import Optional

PROMPT_IDS, CHOSEN_IDS, REJECTED_IDS = "prompt_ids", "chosen_ids", "rejected_ids"
IDS = (PROMPT_IDS, CHOSEN_IDS, REJECTED_IDS)
# KTO's columns: one answer, and whether it is desirable; beside them, an answer to another prompt
COMPLETION_IDS, LABEL, MISMATCHED_IDS = "completion_ids", "label", "KL_completion_ids"
ANSWER_IDS = (PROMPT_IDS, COMPLETION_IDS, LABEL)
# The tasks that learn from preferences, and those of them that take pairs
TASKS, PAIRED = ("dpo", "kto", "orpo"), ("dpo", "orpo")
# The tasks that compare the model with the one it started from
REFERENCED = ("dpo", "kto")
# The columns of a pair as the data gives it; without a prompt, it is what the two answers start with
COLUMNS = ("prompt", "chosen", "rejected")
# The columns of an answer marked desirable or not
ANSWER_COLUMNS = ("prompt", "completion", LABEL)
# The balance of the two labels' weighted counts, desirable over undesirable, KTO's paper recommends (Eq. 8)
BALANCE = (1.0, 4 / 3)
# The columns that hold the reference's scores of an example's sequences, as TRL's trainers name them
SCORES = {"dpo": ("ref_chosen_logps", "ref_rejected_logps"), "kto": ("ref_logps", "ref_KL_logps")}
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
        # With images (see meepsquared._vision)
        kwargs.pop("mm_token_type_ids", None)
        rope = kwargs.pop(_vision.ROPE_POSITIONS, None)
        if rope is not None:
            row[_vision.ROPE_POSITIONS] = rope[:, kept][:, None]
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


def mismatched_as_training(compute):
    """KTOTrainer._compute_kl_logps, on a meepsquared model: the pass of the model that trains over the mismatched
    answers runs as the reference's does (see layout_kept), so that the two round alike."""
    import torch

    kept = layout_kept(None, reference=True)

    @functools.wraps(compute)
    def computed(self, model, batch):
        # Without gradients already, it is the reference's pass, or an evaluation
        if getattr(self.model, "_meepsquared", None) is None or not torch.is_grad_enabled():
            return compute(self, model, batch)
        with kept(self.model):
            return compute(self, model, batch)

    return computed


# The reference of full fine-tuning

def scores_later(precompute, task: str):
    """TRL's _precompute_ref_logps, which scores a dataset as the trainer is built, for a model whose every weight
    trains (meepsquared._full): the trainer's own data waits for its first step (see scored_first), when its
    micro-batches are laid out; a dataset given to evaluate() before that is scored at once."""
    from meepsquared import _full

    @functools.wraps(precompute)
    def computed(self, dataset, *args, **kwargs):
        if not _full.is_full(self.model):
            return precompute(self, dataset, *args, **kwargs)
        # Set once the trainer is built
        return _scored(self, dataset, task) if hasattr(self, "_meepsquared_scored") else dataset

    return computed


def no_hash(hash_module):
    """TRL's hash_module, which reads every weight to name the scores' cache, but not for a model whose scores are
    not cached (see scores_later)."""
    from meepsquared import _full

    @functools.wraps(hash_module)
    def hashed(module):
        return None if _full.is_full(module) else hash_module(module)

    return hashed


def scored_first(run, task: str):
    """The trainer's train() or evaluate(), after the starting model has scored the answers."""

    @functools.wraps(run)
    def after_scores(self, *args, **kwargs):
        if getattr(self, "_meepsquared_scored", True) is False:
            score_ahead(self, task)
        return run(self, *args, **kwargs)

    return after_scores


def score_ahead(trainer, task: str) -> None:
    """Give the trainer's data the scores of the model as it is now, the reference: the examples its micro-batches
    train where they are laid out (meepsquared._batches), else all, and the evaluation's."""
    if trainer.state.global_step:
        raise RuntimeError("the reference's scores are the starting model's, and this model has trained already")
    layout = getattr(trainer, "_meepsquared_layout", None)
    rows = sorted({row for batch in layout.trained for row in batch}) if layout is not None else None
    trainer.train_dataset = _scored(trainer, trainer.train_dataset, task, rows)
    held = trainer.eval_dataset
    if isinstance(held, dict):
        trainer.eval_dataset = {name: _scored(trainer, dataset, task) for name, dataset in held.items()}
    elif held is not None:
        trainer.eval_dataset = _scored(trainer, held, task)
    trainer._meepsquared_scored = True


def _scored(trainer, dataset, task: str, rows: Optional[list] = None):
    """The dataset with the columns SCORES, computed by the trainer's model in micro-batches of like lengths, each
    process its share. A row outside `rows` holds NaN."""
    import torch
    import torch.distributed as dist

    if task == "kto" and trainer.calculate_KL and MISMATCHED_IDS not in dataset.column_names:
        dataset = mismatched_ahead(dataset, trainer.args.seed)
    names = SCORES[task] if task == "dpo" or trainer.calculate_KL else SCORES[task][:1]
    rows = list(range(len(dataset))) if rows is None else rows
    each = len(_ids_of(dataset)) - 1
    tokens = lengths(dataset, trainer.args.max_length)
    ordered = sorted(rows, key=lambda row: max(tokens[each * row:each * (row + 1)]), reverse=True)
    size = trainer.args.per_device_train_batch_size
    batches = [ordered[start:start + size] for start in range(0, len(ordered), size)]
    process, count = trainer.accelerator.process_index, trainer.accelerator.num_processes
    model, device, found = trainer.model, trainer.accelerator.device, []
    was_training, given = model.training, model.__dict__.get("forward")
    if getattr(trainer.accelerator, "native_amp", False):
        # As in training, where Accelerate turns the outputs to float32 before they are summed
        from accelerate.utils import convert_outputs_to_fp32

        model.forward = convert_outputs_to_fp32(model.forward)
    # In training mode the layers run as they do in training (see as_training)
    model.train()
    try:
        for batch in batches[process::count]:
            inputs = trainer.data_collator([dataset[row] for row in batch])
            inputs = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                      for name, value in inputs.items()}
            scores = trainer.compute_ref_log_probs(model, inputs)[:len(names)]
            found += zip(batch, *(column.float().tolist() for column in scores))
    finally:
        model.train(was_training)
        if given is not None:
            model.forward = given
        else:
            model.__dict__.pop("forward", None)
    if count > 1:
        shares = [None] * count
        dist.all_gather_object(shares, found)
        found = [scored for share in shares for scored in share]
    columns = {name: [float("nan")] * len(dataset) for name in names}
    for row, *scores in found:
        for name, score in zip(names, scores):
            columns[name][row] = score
    for name, column in columns.items():
        dataset = dataset.add_column(name, column)
    return dataset


def mismatched_ahead(dataset, seed: int):
    """The dataset with, for each example, the answer of an example with another prompt, chosen in a seeded order;
    where every prompt is the same, any other example's."""
    import torch

    prompts, answers = dataset[PROMPT_IDS], dataset[COMPLETION_IDS]
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    partners = [0] * len(order)
    for place, row in enumerate(order):
        others = (order[place - back] for back in range(1, len(order)))
        first = order[place - 1]
        partners[row] = next((other for other in others if prompts[other] != prompts[row]), first)
    return dataset.add_column(MISMATCHED_IDS, [answers[partner] for partner in partners])


def fused_forward(forward):
    """ORPOTrainer.concatenated_forward, on a meepsquared model: the figures TRL reads from the logits of every
    token, computed by its fused LM head. In place of the logits, which TRL averages for its metrics, it returns the
    mean logit of each real token."""

    @functools.wraps(forward)
    def concatenated_forward(self, model, batch):
        import torch

        if getattr(self.model, "_meepsquared", None) is None:
            return forward(self, model, batch)
        both = self.concatenated_inputs(batch, padding_value=self.padding_value, device=self.accelerator.device)
        ids, mask, answers = (both[f"concatenated_{name}"] for name in ("input_ids", "attention_mask", "labels"))
        multiple = self.args.pad_to_multiple_of
        if multiple and not self.args.padding_free:
            more = -ids.shape[1] % multiple
            ids, mask, answers = (torch.nn.functional.pad(tensor, (0, more), value=value) for tensor, value in
                                  ((ids, self.padding_value), (mask, 0), (answers, -100)))
        labels = ids.masked_fill(mask == 0, -100)
        extra = {"output_router_logits": True} if self.aux_loss_enabled else {}
        out = model(input_ids=ids, attention_mask=mask, labels=labels, fused_lm_head=True, use_cache=False, **extra)
        count = len(batch["chosen_labels"])
        log_probs = out.log_probs.float()
        scored, of_answers = labels[:, 1:] != -100, answers[:, 1:] != -100
        # The loss of writing the chosen answer counts its prompt too
        nll = -log_probs[:count].sum() / scored[:count].sum()
        means = (log_probs * of_answers).sum(-1) / of_answers.sum(-1)
        figures = (means[:count], means[count:], out.mean_logits[:count][scored[:count]],
                   out.mean_logits[count:][scored[count:]], nll)
        return (*figures, out.aux_loss) if self.aux_loss_enabled else figures

    return concatenated_forward


def add_fused_head(base) -> None:
    """TRL's fused LM head on `base`, with the figures fused_forward reads."""
    from trl.trainer.utils import add_fused_lm_head

    add_fused_lm_head(base, outputs=("log_probs", "mean_logits"))


def check_model(info: dict, args, name_of_task: str) -> None:
    """Refuse what DPO, KTO and ORPO do not train."""
    for name, what in (("fp8", "weights in FP8"), ("nvfp4", "weights in NVFP4"),
                       ("split", "a model spread over several GPUs")):
        if info.get(name):
            raise NotImplementedError(f"{name_of_task} does not train {what}; it trains LoRA on 16-bit or 4-bit "
                                      "weights, each process on one GPU")
    if getattr(args, "fsdp", None):
        raise NotImplementedError(f"{name_of_task} does not train under FSDP; with several GPUs it trains under DDP")


def _holds_tokens(dataset, ids=IDS) -> bool:
    """Whether the dataset holds its tokens, the columns `ids`, and not its text."""
    columns = set(getattr(dataset, "column_names", None) or [])
    return set(ids) <= columns and not columns & {"prompt", "completion", "chosen", "rejected"}


def skip_tokenized(prepare, ids=IDS):
    """TRL's DPOTrainer._prepare_dataset or KTOTrainer's, which returns a dataset that holds its tokens and not its
    text as it is."""

    @functools.wraps(prepare)
    def prepared(self, dataset, *args, **kwargs):
        if _holds_tokens(dataset, ids):
            return dataset
        return prepare(self, dataset, *args, **kwargs)

    return prepared


def takes_tokenized(init):
    """ORPOTrainer.__init__, which tokenizes the text it is given, for pairs that hold their tokens already: it gets
    them as they are, and collates them itself."""
    import datasets

    class AsItIs(datasets.Dataset):
        """A dataset whose passes change nothing."""

        def map(self, *args, **kwargs):
            return self

        def filter(self, *args, **kwargs):
            return self

    signature = inspect.signature(init)

    @functools.wraps(init)
    def initialized(*call_args, **call_kwargs):
        bound = signature.bind(*call_args, **call_kwargs)
        given = {name: bound.arguments[name] for name in ("train_dataset", "eval_dataset")
                 if _holds_tokens(bound.arguments.get(name))}
        for name, dataset in given.items():
            view = copy.copy(dataset)
            view.__class__ = AsItIs
            bound.arguments[name] = view
        init(*bound.args, **bound.kwargs)
        trainer = bound.arguments["self"]
        for name, dataset in given.items():
            setattr(trainer, name, dataset)
        if given:
            trainer.data_collator = Pairs(trainer.data_collator, trainer.max_length)

    return initialized


class Pairs:
    """ORPO's collator for tokenized pairs: each pair as TRL's ORPOTrainer tokenizes one, then TRL's collator."""

    def __init__(self, collator, max_length: Optional[int]):
        self.collator, self.max_length = collator, max_length

    def __call__(self, examples):
        rows = []
        for example in examples:
            if CHOSEN_IDS not in example:
                rows.append(example)
                continue
            prompt = example[PROMPT_IDS]
            row = {"prompt_input_ids": prompt, "prompt_attention_mask": [1] * len(prompt)}
            for side, answer in (("chosen", example[CHOSEN_IDS]), ("rejected", example[REJECTED_IDS])):
                ids = (prompt + answer)[:self.max_length]
                row.update({f"{side}_input_ids": ids, f"{side}_attention_mask": [1] * len(ids),
                            f"{side}_labels": ([-100] * len(prompt) + answer)[:self.max_length]})
            rows.append(row)
        return self.collator(rows)


class WithMismatched:
    """KTO's collator: beside each example, its prompt with the answer of the example before it in the micro-batch
    (the first with the last's), as TRL pairs them, where the data does not hold one already."""

    def __init__(self, collator):
        self.collator = collator

    def __call__(self, examples):
        if MISMATCHED_IDS not in examples[0]:
            answers = [example[COMPLETION_IDS] for example in examples]
            examples = [{**example, MISMATCHED_IDS: answer}
                        for example, answer in zip(examples, answers[-1:] + answers[:-1])]
        return self.collator(examples)


# The batches

def _ids_of(dataset) -> tuple:
    """The columns of a tokenized dataset that hold the prompt, then its one answer or its two."""
    for ids in (IDS, ANSWER_IDS[:2]):
        if set(ids) <= set(dataset.column_names):
            return ids
    raise ValueError(f"the tokenized answers are in the columns {IDS} or {ANSWER_IDS[:2]}; the dataset has "
                     f"{dataset.column_names}")


def lengths(dataset, max_length: Optional[int]) -> list:
    """The tokens of each sequence of a tokenized dataset, cut to max_length: an answer with its prompt; of pair i,
    its prompt with the chosen answer and with the rejected one, at 2i and 2i + 1. Of data with images, the tokens
    counted as it was preprocessed, none longer (see meepsquared._vision)."""
    import pyarrow.compute as pc

    from meepsquared import _vision

    if _vision.TOKENS in dataset.column_names:
        return [n for pair in dataset[_vision.TOKENS] for n in pair]
    table = dataset.with_format("arrow")
    # The pairs as ORPOTrainer tokenizes them hold the prompt in each sequence
    whole = [f"{side}_input_ids" for side in ("chosen", "rejected")]
    if set(whole) <= set(dataset.column_names):
        both = (pc.list_value_length(table[name]).to_pylist() for name in whole)
        flat = [n for pair in zip(*both) for n in pair]
    else:
        prompts, *answers = (pc.list_value_length(table[name]).to_pylist() for name in _ids_of(dataset))
        flat = [prompt + answer for prompt, *of_row in zip(prompts, *answers) for answer in of_row]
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
    prompts, *answers = (pc.sum(pc.list_value_length(table[name])).as_py() for name in _ids_of(dataset))
    return sum(answers) / (len(answers) * prompts + sum(answers))


def label_weights(desirable: int, undesirable: int) -> tuple:
    """(the desirable answers' weight, the undesirable ones'): 1 for both, or for the rarer the smallest weight that
    brings the two weighted counts into BALANCE. Data with one label alone has nothing to balance."""
    if not desirable or not undesirable:
        return 1.0, 1.0
    ratio, (low, high) = desirable / undesirable, BALANCE
    if ratio < low:
        return low / ratio, 1.0
    return 1.0, max(ratio / high, 1.0)


def inputs_of(share: float, task: str = "dpo", scored: bool = False):
    """How a batch of a Shape is made for the timed steps (see meepsquared._sessions.time_steps): the padded batch
    TRL's collator gives the task for sequences of those lengths, the last `share` of each an answer. `scored`: with
    the reference's scores beside them (see score_ahead)."""

    def of_task(shape, device) -> dict:
        import torch

        batch = make(shape, device)
        if task == "kto":
            batch.update({f"KL_{name}": tensor for name, tensor in list(batch.items())})
            batch[LABEL] = torch.arange(len(batch["input_ids"]), device=device) % 2 == 0
        elif task == "orpo":
            labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)
            columns = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"], "labels": labels}
            batch = {f"{side}_{name}": tensor[place::2] for place, side in enumerate(("chosen", "rejected"))
                     for name, tensor in columns.items()}
        if scored and task in SCORES:
            examples = shape.rows if task == "kto" else shape.rows // 2
            batch.update({name: torch.zeros(examples, device=device) for name in SCORES[task]})
        return batch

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

    return of_task


# The data's side

class _Tokenizing:
    """Stands in for TRL's DPOTrainer or KTOTrainer in its _prepare_dataset, which reads the trainer's tokenizer, and
    whether to pair the mismatched answers (WithMismatched pairs them)."""

    calculate_KL = False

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


def check_answers(dataset, where: str) -> None:
    """Refuse single answers KTO cannot take: a label that is not true or false, or a prompt and an answer that are
    not alike, both text or both conversations."""
    kind = getattr(dataset.features[LABEL], "dtype", None)
    if kind != "bool" or None in dataset.unique(LABEL):
        raise ValueError(f"{where}: {LABEL!r} says of every answer whether it is desirable, true or false; the column "
                         f"holds {kind if kind != 'bool' else 'rows without a label'}")
    first = dataset[0]
    if isinstance(first["prompt"], str) != isinstance(first["completion"], str):
        raise ValueError(f"{where}: 'prompt' and 'completion' are both conversations or both text")


def one_by_one(batch: dict) -> dict:
    """Each pair as two examples, its chosen answer desirable and its rejected one not, the other columns repeated."""
    from trl.data_utils import maybe_extract_prompt

    from meepsquared import _data_checks

    others = [name for name in batch if name not in COLUMNS]
    out = {name: [] for name in (*others, *ANSWER_COLUMNS)}
    for row in _data_checks._rows_of(batch):
        pair = maybe_extract_prompt({name: row[name] for name in COLUMNS if name in row})
        for side, desirable in (("chosen", True), ("rejected", False)):
            example = {**{name: row[name] for name in others}, "prompt": pair["prompt"], "completion": pair[side],
                       LABEL: desirable}
            for name, value in example.items():
                out[name].append(value)
    return out


def render_failures(batch: dict, tokenizer) -> dict:
    """Per row: the error of TRL's prompt extraction, the chat template or the tokenizer, or "" where it renders."""
    from trl.data_utils import maybe_extract_prompt

    from meepsquared import _data_checks, _preprocess

    failures = []
    for row in _data_checks._rows_of(batch):
        failure = ""
        try:
            pair = row
            if "completion" not in row:
                pair = maybe_extract_prompt({name: row[name] for name in COLUMNS if name in row})
            for answer in (pair[name] for name in ("completion", "chosen", "rejected") if name in pair):
                if isinstance(answer, str):
                    tokenizer(pair["prompt"] + answer)
                else:
                    tokenizer.apply_chat_template(pair["prompt"] + answer, tokenize=True)
        except Exception as error:  # noqa: BLE001 (any error of the template or the tokenizer names the row)
            failure = f"{type(error).__name__}: {error}"
        failures.append(failure)
    return {_preprocess.FAILURE: failures}


def tokenized(build, dataset, where: str, args, task: str):
    """The answers tokenized as TRL tokenizes them, without a trainer or a model: pairs as its DPOTrainer does, for
    ORPO too, and KTO's single answers as its KTOTrainer does. `build`: the meepsquared._preprocess.Building the
    passes run in."""
    from trl.trainer import dpo_trainer, kto_trainer

    from meepsquared import _preprocess

    module, trainer_cls = ((kto_trainer, kto_trainer.KTOTrainer) if task == "kto"
                           else (dpo_trainer, dpo_trainer.DPOTrainer))
    paired = "chosen" in dataset.column_names
    if paired:
        dataset = with_one_prompt(dataset, where)
    else:
        check_answers(dataset, where)
    # TRL runs its tokenization main process first, behind process-group barriers every process must enter; a
    # preprocessing runs in one process, so the barriers are left out
    ordered = module.global_then_local_main_first
    module.global_then_local_main_first = contextlib.nullcontext
    try:
        answers = dataset
        if paired and task == "kto":
            answers = _preprocess._map(dataset, one_by_one, build.folder, f"{where}: one answer at a time",
                                       build.cores, remove_columns=[name for name in COLUMNS
                                                                    if name in dataset.column_names])
        return trainer_cls._prepare_dataset(_Tokenizing(build.tokenizer), answers, build.tokenizer, args, where)
    except Exception as error:  # noqa: BLE001 (TRL tokenizes a set at once: each row is rendered alone)
        rendered = _preprocess._map(dataset, render_failures, build.folder, f"{where}: rendering", build.cores,
                                    fn_kwargs={"tokenizer": build.tokenizer})
        rendering = set(_preprocess.where(rendered, _preprocess.FAILURE, ""))
        failed = [i for i in range(len(rendered)) if i not in rendering]
        if not failed:
            raise
        what = "pairs" if paired else "answers"
        raise ValueError(f"{what} that do not render through the chat template or the tokenizer: {where} rows "
                         f"{_preprocess.rows_text(_preprocess.named(rendered, failed))} "
                         f"({rendered[failed[0]][_preprocess.FAILURE]})") from error
    finally:
        module.global_then_local_main_first = ordered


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


def _cut_answers(batch: dict, max_length: int) -> dict:
    """KTO's answers, none longer than max_length, and the facts of the checks, counted with the answer cut to what
    max_length leaves after its own prompt. KTO reads an answer after another prompt too, which leaves it another
    room: the collator cuts each sequence."""
    from meepsquared import _preprocess

    out = {name: [] for name in (COMPLETION_IDS, _preprocess.LENGTH, _preprocess.EMPTY, _preprocess.LONGER,
                                 _preprocess.NO_ANSWER)}
    for prompt, answer in zip(batch[PROMPT_IDS], batch[COMPLETION_IDS]):
        room = max(max_length - len(prompt), 0)
        out[COMPLETION_IDS].append(answer[:max_length])
        out[_preprocess.LENGTH].append(len(prompt) + min(len(answer), room))
        out[_preprocess.EMPTY].append(not prompt)
        out[_preprocess.LONGER].append(len(answer) > room)
        out[_preprocess.NO_ANSWER].append(not answer[:room])
    return out


def facts(build, dataset, where: str) -> tuple:
    """(the tokenized pairs or answers cut to max_length, without those that teach nothing, the facts of the
    checks)."""
    from meepsquared import _preprocess as p

    if COMPLETION_IDS in dataset.column_names:
        return _facts_of_answers(build, dataset, where)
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


def _facts_of_answers(build, dataset, where: str) -> tuple:
    """facts, of KTO's answers."""
    from meepsquared import _preprocess as p

    counted = p._map(dataset, _cut_answers, build.folder, f"{where}: answers and lengths", build.cores,
                     fn_kwargs={"max_length": build.max_length})
    empty, longer, none = (p.where(counted, name) for name in (p.EMPTY, p.LONGER, p.NO_ANSWER))
    if empty:
        raise ValueError(f"answers without a prompt: {where} rows {p.rows_text(p.named(counted, empty))}; KTO takes "
                         "a 'prompt' column, or pairs whose two answers start with the same prompt")
    if len(none) == len(counted):
        raise ValueError(f"{where}: no prompt leaves its answer a token within {build.max_length} tokens")
    found = {"rows": len(counted), "longer": p.named(counted, longer), "answers_cut": p.named(counted, longer),
             "no_answer": p.named(counted, none)}
    if none:
        counted = counted.select(sorted(set(range(len(counted))) - set(none)))
    return counted.remove_columns([p.EMPTY, p.LONGER, p.NO_ANSWER]), found


def text_hashes(batch: dict, tokenizer) -> dict:
    """Per pair or answer: a 16-byte hash of its prompt and its answers, decoded and normalized, for the overlap
    check."""
    from meepsquared import _data_checks, _preprocess

    parts = [tokenizer.batch_decode(batch[name]) for name in (*IDS, COMPLETION_IDS) if name in batch]
    texts = ("\n".join(_data_checks.normalized(part) for part in row) for row in zip(*parts))
    return {_preprocess.HASH: [hashlib.blake2b(text.encode(), digest_size=16).digest() for text in texts]}


def checks_text(found: dict, max_length: int) -> str:
    """What the checks found, for the plan's line."""
    if "same_answers" not in found:
        return (f"{found['rows']:,} answers render; {found['longer']['count']:,} cut at {max_length} tokens; "
                f"{found['no_answer']['count']:,} whose prompt leaves them no token, left out")
    return (f"{found['rows']:,} pairs render; {found['longer']['count']:,} with an answer cut at {max_length} tokens; "
            f"{found['no_answer']['count']:,} whose prompt leaves an answer no token and "
            f"{found['same_answers']['count']:,} with two answers alike, left out")
