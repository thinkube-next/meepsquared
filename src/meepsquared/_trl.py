# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""TRL's SFTTrainer, DPOTrainer and GRPOTrainer, made to train a meepsquared model as meepsquared prepared it.

For a model from meepsquared's from_pretrained, the trainer takes these settings
from the model unless its config gives them:

- padding_free (SFT, DPO): the examples of a micro-batch laid end to end as one
  sequence, with position ids that restart at each example, so no compute
  goes to padding. from_pretrained decides whether the model can train that
  way (models.padding_free_ok).
- activation_checkpointing (Transformers' older name for it, gradient_checkpointing,
  is kept equal): as get_peft_model's use_gradient_checkpointing set it.
  With some layers checkpointed (a number, a fraction, "selective", or "auto",
  which measures, once the trainer has tokenized the data, what a micro-batch
  of the data's longest examples needs; see measured_shape), meepsquared sets the layers
  and the Trainer is told activation_checkpointing=False, as it would otherwise
  checkpoint every layer again in train(). Where a layer may be recomputed
  selectively, Liger's rotary embedding is left off: its kernel rotates q and
  k in place, over the projection outputs such a layer keeps.
- use_liger_kernel: as from_pretrained's liger set it. The trainer applies
  Liger's patches, and skips the metrics it would compute from the logits
  that Liger's fused loss never builds. For GRPO, TRL 0.29 computes the
  GRPO loss with Liger's chunked loss; TRL 1.x applies Liger's model kernels
  without a fused loss. With LoRA on parameters (target_parameters, for the
  experts of a mixture of experts) or fused_lora, Liger's SwiGLU is left off:
  it would replace the forward of the module PEFT has wrapped, or the fused
  MLP forward.

One process training a model on one GPU uses that GPU only, never
nn.DataParallel, whatever the number of GPUs it sees.
With several processes (DDP), ddp_find_unused_parameters is False unless given.
Under FSDP, bf16 is False unless given (Accelerate would turn the BF16 weights
to FP32), and bitsandbytes' optimizers are refused (see _fsdp_settings).
A model spread over several GPUs gets its parts' devices again after the
trainer is built, which may have replaced the model's forward (see meepsquared._split).

After the trainer is built, a model with fused_lora gets its fused kernels
again, in place of the SwiGLU MLP forward that Liger set, and a model with
compile_layers gets each decoder layer compiled (see meepsquared._compile).

TRL 1.x refuses padding_free with a max_length and no packing, before its own
data preparation would cut the examples to that length. When padding-free is
on, whether meepsquared turned it on or the config gave it, the trainer is built
without max_length, and the examples are cut to it as they reach the data
collator, keeping their start, as TRL 0.29 cuts them while preparing the
dataset.

TRL refuses padding_free on data with images, whose collator only pads. A model
that trains padding-free trains so on images too: the trainer is built padded,
and its collator's batches are then laid end to end (see
meepsquared._vision.EndToEnd). A data collator of the caller's own is left as it
is, and its batches padded.

TRL's DPOTrainer has no padding-free batches: it is built with padding_free
off, and the model computes its padded batches as one row without the padding
(see meepsquared._preference), with images too (see meepsquared._vision).
"""

import functools
import inspect
import os

from meepsquared import _checkpointing, _full, _preference

_GIVEN = "_meepsquared_given"
# Padded batches of a model with compiled layers are padded to a multiple of this
COMPILED_PAD_MULTIPLE = 128
# Transformers' name for the setting its Trainer reads in train(), and the older name, which TRL reads
_CHECKPOINTING_NAMES = {"activation_checkpointing": "gradient_checkpointing",
                        "activation_checkpointing_kwargs": "gradient_checkpointing_kwargs"}


def _set_checkpointing(args, on: bool, kwargs=None) -> None:
    """Whether the Trainer checkpoints every layer in train(), under both names: Transformers makes them equal only
    when the config is built. `kwargs`, when given, are the checkpoint function's."""
    args.activation_checkpointing = args.gradient_checkpointing = on
    if kwargs is not None:
        args.activation_checkpointing_kwargs = args.gradient_checkpointing_kwargs = kwargs


def _cut(example: dict, max_length: int) -> dict:
    """Every per-token field of a tokenized example cut to its first max_length tokens."""
    length = len(example["input_ids"])
    if length <= max_length:
        return example
    return {key: value[:max_length]
            if not isinstance(value, (str, bytes, dict)) and hasattr(value, "__len__") and len(value) == length
            else value
            for key, value in example.items()}


def _cut_batch(batch: dict, max_length: int) -> dict:
    """_cut over a batch of tokenized examples (columns of values), as a batched datasets.map takes it."""
    names = list(batch.keys())
    rows = [_cut(dict(zip(names, values)), max_length) for values in zip(*(batch[name] for name in names))]
    return {name: [row[name] for row in rows] for name in names}


ROPE_KEPT ="liger_kernel_config keeps Liger's rotary embedding, which writes over the outputs a selective layer keeps"


def _rope_off_for_selective(args, given) -> None:
    """Liger's rotary embedding off, as a layer is recomputed selectively; refused when the config keeps it on.

    Its kernel rotates q and k in place, over the projection outputs a
    selectively recomputed layer keeps (see meepsquared._selective). Liger patches
    the model's module, not one layer, so it is off for every layer.
    """
    if not args.use_liger_kernel:
        return
    if "liger_kernel_config" in given:
        if (args.liger_kernel_config or {}).get("rope") is not False:
            raise ValueError("selective recomputation keeps the attention projections' outputs, which "
                             "Liger's rotary embedding writes over; give liger_kernel_config "
                             "{'rope': False}, or a checkpointing setting without it")
        return
    args.liger_kernel_config = {**(args.liger_kernel_config or {}), "rope": False}


def example_lengths(dataset) -> list:
    """The token count of every example of a tokenized dataset, read from the lengths of its input_ids lists in
    the Arrow table, without materializing the ids."""
    import pyarrow.compute as pc

    if "input_ids" not in dataset.column_names:
        raise ValueError("the trainer's dataset has no input_ids column; auto mode reads the examples' lengths "
                         "from the tokenized dataset, or takes the checkpointed layers as a number")
    return pc.list_value_length(dataset.data.column("input_ids")).to_pylist()


def measured_shape(trainer, kind: str, max_length: int, lengths=None) -> tuple:
    """(shape, text): the batch auto mode measures for a trainer of the caller's own, and its name for the line
    printed.

    The trainer orders its batches by its own sampler, which meepsquared does not
    set and does not predict; so the batch is the bound any order can reach, a
    micro-batch of the data's longest examples (see
    meepsquared._checkpointing.longest_examples). A TrainingJob lays out the
    batches itself and measures the largest it trains (see meepsquared._batches).
    An SFT trainer has tokenized its dataset (TRL 0.29 and 1.x both do so in
    __init__), so the lengths are read from it; TRL 0.29 has cut the examples
    to max_length there, TRL 1.x leaves them to the collator (CutToLength), so
    the lengths are cut here. A streamed dataset gives no lengths, and GRPO's
    sequences are prompts plus generated completions: both are measured at
    their bound, the micro-batch by max_length. `lengths` are given for data
    with images, which TRL tokenizes as it trains (see meepsquared._vision).
    """
    from datasets import Dataset

    args = trainer.args
    micro = args.per_device_train_batch_size
    if kind == "sft" and isinstance(trainer.train_dataset, Dataset):
        if lengths is None:
            lengths = example_lengths(trainer.train_dataset)
        shape = _checkpointing.longest_examples(lengths, micro, max_length,
                                                bool(args.padding_free), args.pad_to_multiple_of)
        count = len(shape.lengths) if shape.lengths is not None else shape.rows
        return shape, (f"the data's {count} longest examples, {shape.text()}: the bound, as the trainer orders its "
                       "batches itself")
    if kind == "kto" and isinstance(trainer.train_dataset, Dataset):
        flat = _preference.lengths(trainer.train_dataset, max_length)
        shape = _checkpointing.longest_examples(flat, micro, max_length, bool(args.padding_free),
                                                None if args.padding_free else args.pad_to_multiple_of)
        return shape, (f"the data's {min(micro, len(flat))} longest answers with their prompts, {shape.text()}: the "
                       "bound, as the trainer orders its batches itself")
    if kind in _preference.PAIRED and isinstance(trainer.train_dataset, Dataset):
        flat = lengths if lengths is not None else _preference.lengths(trainer.train_dataset, max_length)
        # Computed without the padding, a batch's own padding to a multiple counts for nothing
        shape = _preference.longest_pairs(flat, micro, bool(args.padding_free),
                                          None if args.padding_free else args.pad_to_multiple_of)
        return shape, (f"the data's {min(micro, len(flat) // 2)} longest pairs, {shape.text()}: the bound, as the "
                       "trainer orders its batches itself")
    if kind in _preference.PAIRED:
        shape = _checkpointing.Shape(2 * micro, max_length)
        return shape, f"{shape.text()}, the bound: a streamed dataset has no lengths ahead"
    why = "GRPO generates its completions as it trains" if kind == "grpo" else "a streamed dataset has no lengths ahead"
    shape = _checkpointing.Shape(micro, max_length)
    return shape, f"{shape.text()}, the bound: {why}"


class CutToLength:
    """A data collator that cuts each example to max_length before collating."""

    def __init__(self, collator, max_length: int):
        self.collator, self.max_length = collator, max_length

    def __call__(self, examples):
        return self.collator([_cut(example, self.max_length) for example in examples])


# bitsandbytes' optimizers, which update plain tensors, not FSDP2's sharded ones
_BNB_OPTIMIZERS = {"adamw_8bit", "adamw_bnb_8bit", "paged_adamw_8bit", "paged_adamw_32bit", "paged_adamw",
                   "adam_8bit", "paged_lion_8bit", "lion_8bit", "paged_lion_32bit", "ademamix_8bit",
                   "paged_ademamix_8bit", "paged_ademamix_32bit", "rmsprop_bnb_8bit", "rmsprop_bnb"}


def _fsdp_settings(args, given) -> None:
    """A meepsquared model under FSDP: its BF16 weights stay BF16, and the optimizer can update shards."""
    optim = str(getattr(args.optim, "value", args.optim))
    if optim in _BNB_OPTIMIZERS:
        raise ValueError(f"optim={optim!r}: bitsandbytes' optimizers cannot update FSDP2's sharded parameters; "
                         "use optim='adamw_torch_fused' (LoRA's optimizer state is small)")
    if "bf16" not in given:
        # With mixed precision on, Accelerate turns every BF16 parameter to FP32
        # before sharding: twice the memory, and twice the weights the GPUs send
        # each other at every layer. The model is loaded in BF16 already.
        args.bf16 = False
    elif args.bf16:
        raise ValueError("bf16=True with FSDP: Accelerate then turns the model's BF16 weights to FP32 before "
                         "sharding, doubling their memory and the traffic between the GPUs; leave bf16 unset, "
                         "the model is loaded in BF16")


def _with_images(bound, info, kind: str) -> bool:
    """Whether the trainer's data holds images; refused where meepsquared does not train on them."""
    from datasets import Dataset

    from meepsquared import _vision

    data = bound.arguments.get("train_dataset")
    columns = getattr(data, "column_names", None)
    if not isinstance(columns, list) or _vision.image_column(columns) is None:
        if data is not None and _vision.trains(bound.arguments["model"]):
            raise ValueError("finetune_vision_layers=True: the training data has no column of images ('images' or "
                             "'image'), so the vision layers would learn nothing")
        return False
    if not info.get("vision"):
        raise ValueError("the training data has images, and the model was loaded without its vision tower; load it "
                         "with MeepVisionModel.from_pretrained")
    if kind not in _vision.TASKS:
        raise NotImplementedError("meepsquared trains on images with SFTTrainer and DPOTrainer, not "
                                  f"{kind.upper()}Trainer")
    if not isinstance(data, Dataset):
        raise ValueError(f"data with images is a datasets.Dataset, whose examples are measured before the training, "
                         f"not {type(data).__name__}")
    return True


def _check_end_to_end(info, args, bound) -> None:
    """Refuse padding_free=True on data with images where the batches cannot be laid end to end."""
    if not info["padding_free"]:
        raise ValueError("padding_free=True, and this model cannot train padding-free: "
                         f"{info.get('padding_free_reason')}")
    if bound.arguments.get("data_collator") is not None:
        raise ValueError("padding_free=True on data with images takes no data_collator: meepsquared lays the "
                         "batches of TRL's collator end to end")
    if args.packing:
        raise ValueError("packing=True: TRL does not pack examples with images into rows ahead; padding_free=True "
                         "lays each batch's examples end to end, leave packing out")


def _image_lengths(trainer, kind: str, longest: int) -> tuple:
    """(lengths, image tokens) of the training data's examples (see _vision.example_tokens), once every example,
    evaluation too, is found to fit."""
    from datasets import Dataset

    from meepsquared import _vision

    pairs = kind in _preference.PAIRED

    def checked(data, name: str) -> tuple:
        if {_vision.TOKENS, _vision.IMAGE_TOKENS} <= set(data.column_names):
            # A TrainingJob's data, counted as it was preprocessed
            lengths = _preference.lengths(data, None) if pairs else list(data[_vision.TOKENS])
            image_tokens = list(data[_vision.IMAGE_TOKENS])
        else:
            # Of DPO's pairs, TRL renders the processor's own chat template
            lengths, image_tokens = _vision.example_tokens(data, trainer.processing_class,
                                                           None if pairs else trainer.chat_template)
        _vision.check_lengths(lengths, longest, name, pairs=pairs)
        return lengths, image_tokens

    evaluation = trainer.eval_dataset
    sets = evaluation if isinstance(evaluation, dict) else {"evaluation data": evaluation}
    for name, data in sets.items():
        if isinstance(data, Dataset) and _vision.image_column(data.column_names) is not None:
            checked(data, name)
    return checked(trainer.train_dataset, "training data")


def _patch(trainer_cls, config_cls, kind: str, trl_1: bool) -> None:
    if getattr(trainer_cls.__init__, "_meepsquared", False):
        return

    config_init = config_cls.__init__

    # The settings of the batches meepsquared packs or pads itself, where TRL's config has no field for them
    added = {name: default for name, default in (("padding_free", False), ("pad_to_multiple_of", None))
             if kind in _preference.TASKS and name not in config_cls.__dataclass_fields__}

    @functools.wraps(config_init)
    def config_init_recording(self, *args, **kwargs):
        config_init(self, *args, **{name: value for name, value in kwargs.items() if name not in added})
        for name, default in added.items():
            object.__setattr__(self, name, kwargs.get(name, default))
        # A setting given under either of its names is recorded under the older one
        object.__setattr__(self, _GIVEN, {_CHECKPOINTING_NAMES.get(name, name) for name in kwargs})

    config_cls.__init__ = config_init_recording

    trainer_init = trainer_cls.__init__
    signature = inspect.signature(trainer_init)

    @functools.wraps(trainer_init)
    def trainer_init_from_model(*call_args, **call_kwargs):
        bound = signature.bind(*call_args, **call_kwargs)
        model, args = bound.arguments.get("model"), bound.arguments.get("args")
        info = getattr(model, "_meepsquared", None)
        cut_to, images, longest, end_to_end, packed = None, False, None, False, False
        full = _full.is_full(model)
        if info is not None:
            if args is None:
                name = str(model.config._name_or_path).rstrip("/").split("/")[-1]
                args = bound.arguments["args"] = config_cls(output_dir=f"{name}-{kind.upper()}")
            if full:
                _full.check_trainer(kind, args, info)
                if kind in _preference.REFERENCED:
                    if bound.arguments.get("ref_model") is not None:
                        raise ValueError("ref_model: with full fine-tuning the reference is the model as it starts, "
                                         "which scores the answers before the first step; leave ref_model out")
                    args.precompute_ref_log_probs = True
            given = getattr(args, _GIVEN, set())
            images = _with_images(bound, info, kind)
            if images:
                # An example with images is never cut (see meepsquared._vision): its length is checked instead
                longest = args.max_length if "max_length" in given else None
                longest = model.max_seq_length if longest is None else longest
                args.max_length = None
            if kind in _preference.TASKS:
                _preference.check_model(info, args, kind.upper())
                own_collator = images and bound.arguments.get("data_collator") is not None
                packed = args.padding_free if "padding_free" in given else info["padding_free"] and not own_collator
                if packed and own_collator:
                    raise ValueError("padding_free=True on data with images takes no data_collator: meepsquared adds "
                                     "the images' positions to the batches of TRL's collator")
                if packed and not info["padding_free"]:
                    raise ValueError("padding_free=True, and this model cannot train padding-free: "
                                     f"{info.get('padding_free_reason')}")
                args.padding_free = packed
            if kind == "sft" and "padding_free" not in given:
                own_collator = images and bound.arguments.get("data_collator") is not None
                args.padding_free = info["padding_free"] and not own_collator
            end_to_end = images and kind == "sft" and args.padding_free
            if end_to_end:
                _check_end_to_end(info, args, bound)
            if (kind == "sft" and trl_1 and args.padding_free and not args.packing
                    and args.max_length is not None):
                # Set by meepsquared or given in the config alike: TRL 1.x refuses the pair
                cut_to, args.max_length = args.max_length, None
            if (kind != "grpo" and getattr(model, "_meepsquared_compile_layers", False)
                    and not args.padding_free and "pad_to_multiple_of" not in given):
                # Compiled layers recompile for each new sequence length, and Dynamo
                # stops compiling after 8; padded to a multiple of 128, lengths up to
                # 1024 take at most 8 values
                args.pad_to_multiple_of = COMPILED_PAD_MULTIPLE
            if (kind != "grpo" and next(model.parameters()).device.type == "mps" and not args.padding_free
                    and "pad_to_multiple_of" not in given):
                # Apple's GPU builds and keeps a Metal graph for each new shape: a padded batch of each length adds
                # graphs that are never freed, and the process grew from 6 to 15 GB over 18 steps of
                # Qwen3-0.6B on no_robots; padded to a multiple of 128, lengths up to 1024 take at most 8 values
                args.pad_to_multiple_of = COMPILED_PAD_MULTIPLE
            if "use_liger_kernel" not in given:
                args.use_liger_kernel = info["liger"]
            if (args.use_liger_kernel and "liger_kernel_config" not in given
                    and getattr(model, "_meepsquared_compile_layers", False)):
                # Inductor fuses a layer's element-wise operations itself, and Dynamo
                # cannot trace Liger's autograd functions; Liger keeps the fused loss,
                # which runs outside the layers
                args.liger_kernel_config = {**(args.liger_kernel_config or {}), "rms_norm": False, "rope": False,
                                            "swiglu": False, "geglu": False, "layer_norm": False}
            elif (args.use_liger_kernel and "liger_kernel_config" not in given
                    and (getattr(model, "_meepsquared_parameter_targets", False)
                         or getattr(model, "_meepsquared_fused_lora", False))):
                # Liger's SwiGLU, and its GeGLU for Gemma, replace the forward of the
                # MLP module. LoRA on parameters (the experts of a mixture of experts)
                # wraps that module, and Liger's forward would run on PEFT's wrapper;
                # fused_lora gives the MLP its own fused forward, which Liger's would
                # replace when the Trainer applies Liger in train() (Transformers 5.20)
                args.liger_kernel_config = {**(args.liger_kernel_config or {}), "swiglu": False, "geglu": False}
            if kind == "orpo":
                # The batches go to _preference.fused_forward, which reads more than the model's own inputs
                args.remove_unused_columns = False
                if args.use_liger_kernel:
                    if (args.liger_kernel_config or {}).get("fused_linear_cross_entropy"):
                        raise ValueError("liger_kernel_config fused_linear_cross_entropy=True: Liger's fused loss "
                                         "replaces the model's forward, and ORPO's figures come from TRL's fused LM "
                                         "head; leave it out")
                    args.liger_kernel_config = {**(args.liger_kernel_config or {}),
                                                "fused_linear_cross_entropy": False}
            if _checkpointing.selective_possible(model):
                _rope_off_for_selective(args, given)
            if getattr(args, "fsdp", None):
                _fsdp_settings(args, given)
            if int(os.environ.get("WORLD_SIZE", 1)) == 1 and not info.get("split") and getattr(args, "_n_gpu", 1) > 1:
                # One process, the model on one GPU, several GPUs visible: the Trainer
                # would wrap the model in nn.DataParallel, which TRL refuses
                args._n_gpu = 1
            if int(os.environ.get("WORLD_SIZE", 1)) > 1 and "ddp_find_unused_parameters" not in given:
                # Under DDP every adapter takes part in every step; looking for unused
                # parameters only costs a pass over the graph, and fails with
                # gradient checkpointing
                args.ddp_find_unused_parameters = False
            checkpointing = getattr(model, "_meepsquared_gradient_checkpointing", None)
            if checkpointing is True or checkpointing is False or checkpointing is None:
                if checkpointing is not None and "gradient_checkpointing" not in given:
                    default = checkpointing and "gradient_checkpointing_kwargs" not in given
                    _set_checkpointing(args, checkpointing, {"use_reentrant": False} if default else None)
                elif checkpointing and not args.gradient_checkpointing:
                    # The config turns off what get_peft_model turned on
                    model.gradient_checkpointing_disable()
            else:
                # Some layers checkpointed: meepsquared sets them, and the Trainer, which
                # would turn checkpointing on for every layer in train(), is told none
                if given & {"gradient_checkpointing", "gradient_checkpointing_kwargs"}:
                    raise ValueError(f"use_gradient_checkpointing={checkpointing!r} sets the checkpointed layers "
                                     "itself; leave gradient_checkpointing out of the config")
                _set_checkpointing(args, False)
                if checkpointing in _checkpointing.AUTO and (getattr(args, "fsdp", None) or info.get("split")):
                    raise ValueError("use_gradient_checkpointing='auto' measures one GPU's memory; under FSDP or "
                                     "with a model spread over GPUs, give True, False or a number of layers")
        if end_to_end or packed:
            args.padding_free = False
        try:
            trainer_init(*bound.args, **bound.kwargs)
        finally:
            if end_to_end or packed:
                args.padding_free = True
            if cut_to is not None:
                args.max_length = cut_to
        trainer = bound.arguments["self"]
        if full:
            _full.install(trainer)
        if info is not None and kind in _preference.TASKS:
            base = trainer.model.get_base_model() if hasattr(trainer.model, "get_base_model") else trainer.model
            if kind in _preference.REFERENCED:
                _preference.drop_new_reference(trainer.model)
            else:
                _preference.add_fused_head(base)
            if packed:
                _preference.pack(base)
            if images:
                from meepsquared import _vision

                _vision.read_once(base)
                if packed and _vision.family(model).rope_positions:
                    trainer.data_collator = _vision.WithRopePositions(trainer.data_collator, model)
            if kind == "kto" and trainer.calculate_KL and bound.arguments.get("data_collator") is None:
                trainer.data_collator = _preference.WithMismatched(trainer.data_collator)
        if cut_to is not None:
            trainer.data_collator = CutToLength(trainer.data_collator, cut_to)
        if end_to_end:
            from meepsquared import _vision

            # The padding to a multiple is of the whole row, after the examples are laid end to end
            trainer.data_collator.pad_to_multiple_of = None
            trainer.data_collator = _vision.EndToEnd(trainer.data_collator, model,
                                                     trainer.processing_class.tokenizer.pad_token_id,
                                                     args.pad_to_multiple_of)
        lengths = image_tokens = None
        if images:
            from meepsquared import _vision

            lengths, image_tokens = _image_lengths(trainer, kind, longest)
            if not _vision.trains(model):
                image_tokens = None
            elif int(os.environ.get("WORLD_SIZE", 1)) > 1 and not all(image_tokens):
                raise ValueError("finetune_vision_layers=True with several processes: every example needs an image, "
                                 "as DDP waits for the vision layers' gradients at every step; "
                                 f"{sum(not held for held in image_tokens)} examples have none")
        if info is not None and info.get("split"):
            from meepsquared import _split

            base = trainer.model.get_base_model() if hasattr(trainer.model, "get_base_model") else trainer.model
            _split.apply(base)
            _split.count_on_output_device(trainer, base._meepsquared_output_device)
        if info is not None and getattr(model, "_meepsquared_fused_lora", False):
            from meepsquared import _fused

            _fused.apply(trainer.model)
        if info is not None and getattr(model, "_meepsquared_gradient_checkpointing", None) in _checkpointing.AUTO:
            # Measured once the trainer has tokenized the data, on a micro-batch of its
            # longest examples, with the kernels that train (the fused LoRA kernels put back above)
            # and before the layers are compiled
            # Liger is applied in train(), so its rotary embedding is decided here, by the
            # layout chosen: off only when a layer is selective. A config that keeps it on
            # leaves selective recomputation out of the choice
            rope_kept = (args.use_liger_kernel and "liger_kernel_config" in given
                         and (args.liger_kernel_config or {}).get("rope") is not False)
            cut_at = (args.max_length if kind in _preference.TASKS and args.max_length is not None
                      else model.max_seq_length)
            shape, batch = measured_shape(trainer, kind, longest if images else cut_at,
                                          lengths)
            layout = _checkpointing.resolve_auto(
                model, shape, compiled=getattr(model, "_meepsquared_compile_layers", False),
                refused=ROPE_KEPT if rope_kept else None, batch=batch,
                image_tokens=image_tokens and _vision.most_image_tokens(
                    _vision.tower_tokens(trainer.processing_class, image_tokens), args.per_device_train_batch_size))
            model._meepsquared_checkpointed_layers = layout
            if layout.selective:
                _rope_off_for_selective(args, given)
        if info is not None and getattr(model, "_meepsquared_compile_layers", False):
            from meepsquared import _compile

            _compile.apply(trainer.model, passes=2 if kind in _preference.REFERENCED else 1)
        if full and kind in _preference.REFERENCED:
            trainer._meepsquared_scored = False

    trainer_init_from_model._meepsquared = True
    trainer_cls.__init__ = trainer_init_from_model


def patch_trainers() -> None:
    """SFTTrainer now, the others once TRL imports them: GRPOTrainer's module imports bitsandbytes,
    which initializes CUDA (meepsquared._imports)."""
    import trl

    from meepsquared import _imports

    trl_1 = int(trl.__version__.split(".")[0]) >= 1
    _patch(trl.SFTTrainer, trl.SFTConfig, "sft", trl_1)

    def patch_grpo(module) -> None:
        from trl.trainer.grpo_config import GRPOConfig

        _patch(module.GRPOTrainer, GRPOConfig, "grpo", trl_1)
        keep_layout(module)

    def patch_dpo(module) -> None:
        _patch(module.DPOTrainer, module.DPOConfig, "dpo", trl_1)
        module.DPOTrainer._prepare_dataset = _preference.skip_tokenized(module.DPOTrainer._prepare_dataset)
        score_first(module, module.DPOTrainer, "dpo")
        keep_layout(module, reference=True)

    def patch_kto(module) -> None:
        trainer_cls = module.KTOTrainer
        _patch(trainer_cls, module.KTOConfig, "kto", trl_1)
        trainer_cls._prepare_dataset = _preference.skip_tokenized(trainer_cls._prepare_dataset, _preference.ANSWER_IDS)
        trainer_cls._compute_kl_logps = _preference.mismatched_as_training(trainer_cls._compute_kl_logps)
        score_first(module, trainer_cls, "kto")
        keep_layout(module, reference=True)

    def patch_orpo(module) -> None:
        trainer_cls = module.ORPOTrainer
        trainer_cls.__init__ = _preference.takes_tokenized(trainer_cls.__init__)
        _patch(trainer_cls, module.ORPOConfig, "orpo", trl_1)
        trainer_cls.concatenated_forward = _preference.fused_forward(trainer_cls.concatenated_forward)

    def score_first(module, trainer_cls, task: str) -> None:
        module.hash_module = _preference.no_hash(module.hash_module)
        trainer_cls._precompute_ref_logps = _preference.scores_later(trainer_cls._precompute_ref_logps, task)
        trainer_cls.train = _preference.scored_first(trainer_cls.train, task)
        trainer_cls.evaluate = _preference.scored_first(trainer_cls.evaluate, task)

    def keep_layout(module, reference: bool = False) -> None:
        module.disable_gradient_checkpointing = _preference.layout_kept(module.disable_gradient_checkpointing,
                                                                        reference)

    _imports.when_imported("trl.trainer.dpo_trainer", patch_dpo)
    _imports.when_imported("trl.trainer.kto_trainer", patch_kto)
    _imports.when_imported("trl.experimental.orpo.orpo_trainer", patch_orpo)
    _imports.when_imported("trl.trainer.grpo_trainer", patch_grpo)
