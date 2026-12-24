# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Training on images: LoRA on the language model, which reads the vision tower's features, and, when asked, on the
tower's own blocks.

A frozen tower runs without gradients. Transformers'
enable_input_require_grads, which gradient checkpointing needs, also makes the
tower's own input require gradients, so a frozen tower would keep its
activations and run a backward pass that updates nothing; prepare() keeps it
out of the graph.

A tower that trains keeps its activations until the backward pass reaches it,
which is after the language model's: both are held at the end of the forward
pass. Its blocks are measured as the language model's layers are, on the
images of the micro-batch with the most image tokens, and the two layouts are
chosen together (see meepsquared._checkpointing.choose_with_tower).

An image is one placeholder in the rendered conversation, and as many tokens
as the processor gives it in the sequence the model reads. The language
model's activations follow from that sequence's length alone, so a batch of
images is measured as a padded batch of its length in tokens (see
meepsquared._checkpointing). example_lengths reads it from each image's size,
without decoding the image.

A sequence cannot be cut inside an image, and cutting after one may drop the
answer, so an example longer than the model's max_seq_length is refused.

A padding-free batch lays the examples end to end in one row, as TRL's collator
of text does; TRL's collator of images only pads, so EndToEnd takes the padding
out of its batches. Each token then has two kinds of positions: its place in
its example, which restarts at each example and gives the attention and the
linear-attention layers their boundaries, and, for Qwen, the three that its rotary
embedding reads (time, height and width), which stand still or jump over an
image. The collator computes the second from the padded batch and hands them
over as ROPE_POSITIONS; prepare() joins the two as the model reads them.

The families differ in where their tower is, in the names of its layers, in
what its processor writes around an image and in what the tower reads (see
Family). Gemma 4's rotary embedding reads the place in the example alone, so
its padding-free batches carry no ROPE_POSITIONS. Its processor pads every
image to the same number of patches, so its tower costs as much for a small
image as for a large one (see tower_tokens).

DPO's batches hold each prompt twice, before its chosen answer and before its
rejected one, and TRL gives the model the prompt's images twice too. The tower
reads them once (see read_once), so an example's images count once in the
tower's measurements. Without padding, the two answers of each pair are laid
end to end in the model's forward (meepsquared._preference.pack), and the
collator hands over the rotary positions of the padded batch
(WithRopePositions).

A TrainingJob counts the tokens once, as it preprocesses the data, and keeps
them beside each row (TOKENS, IMAGE_TOKENS); the images themselves are read as
the training uses them. Its timed steps run on the job's own micro-batches (see
Batch).
"""

import dataclasses
import functools
import hashlib
import heapq
import io
import json
from collections.abc import Callable

import torch

IMAGE_COLUMNS = ("image", "images")
# The tasks that train on images
TASKS = ("sft", "dpo")
# What a preprocessing keeps beside each row: its tokens as the model reads it, and those of each of its images
TOKENS, IMAGE_TOKENS = "_meepsquared_tokens", "_meepsquared_image_tokens"
_BATCH = 1000
# The rotary embedding's positions of a padding-free batch, (3, 1, tokens), or of a padded one, (3, rows, length)
ROPE_POSITIONS = "rope_position_ids"
# What tells the language model's layers where the examples of a padding-free batch start
BOUNDARIES = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx")


def _strips(config, image_tokens, device, dtype) -> dict:
    """Qwen's images: their patches one after the other, and each image's grid."""
    merge = config.spatial_merge_size
    values = config.in_channels * config.temporal_patch_size * config.patch_size**2
    grid = torch.tensor([[1, merge, merge * n] for n in image_tokens], device=device)
    return {"hidden_states": torch.zeros(sum(image_tokens) * merge**2, values, dtype=dtype, device=device),
            "grid_thw": grid}


def _padded_strips(config, image_tokens, device, dtype) -> dict:
    """Gemma 4's images: a row of patches each, padded to the longest, and each patch's place (x, y), -1 for padding."""
    side = config.pooling_kernel_size
    longest = max(image_tokens) * side**2
    places = torch.full((len(image_tokens), longest, 2), -1, device=device)
    for row, n in zip(places, image_tokens):
        row[:n * side**2] = torch.cartesian_prod(torch.arange(side), torch.arange(n * side)).flip(1)
    return {"pixel_values": torch.zeros(len(image_tokens), longest, 3 * config.patch_size**2, dtype=dtype,
                                        device=device), "pixel_position_ids": places}


@dataclasses.dataclass(frozen=True)
class Family:
    """Where a model type keeps its vision tower, and what the tower reads. The names are within the model that holds
    the tower and the language model."""

    tower: str
    # The tower's blocks, within it
    blocks: str
    # The linear layers of a block that LoRA trains, by the end of their names
    attention: tuple
    mlp: tuple
    # What stays in 16 bits when the language model is held in 4: the tower, and what joins it to the language model
    in_16_bits: tuple
    # Whether the rotary embedding reads positions of its own over an image (see ROPE_POSITIONS)
    rope_positions: bool
    # (tower's config, tokens of each image, device, dtype) -> blank images as the tower's forward takes them
    inputs: Callable


# The model types whose processor, positions and weight names are tested; their processors expand one placeholder per
# image
FAMILIES = {
    "qwen3_5": Family("visual", "blocks", (".attn.qkv", ".attn.proj"), (".mlp.linear_fc1", ".mlp.linear_fc2"),
                      ("visual",), True, _strips),
    "gemma4": Family("vision_tower", "encoder.layers",
                     tuple(f".self_attn.{name}_proj.linear" for name in "qkvo"),
                     tuple(f".mlp.{name}_proj.linear" for name in ("gate", "up", "down")),
                     ("vision_tower", "embed_vision"), False, _padded_strips),
}


def check_family(config) -> None:
    if config.model_type not in FAMILIES:
        raise NotImplementedError(f"meepsquared trains on images with the model types {', '.join(FAMILIES)}, "
                                  f"not {config.model_type!r}")
    if getattr(config.get_text_config(), "use_bidirectional_attention", None):
        raise NotImplementedError("meepsquared does not train this model on images: its image tokens attend to the "
                                  "ones after them (use_bidirectional_attention), which its attention kernels do not "
                                  "compute")


def _holder(model):
    """The model that holds the vision tower and the language model, of a PEFT model or not."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(base, "base_model", None)


def family(model):
    """The Family of a model, None for a model type without one."""
    return FAMILIES.get(getattr(getattr(_holder(model), "config", None), "model_type", None))


def modules_in_16_bits(config) -> list:
    """The names of the modules that stay in 16 bits when a model with its vision tower is loaded in 4."""
    return [f"model.{name}" for name in FAMILIES[config.model_type].in_16_bits]


def outside_4_bits(model) -> set:
    """The modules that modules_in_16_bits names, and every module in them."""
    holder = _holder(model)
    return {module for name in family(model).in_16_bits for module in getattr(holder, name).modules()}


def image_column(columns):
    """The column that holds a dataset's images, as TRL names it, or None."""
    return next((name for name in IMAGE_COLUMNS if name in (columns or ())), None)


def tower(model):
    """The vision tower of a model loaded with one, a PEFT model or not; None without."""
    of = family(model)
    return None if of is None else getattr(_holder(model), of.tower, None)


def blocks(model) -> list:
    """The tower's checkpointable blocks, in order; none without a tower."""
    vision = tower(model)
    return [] if vision is None else list(vision.get_submodule(family(model).blocks))


def trains(model) -> bool:
    """Whether a parameter of the model's vision tower trains."""
    vision = tower(model)
    return vision is not None and any(p.requires_grad for p in vision.parameters())


def targets(model, attention: bool, mlp: bool) -> list:
    """The full names of the tower's linear layers that LoRA trains: its blocks' attention and MLP. What turns the
    tower's features into the language model's tokens (Qwen's merger, Gemma's embed_vision) stays as it is."""
    vision, of = tower(model), family(model)
    ends = (of.attention if attention else ()) + (of.mlp if mlp else ())
    prefix = next(name for name, module in model.named_modules() if module is vision)
    return [f"{prefix}.{name}" for name, module in vision.named_modules()
            if isinstance(module, torch.nn.Linear) and name.startswith(of.blocks + ".") and name.endswith(ends)]


def _joined_positions(module, args, kwargs):
    """A padding-free batch's two kinds of positions as Qwen 3.5 takes them: (4, 1, tokens), the place in the example
    first. Of a padded batch, which has no position_ids, the model computes them itself."""
    rope = kwargs.pop(ROPE_POSITIONS, None)
    if rope is not None and kwargs.get("position_ids") is not None:
        kwargs["position_ids"] = torch.cat([kwargs["position_ids"][None], rope])
    return args, kwargs


def prepare(model) -> None:
    """Make a model with its vision tower train as this module's docstring says: the images' features computed without
    gradients unless a parameter of the tower trains, and padding-free batches read with their rotary positions. The
    tower does not see the boundaries of the language model's batch, which are not its images'."""
    holder = model.base_model
    if family(model).rope_positions:
        holder.register_forward_pre_hook(_joined_positions, with_kwargs=True)
    compute = holder.get_image_features

    @functools.wraps(compute)
    def computed(*args, **kwargs):
        kwargs = {name: value for name, value in kwargs.items() if name not in BOUNDARIES}
        with torch.set_grad_enabled(torch.is_grad_enabled() and trains(model)):
            return compute(*args, **kwargs)

    holder.get_image_features = computed


def read_once(base) -> None:
    """Make the fused forward of `base`, which DPO calls on the chosen answers with their prompts and then on the
    rejected ones with the same prompts, compute the features of each prompt's images once for the two."""
    forward, holder = base.forward, base.base_model

    @functools.wraps(forward)
    def paired_forward(*args, **kwargs):
        if not kwargs.get("fused_lm_head"):
            return forward(*args, **kwargs)
        compute = holder.get_image_features

        @functools.wraps(compute)
        def once(*images, **options):
            # The images' values and what tells their places, each with the second half as the first
            out = compute(*(value[:len(value) // 2] for value in images), **options)
            out.pooler_output = tuple(out.pooler_output) * 2
            return out

        holder.get_image_features = once
        try:
            return forward(*args, **kwargs)
        finally:
            holder.get_image_features = compute

    base.forward = paired_forward


def tower_inputs(model, image_tokens) -> dict:
    """What the tower reads for images of so many tokens each, blank. Its memory and time follow from the patches of
    each image, not from their arrangement, so an image is a strip one token high."""
    vision = tower(model)
    parameter = next(vision.parameters())
    return family(model).inputs(vision.config, image_tokens, parameter.device, parameter.dtype)


def tower_tokens(processor, image_tokens) -> list:
    """The tokens' worth of patches the tower reads for each image, for the tokens of each image of each example: the
    same number, or, where the processor pads every image to max_soft_tokens (Gemma 4), that one."""
    padded = getattr(processor.image_processor, "max_soft_tokens", None)
    return image_tokens if padded is None else [[padded] * len(held) for held in image_tokens]


def most_image_tokens(image_tokens, micro: int) -> tuple:
    """The tokens of each image in the `micro` examples with the most image tokens: the most the tower reads in one
    micro-batch, whatever the order of the data."""
    return tuple(n for held in heapq.nlargest(micro, image_tokens, key=sum) for n in held)


def fullest(batches, image_tokens) -> tuple:
    """The tokens of each image of the one of `batches` (lists of example indices) with the most image tokens."""
    return max((tuple(n for index in batch for n in image_tokens[index]) for batch in batches), key=sum)


def _size(image: dict) -> tuple:
    """(height, width) of an image stored as datasets stores it, as it is once decoded; only its header is read."""
    from PIL import Image

    source = io.BytesIO(image["bytes"]) if image.get("bytes") is not None else image["path"]
    with Image.open(source) as opened:
        width, height = opened.size
        # datasets turns a decoded image upright by its EXIF orientation; 5 to 8 swap its sides
        turned = opened.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    return (width, height) if turned else (height, width)


def decoded(dataset, column: str, decode: bool = True):
    """The dataset with its images read as pictures, or, with decode=False, as datasets stores them."""
    from datasets import Image, List

    feature = dataset.features[column]
    if isinstance(feature, Image):
        return dataset.cast_column(column, Image(decode=decode))
    if isinstance(getattr(feature, "feature", None), Image):
        return dataset.cast_column(column, List(Image(decode=decode)))
    raise ValueError(f"the column {column!r} holds {feature}, not images: give datasets.Image, or a list of them")


def _images(row: dict, column: str) -> list:
    """The images of a row read undecoded: a column holds one, a list of them, or none."""
    held = row[column]
    return [held] if isinstance(held, dict) else held or []


def _digest(image: dict) -> str:
    """A hash of an image's file."""
    content = image.get("bytes")
    if content is None:
        with open(image["path"], "rb") as f:
            content = f.read()
    return hashlib.blake2b(content, digest_size=16).hexdigest()


def rows_hash(dataset, columns) -> str:
    """A hash of the dataset's rows in `columns`, its images by their files' contents, wherever they are stored."""
    column = image_column(columns)
    stored = decoded(dataset.select_columns(list(columns)), column, decode=False)
    digest = hashlib.blake2b(digest_size=32)
    for row in stored:
        images = [_digest(image) for image in _images(row, column)]
        digest.update(json.dumps({**row, column: images}, sort_keys=True, default=str).encode() + b"\n")
    return digest.hexdigest()


def text_hashes(dataset, processor, chat_template=None) -> list:
    """Per row, a 16-byte hash of its rendered text, normalized, and of its images: two rows of one text and other
    images differ."""
    from meepsquared import _data_checks

    column = image_column(dataset.column_names)
    out = []
    for row in decoded(dataset, column, decode=False):
        images = _images(row, column)
        text = _data_checks.normalized("".join(_rendered(row, len(images), processor, chat_template)))
        out.append(hashlib.blake2b("\n".join([text, *map(_digest, images)]).encode(), digest_size=16).digest())
    return out


def answers(row: dict) -> bool:
    """Whether a conversation has an assistant's turn that says something, a prompt its completion, or a preference
    pair both its answers."""
    if "messages" in row:
        return any(message["role"] == "assistant" and message["content"] for message in row["messages"])
    if "chosen" in row:
        return all(_says(row[side]) for side in ("chosen", "rejected"))
    return bool(row["completion"])


def _says(answer) -> bool:
    return bool(answer) if isinstance(answer, str) else any(message["content"] for message in answer)


def training_template(processor) -> tuple:
    """(chat template, how): the template TRL's assistant-only loss renders conversations with, None for the
    processor's own. Refused when TRL has none whose mask holds the answers and their end."""
    from trl.chat_template_utils import get_training_chat_template, is_chat_template_stop_token_trained

    advice = "set Recipe(answers_only=False) to train on every token, or give prompt and completion pairs"
    try:
        template = get_training_chat_template(processor, require_prefix_preservation=False)
    except ValueError as error:
        raise ValueError(f"recipe.answers_only: TRL cannot mask the answers of this chat template ({error}); "
                         f"{advice}") from error
    if not is_chat_template_stop_token_trained(processor, chat_template=template):
        raise ValueError("recipe.answers_only: TRL's mask of this chat template leaves out the end-of-turn token, so "
                         f"the model would not learn to stop; {advice}")
    return template, ("the chat template marks the answers ({% generation %})" if template is None
                      else "TRL's training version of the chat template")


class RopePositions:
    """The rotary embedding's positions of a padded batch, (3, rows, length), as the model computes them. It holds the
    model's config and class and not its weights, as a DataLoader's workers get a copy of the collator."""

    def __init__(self, model):
        base = (model.get_base_model() if hasattr(model, "get_base_model") else model).base_model
        self.config, self.model_class = base.config, type(base)

    def get_vision_position_ids(self, *args, **kwargs):
        return self.model_class.get_vision_position_ids(self, *args, **kwargs)

    def __call__(self, batch) -> torch.Tensor:
        if "image_grid_thw" not in batch:
            # Text alone: the three are the place in the example
            return torch.arange(batch["input_ids"].shape[1]).expand(3, *batch["input_ids"].shape)
        return self.model_class.get_rope_index(self, batch["input_ids"], batch["mm_token_type_ids"],
                                               image_grid_thw=batch["image_grid_thw"],
                                               attention_mask=batch["attention_mask"])[0]


def _with_boundaries(batch: dict) -> dict:
    """The padding-free batch with its examples' boundaries, read from its positions, as TRL's collator of text gives
    them: cu_seq_lens filled up with empty examples to a multiple of 16."""
    positions = batch["position_ids"]
    starts = (positions[0] == 0).nonzero().flatten()
    ends = torch.cat([starts, starts.new_tensor([positions.numel()])]).to(torch.int32)
    ends = torch.cat([ends, ends[-1:].repeat(-ends.numel() % 16)])
    longest = int(ends.diff().max())
    examples = torch.arange(ends.numel() - 1, dtype=torch.int32, device=ends.device)
    index = torch.repeat_interleave(examples, ends.diff())
    return {**batch, "cu_seq_lens_q": ends, "cu_seq_lens_k": ends, "max_length_q": longest, "max_length_k": longest,
            "seq_idx": index.view_as(positions)}


def lengthened(batch: dict, length: int, pad_token_id: int = 0) -> dict:
    """A batch on the CPU padded to `length` tokens a row; in a padding-free one, the padding is one more example."""
    size = batch["input_ids"].shape
    more = length - size[1]
    if not more:
        return dict(batch)
    fill = {"input_ids": pad_token_id, "labels": -100}
    out = {name: torch.nn.functional.pad(value, (0, more), value=fill.get(name, 0))
           if torch.is_tensor(value) and (value.shape == size or name == ROPE_POSITIONS and "attention_mask" in batch)
           else value for name, value in batch.items()}
    if "attention_mask" in batch:
        return out
    tail = torch.arange(more)
    out["position_ids"] = torch.cat([batch["position_ids"], tail[None]], dim=1)
    if ROPE_POSITIONS in batch:
        out[ROPE_POSITIONS] = torch.cat([batch[ROPE_POSITIONS], tail.expand(3, 1, -1)], dim=2)
    return _with_boundaries(out)


def filled(batch: dict, tokens: int) -> dict:
    """A padded batch on the CPU whose padding the model's forward takes out (meepsquared._preference.pack), with
    `tokens` tokens beside the padding: those it lacks come after its last sequence's answer, and are not scored."""
    held = batch["attention_mask"].sum(1)
    more = tokens - int(held.sum())
    if not more:
        return dict(batch)
    start = int(held[-1])
    out = lengthened(batch, max(batch["input_ids"].shape[1], start + more))
    out["attention_mask"] = out["attention_mask"].clone()
    out["attention_mask"][-1, start:start + more] = 1
    if ROPE_POSITIONS in out:
        out[ROPE_POSITIONS] = out[ROPE_POSITIONS].clone()
        out[ROPE_POSITIONS][:, -1, start:start + more] = torch.arange(more)
    return out


class WithRopePositions:
    """DPO's collator of pairs with images: beside its padded batch, the rotary embedding's positions, for the
    forward that takes the padding out (meepsquared._preference.pack)."""

    def __init__(self, collator, model):
        self.collator, self.rope_positions = collator, RopePositions(model)

    def __call__(self, examples) -> dict:
        batch = dict(self.collator(examples))
        batch[ROPE_POSITIONS] = self.rope_positions(batch)
        return batch


class EndToEnd:
    """TRL's collator of examples with images, its batch laid end to end in one row without the padding."""

    def __init__(self, collator, model, pad_token_id: int, pad_to_multiple_of=None):
        self.collator = collator
        self.rope_positions = RopePositions(model) if family(model).rope_positions else None
        self.pad_token_id, self.pad_to_multiple_of = pad_token_id, pad_to_multiple_of

    def __call__(self, examples) -> dict:
        batch = dict(self.collator(examples))
        rope = None if self.rope_positions is None else self.rope_positions(batch)
        kept = batch.pop("attention_mask").bool()
        batch.pop("mm_token_type_ids", None)
        places = (kept.cumsum(1) - 1)[kept]
        batch["input_ids"] = batch["input_ids"][kept][None]
        # An example's first token follows none of its own: it is not learned from the example before
        batch["labels"] = batch["labels"][kept].masked_fill(places == 0, -100)[None]
        batch["position_ids"] = places[None]
        if rope is not None:
            batch[ROPE_POSITIONS] = rope[:, kept][:, None]
        total = batch["input_ids"].shape[1]
        multiple = self.pad_to_multiple_of
        if multiple and total % multiple:
            return lengthened(batch, total + multiple - total % multiple, self.pad_token_id)
        return _with_boundaries(batch)


@dataclasses.dataclass(frozen=True)
class Batch:
    """One of a job's micro-batches of examples with images, for the timed steps: collated as the training collates
    it, and padded to the length of `shape` (an meepsquared._checkpointing.Shape)."""

    dataset: object
    indices: tuple
    shape: object

    @property
    def tokens(self) -> int:
        return self.shape.tokens

    def text(self) -> str:
        return self.shape.text()

    def inputs(self, collator, device) -> dict:
        batch = collator([self.dataset[index] for index in self.indices])
        if self.shape.lengths is not None and "attention_mask" in batch:
            batch = filled(batch, self.shape.tokens)
        else:
            batch = lengthened(batch, self.shape.length)
        return {name: value.to(device) if torch.is_tensor(value) else value for name, value in batch.items()}


def timed_batch(dataset, batches: list, shapes: list, shape, image_tokens, bound: bool = False) -> Batch:
    """The micro-batch to time for `shape`, one of `shapes` (each of `batches`'): of the micro-batches of that shape,
    the one with the most image tokens. With `bound`, of every micro-batch with as many rows: padded to the shape, it
    takes at least the memory of any of them."""
    chosen = [batch for batch, other in zip(batches, shapes, strict=True)
              if (other.rows == shape.rows if bound else other == shape)]
    return Batch(dataset, tuple(max(chosen, key=lambda batch: sum(sum(image_tokens[i]) for i in batch))), shape)


def _rendered(row: dict, count: int, processor, chat_template) -> list:
    """The example's texts as TRL's collator renders and tokenizes them, a prompt apart from its completion or from
    its chosen and its rejected answer, with one placeholder for each of its `count` images."""
    from trl.data_utils import apply_chat_template, prepare_multimodal_messages

    images = [None] * count
    if "messages" in row:
        return [processor.apply_chat_template(prepare_multimodal_messages(row["messages"], images=images),
                                              chat_template=chat_template, tokenize=False)]
    for names in (("prompt", "completion"), ("prompt", "chosen", "rejected")):
        if set(names) <= set(row):
            texts = {name: row[name] for name in names}
            if not isinstance(row["prompt"], str):
                texts = apply_chat_template(
                    {name: prepare_multimodal_messages(messages, images=images if name == "prompt" else None)
                     for name, messages in texts.items()}, processor)
            return [texts[name] for name in names]
    raise ValueError(f"data with images has the columns {sorted(row)}; it takes conversations ('messages'), prompt "
                     "and completion pairs ('prompt', 'completion') or preference pairs ('prompt', 'chosen', "
                     "'rejected')")


def example_lengths(dataset, processor, chat_template=None) -> list:
    """The tokens of every example as the model reads it, its images' tokens counted (see example_tokens)."""
    return example_tokens(dataset, processor, chat_template)[0]


def example_tokens(dataset, processor, chat_template=None) -> tuple:
    """(lengths, image tokens): the tokens of every example as the model reads it, and those of each of its images. A
    preference pair has two lengths, its prompt with the chosen answer and with the rejected one, at 2i and 2i + 1."""
    column = image_column(dataset.column_names)
    stored = decoded(dataset, column, decode=False)
    # An image's placeholder becomes its tokens; Gemma's processor writes two more around them
    around = 2 if getattr(processor, "boi_token", None) else 0
    lengths, image_tokens = [], []
    for start in range(0, len(stored), _BATCH):
        rows = [stored[i] for i in range(start, min(start + _BATCH, len(stored)))]
        images = [_images(row, column) for row in rows]
        sizes = [_size(image) for held in images for image in held]
        tokens = iter(processor._get_num_multimodal_tokens(image_sizes=sizes)["num_image_tokens"] if sizes else [])
        of_images = [[next(tokens) for _ in held] for held in images]
        texts = [_rendered(row, len(held), processor, chat_template) for row, held in zip(rows, images)]
        ids = iter(processor.tokenizer([text for parts in texts for text in parts],
                                       add_special_tokens=False)["input_ids"])
        for parts, held in zip(texts, of_images):
            prompt, *ends = (len(next(ids)) for _ in parts)
            prompt += sum(n - 1 + around for n in held)
            lengths.extend(prompt + end for end in ends or [0])
        image_tokens.extend(of_images)
    return lengths, image_tokens


def check_lengths(lengths, max_length: int, name: str, setting: str = "max_seq_length", pairs: bool = False) -> None:
    """Refuse a dataset with an example longer than `max_length` tokens, which `setting` sets. `pairs`: the lengths are
    two of each example."""
    if pairs:
        lengths = [max(two) for two in zip(lengths[::2], lengths[1::2])]
    longer = [index for index, length in enumerate(lengths) if length > max_length]
    if longer:
        raise ValueError(f"{len(longer)} of the {len(lengths)} examples of the {name} are longer than {max_length} "
                         f"tokens, the longest {max(lengths)}; the first rows are {longer[:5]}. An example with images "
                         f"is not cut: raise {setting}, make the images smaller, or leave those rows out")
