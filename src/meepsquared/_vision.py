# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Training on images with the vision tower frozen: LoRA on the language model, which reads the tower's features.

The tower runs without gradients. Transformers' enable_input_require_grads,
which gradient checkpointing needs, also makes the tower's own input require
gradients, so a frozen tower would keep its activations and run a backward
pass that updates nothing; frozen() keeps it out of the graph.

An image is one placeholder in the rendered conversation, and as many tokens
as the processor gives it in the sequence the model reads. The language
model's activations follow from that sequence's length alone, so a batch of
images is measured as a padded batch of its length in tokens (see
meepsquared._checkpointing). example_lengths reads it from each image's size,
without decoding the image.

A sequence cannot be cut inside an image, and cutting after one may drop the
answer, so an example longer than the model's max_seq_length is refused.
"""

import functools
import io

import torch

# The families whose processor, positions and weight names are tested; their processors expand one placeholder per image
FAMILIES = ("qwen3_5",)
IMAGE_COLUMNS = ("image", "images")
_BATCH = 1000


def check_family(config) -> None:
    if config.model_type not in FAMILIES:
        raise NotImplementedError(f"meepsquared trains on images with the model types {', '.join(FAMILIES)}, "
                                  f"not {config.model_type!r}")


def image_column(columns):
    """The column that holds a dataset's images, as TRL names it, or None."""
    return next((name for name in IMAGE_COLUMNS if name in (columns or ())), None)


def tower_names(model) -> list:
    """The names of the sub-models beside the language model: the vision tower."""
    from transformers import PreTrainedModel

    decoder = model.get_decoder()
    modules = list(model.named_modules())
    prefix = next(name for name, module in modules if module is decoder)
    return [name for name, module in modules
            if name and isinstance(module, PreTrainedModel) and module is not decoder
            and not prefix.startswith(name + ".")]


def frozen(model) -> None:
    """The images' features computed without gradients, from now on."""
    holder = model.base_model
    compute = holder.get_image_features

    @functools.wraps(compute)
    def without_gradients(*args, **kwargs):
        with torch.no_grad():
            return compute(*args, **kwargs)

    holder.get_image_features = without_gradients


def _size(image: dict) -> tuple:
    """(height, width) of an image stored as datasets stores it, as it is once decoded; only its header is read."""
    from PIL import Image

    source = io.BytesIO(image["bytes"]) if image.get("bytes") is not None else image["path"]
    with Image.open(source) as opened:
        width, height = opened.size
        # datasets turns a decoded image upright by its EXIF orientation; 5 to 8 swap its sides
        turned = opened.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    return (width, height) if turned else (height, width)


def _undecoded(dataset, column: str):
    from datasets import Image, List

    feature = dataset.features[column]
    if isinstance(feature, Image):
        return dataset.cast_column(column, Image(decode=False))
    if isinstance(getattr(feature, "feature", None), Image):
        return dataset.cast_column(column, List(Image(decode=False)))
    raise ValueError(f"the column {column!r} holds {feature}, not images: give datasets.Image, or a list of them")


def _rendered(row: dict, count: int, processor, chat_template) -> list:
    """The example's texts as TRL's collator renders and tokenizes them, a prompt apart from its completion, with one
    placeholder for each of its `count` images."""
    from trl.data_utils import apply_chat_template, prepare_multimodal_messages

    images = [None] * count
    if "messages" in row:
        return [processor.apply_chat_template(prepare_multimodal_messages(row["messages"], images=images),
                                              chat_template=chat_template, tokenize=False)]
    if "prompt" in row and "completion" in row:
        prompt, completion = row["prompt"], row["completion"]
        if not isinstance(prompt, str):
            pair = apply_chat_template({"prompt": prepare_multimodal_messages(prompt, images=images),
                                        "completion": prepare_multimodal_messages(completion)}, processor)
            prompt, completion = pair["prompt"], pair["completion"]
        return [prompt, completion]
    raise ValueError(f"data with images has the columns {sorted(row)}; it takes conversations ('messages') or prompt "
                     "and completion pairs ('prompt', 'completion')")


def example_lengths(dataset, processor, chat_template=None) -> list:
    """The tokens of every example as the model reads it, its images' tokens counted."""
    column = image_column(dataset.column_names)
    stored = _undecoded(dataset, column)
    lengths = []
    for start in range(0, len(stored), _BATCH):
        rows = [stored[i] for i in range(start, min(start + _BATCH, len(stored)))]
        images = [([row[column]] if isinstance(row[column], dict) else row[column] or []) for row in rows]
        sizes = [_size(image) for held in images for image in held]
        tokens = iter(processor._get_num_multimodal_tokens(image_sizes=sizes)["num_image_tokens"] if sizes else [])
        texts = [_rendered(row, len(held), processor, chat_template) for row, held in zip(rows, images)]
        ids = iter(processor.tokenizer([text for parts in texts for text in parts],
                                       add_special_tokens=False)["input_ids"])
        lengths.extend(sum(len(next(ids)) for _ in parts) + sum(next(tokens) - 1 for _ in held)
                       for parts, held in zip(texts, images))
    return lengths


def check_lengths(lengths, max_length: int, name: str) -> None:
    """Refuse a dataset with an example longer than `max_length` tokens."""
    longer = [index for index, length in enumerate(lengths) if length > max_length]
    if longer:
        raise ValueError(f"{len(longer)} of the {len(lengths)} examples of the {name} are longer than {max_length} "
                         f"tokens, the longest {max(lengths)}; the first rows are {longer[:5]}. An example with images "
                         "is not cut: raise max_seq_length, make the images smaller, or leave those rows out")
