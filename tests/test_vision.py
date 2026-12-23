# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Training on images, on the CPU: a random Qwen 3.5 of two layers with its vision tower, and its real processor."""

import pytest
import torch

pytest.importorskip("PIL")
pytest.importorskip("torchvision")

from datasets import Dataset, Features, Image, List, Value  # noqa: E402
from PIL import Image as Pictures  # noqa: E402

from meepsquared import MeepVisionModel, _checkpointing, _vision  # noqa: E402

SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% for part in m['content'] %}{% if part['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ part['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
)


@pytest.fixture
def processor(chat_tokenizer):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    tokenizer = chat_tokenizer(TEMPLATE)
    tokenizer.add_tokens(SPECIAL, special_tokens=True)
    images = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, min_pixels=32 * 32,
                                   max_pixels=128 * 128)
    return Qwen3VLProcessor(images, tokenizer, Qwen3VLVideoProcessor(), chat_template=TEMPLATE)


@pytest.fixture
def model(processor):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    ids = processor.tokenizer.convert_tokens_to_ids
    config = Qwen3_5Config(
        text_config=dict(vocab_size=len(processor.tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, layer_types=["full_attention"] * 2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, max_position_embeddings=512),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                           num_position_embeddings=64),
        image_token_id=ids("<|image_pad|>"), video_token_id=ids("<|video_pad|>"),
        vision_start_token_id=ids("<|vision_start|>"), vision_end_token_id=ids("<|vision_end|>"))
    model = Qwen3_5ForConditionalGeneration(config)
    _vision.frozen(model)
    model._meepsquared = {"padding_free": True, "liger": False, "vision": True}
    model.max_seq_length = 256
    return model


def picture(width, height, color, orientation=None):
    import io

    out = io.BytesIO()
    exif = Pictures.Exif()
    if orientation:
        exif[0x0112] = orientation
    Pictures.new("RGB", (width, height), color).save(out, "JPEG", exif=exif)
    return {"bytes": out.getvalue(), "path": None}


@pytest.fixture
def data():
    def talk(question, answer):
        return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

    return Dataset.from_dict(
        {"images": [[picture(64, 96, "red")], [picture(128, 64, "blue"), picture(32, 32, "green")], [],
                    [picture(128, 32, "red", orientation=6)]],
         "messages": [talk("the hare", "runs fast"), talk("the sloth", "sleeps"), talk("the hare and the sloth", "runs"),
                      talk("the", "hare")]},
        features=Features({"images": List(Image()), "messages": [{"role": Value("string"),
                                                                  "content": Value("string")}]}))


def trainer(model, processor, data, tmp_path, **config):
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to=[], save_strategy="no",
                     **{"max_steps": 1, "per_device_train_batch_size": 2, **config})
    return SFTTrainer(model=model, args=args, train_dataset=data, processing_class=processor)


def adapted(model, **kwargs):
    return MeepVisionModel.get_peft_model(model, r=4, **{"use_gradient_checkpointing": False, **kwargs})


def test_lengths_are_the_tokens_the_collator_makes(model, processor, data, tmp_path):
    t = trainer(adapted(model), processor, data, tmp_path)
    lengths = _vision.example_lengths(data, processor)
    collated = [t.data_collator([data[i]])["input_ids"].shape[1] for i in range(len(data))]
    assert lengths == collated


def test_lengths_of_prompt_and_completion_pairs(model, processor, data, tmp_path):
    pairs = data.map(lambda row: {"prompt": row["messages"][:1], "completion": row["messages"][1:]},
                     remove_columns=["messages"])
    t = trainer(adapted(model), processor, pairs, tmp_path)
    collated = [t.data_collator([pairs[i]])["input_ids"].shape[1] for i in range(len(pairs))]
    assert _vision.example_lengths(pairs, processor) == collated


def test_an_example_too_long_is_refused_and_named(model, processor, data, tmp_path):
    model.max_seq_length = 20
    with pytest.raises(ValueError, match="longer than 20 tokens.*not cut"):
        trainer(adapted(model), processor, data, tmp_path)


def test_batches_with_images_are_padded_and_never_cut(model, processor, data, tmp_path):
    t = trainer(adapted(model), processor, data, tmp_path)
    assert t.args.padding_free is False and t.args.max_length is None and t.data_collator.max_length is None


def test_images_need_the_vision_tower(tiny_model, processor, data, tmp_path):
    from meepsquared import MeepLanguageModel

    with pytest.raises(ValueError, match="MeepVisionModel"):
        trainer(MeepLanguageModel.get_peft_model(tiny_model, r=4, use_gradient_checkpointing=False), processor, data,
                tmp_path)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_the_language_model_learns_and_the_tower_does_not(model, processor, data, tmp_path, checkpointing):
    peft = adapted(model, use_gradient_checkpointing=checkpointing)
    assert not any("visual" in name for name, p in peft.named_parameters() if p.requires_grad)
    before = {name: p.detach().clone() for name, p in peft.named_parameters()}
    features = []
    model.model.visual.register_forward_hook(lambda module, args, out: features.append(out.pooler_output))
    trainer(peft, processor, data, tmp_path, max_steps=2, learning_rate=0.1).train()
    changed = {name for name, p in peft.named_parameters() if not torch.equal(p, before[name])}
    assert changed and all("language_model" in name and "lora_" in name for name in changed)
    assert features and all(f.grad_fn is None for f in features)


def test_the_language_model_alone_keeps_no_cache_in_training(model):
    """The memory measurement runs the language model by itself, which reads its own config."""
    peft = adapted(model)
    ids = torch.zeros((1, 4), dtype=torch.long)
    assert _checkpointing.trunk(peft)(input_ids=ids).cache is None
    MeepVisionModel.for_inference(peft)
    assert _checkpointing.trunk(peft)(input_ids=ids).cache is not None
    MeepVisionModel.for_training(peft)
    assert _checkpointing.trunk(peft)(input_ids=ids).cache is None


def test_the_answer_depends_on_the_image(model, processor, data, tmp_path):
    t = trainer(adapted(model), processor, data, tmp_path)
    batch = t.data_collator([data[0]])
    with torch.no_grad():
        seen = model(**batch).logits
        batch["pixel_values"] = -batch["pixel_values"]
        assert not torch.allclose(seen, model(**batch).logits, atol=1e-4)


def test_an_image_s_repeated_positions_are_not_read_as_packed_examples(model, processor, data, tmp_path):
    """One row whose positions stand still over an image looks packed to FlashAttention's check: the layers must get
    no positions, or ones that count up."""
    batch = trainer(adapted(model), processor, data, tmp_path).data_collator([data[0]])
    given = []
    for layer in _checkpointing.layers(model):
        layer.register_forward_pre_hook(lambda module, args, kwargs: given.append(kwargs.get("position_ids")),
                                        with_kwargs=True)
    model(**batch)
    assert given and all(p is None or bool((p.diff() == 1).all()) for p in given)


def test_the_merged_model_keeps_the_tower_and_the_checkpoint_s_names(model, processor, data, tmp_path):
    from transformers import AutoModelForImageTextToText

    peft = adapted(model).eval()
    for name, p in peft.named_parameters():
        if "lora_B" in name:
            p.data.normal_(std=0.1)
    batch = trainer(peft, processor, data, tmp_path / "out").data_collator([data[1]])
    peft.eval()
    with torch.no_grad():
        expected = peft(**batch).logits
    peft.save_pretrained_merged(tmp_path / "merged", processor)
    merged, info = AutoModelForImageTextToText.from_pretrained(tmp_path / "merged", output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    with torch.no_grad():
        torch.testing.assert_close(merged.eval()(**batch).logits, expected, atol=1e-5, rtol=1e-5)
    assert (tmp_path / "merged" / "preprocessor_config.json").exists() or (
        tmp_path / "merged" / "processor_config.json").exists()


def test_other_families_are_refused():
    from transformers import LlamaConfig

    with pytest.raises(NotImplementedError, match="qwen3_5"):
        _vision.check_family(LlamaConfig())
