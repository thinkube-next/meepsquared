# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Training on images, on the CPU: a random Qwen 3.5 and a random Gemma 4 of two layers with their vision towers, and
their real processors."""

import importlib.util
import re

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


GEMMA_TOKENS = {"image_token": "<|image|>", "boi_token": "<|image>", "eoi_token": "<image|>",
                "audio_token": "<|audio|>", "boa_token": "<|audio>", "eoa_token": "<audio|>"}


def written_for(template, processor) -> str:
    """A template of this file with the placeholder of the processor's family in place of Qwen's."""
    return template if processor.image_token == "<|image_pad|>" else template.replace(
        "<|vision_start|><|image_pad|><|vision_end|>", processor.image_token)


@pytest.fixture
def qwen_processor(chat_tokenizer):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    tokenizer = chat_tokenizer(TEMPLATE)
    tokenizer.add_tokens(SPECIAL, special_tokens=True)
    images = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, min_pixels=32 * 32,
                                   max_pixels=128 * 128)
    return Qwen3VLProcessor(images, tokenizer, Qwen3VLVideoProcessor(), chat_template=TEMPLATE)


@pytest.fixture
def gemma_processor(chat_tokenizer):
    from transformers import PreTrainedTokenizerFast
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor
    from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor

    plain = chat_tokenizer(TEMPLATE)
    plain.add_tokens(list(GEMMA_TOKENS.values()), special_tokens=True)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=plain.backend_tokenizer, unk_token="<unk>",
                                        pad_token="<pad>", eos_token="</s>", extra_special_tokens=GEMMA_TOKENS)
    processor = Gemma4Processor(Gemma4AudioFeatureExtractor(), Gemma4ImageProcessor(max_soft_tokens=70), tokenizer,
                                Gemma4VideoProcessor(), image_seq_length=70)
    processor.chat_template = tokenizer.chat_template = written_for(TEMPLATE, processor)
    return processor


@pytest.fixture(params=["qwen3_5", "gemma4"])
def processor(request):
    return request.getfixturevalue({"qwen3_5": "qwen_processor", "gemma4": "gemma_processor"}[request.param])


def ready(model):
    """The model marked as MeepVisionModel.from_pretrained marks it."""
    _vision.prepare(model)
    model._meepsquared = {"padding_free": True, "liger": False, "vision": True}
    model.max_seq_length = 256
    return model


def tiny_gemma(processor):
    """A sliding and a full layer, and the embeddings each layer takes of its own, as Gemma 4's small models have."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    torch.manual_seed(0)
    tokenizer = processor.tokenizer
    config = Gemma4Config(
        text_config=dict(vocab_size=len(tokenizer), vocab_size_per_layer_input=len(tokenizer), hidden_size=32,
                         intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, global_head_dim=16, hidden_size_per_layer_input=8, sliding_window=16,
                         layer_types=["sliding_attention", "full_attention"], max_position_embeddings=512,
                         pad_token_id=tokenizer.pad_token_id, final_logit_softcapping=30.0),
        vision_config=dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                           num_key_value_heads=2, head_dim=16, position_embedding_size=1024, use_clipped_linears=True),
        image_token_id=processor.image_token_id, video_token_id=processor.video_token_id,
        audio_token_id=processor.audio_token_id)
    return ready(Gemma4ForConditionalGeneration(config))


def tiny_qwen(processor, **text):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    ids = processor.tokenizer.convert_tokens_to_ids
    config = Qwen3_5Config(
        text_config=dict(vocab_size=len(processor.tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         max_position_embeddings=512, **text),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                           num_position_embeddings=64),
        image_token_id=ids("<|image_pad|>"), video_token_id=ids("<|video_pad|>"),
        vision_start_token_id=ids("<|vision_start|>"), vision_end_token_id=ids("<|vision_end|>"))
    return ready(Qwen3_5ForConditionalGeneration(config))


@pytest.fixture
def model(processor):
    if processor.image_token == GEMMA_TOKENS["image_token"]:
        return tiny_gemma(processor)
    return tiny_qwen(processor, layer_types=["full_attention"] * 2)


def is_gemma(model) -> bool:
    return _vision.family(model) is _vision.FAMILIES["gemma4"]


def in_tower(name) -> bool:
    return ".visual." in name or ".vision_tower." in name


def in_block(name) -> tuple:
    """(number of the tower's block, path within it) of a name in a vision tower."""
    number, path = re.search(r"\.(?:visual\.blocks|vision_tower\.encoder\.layers)\.(\d+)\.(.*)", name).groups()
    return int(number), path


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


def test_batches_with_images_are_laid_end_to_end_and_never_cut(model, processor, data, tmp_path):
    t = trainer(adapted(model), processor, data, tmp_path)
    assert isinstance(t.data_collator, _vision.EndToEnd)
    assert t.args.padding_free is True and t.args.max_length is None and t.data_collator.collator.max_length is None


def test_batches_with_images_are_padded_where_the_model_or_the_config_says_so(model, processor, data, tmp_path):
    peft = adapted(model)
    assert "attention_mask" in trainer(peft, processor, data, tmp_path, padding_free=False).data_collator([data[0]])
    model._meepsquared.update(padding_free=False, padding_free_reason="attention is sdpa")
    assert trainer(peft, processor, data, tmp_path).args.padding_free is False
    with pytest.raises(ValueError, match="cannot train padding-free: attention is sdpa"):
        trainer(peft, processor, data, tmp_path, padding_free=True)


def test_a_collator_of_the_caller_s_own_keeps_its_batches(model, processor, data, tmp_path):
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    own = DataCollatorForVisionLanguageModeling(processor)

    def built(**config):
        args = SFTConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to=[], **config)
        return SFTTrainer(model=adapted(model), args=args, train_dataset=data, processing_class=processor,
                          data_collator=own)

    with pytest.raises(ValueError, match="takes no data_collator"):
        built(padding_free=True)
    t = built()
    assert t.data_collator is own and t.args.padding_free is False


def both_collators(model, processor, data, tmp_path, **config):
    """The collator of a trainer that lays batches end to end, and TRL's own, which pads."""
    laid = trainer(adapted(model), processor, data, tmp_path, **config).data_collator
    return laid, laid.collator


@pytest.mark.parametrize("indices", [[0, 1, 2, 3], [2], [2, 0], [1, 1]])
def test_a_batch_laid_end_to_end_holds_the_tokens_and_no_padding(model, processor, data, tmp_path, indices):
    laid, padding = both_collators(model, processor, data, tmp_path)
    batch, padded = laid([data[i] for i in indices]), padding([data[i] for i in indices])
    lengths = padded["attention_mask"].sum(1).tolist()
    assert lengths == [_vision.example_lengths(data, processor)[i] for i in indices]
    assert batch["input_ids"].tolist() == [padded["input_ids"][padded["attention_mask"].bool()].tolist()]
    assert batch["position_ids"].tolist() == [[place for n in lengths for place in range(n)]]
    ends = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    assert batch["cu_seq_lens_q"].tolist() == ends + ends[-1:] * (16 - len(ends))
    assert batch["max_length_q"] == max(lengths)
    assert batch["seq_idx"].tolist() == [[i for i, n in enumerate(lengths) for _ in range(n)]]
    labels = padded["labels"].clone()
    labels[:, 0] = -100
    assert batch["labels"].tolist() == [labels[padded["attention_mask"].bool()].tolist()]
    assert "attention_mask" not in batch and "mm_token_type_ids" not in batch


def test_each_example_in_a_batch_gets_what_it_gets_alone(model, processor, data, tmp_path):
    """Logits and gradients, the tower's too; and the comparison sees positions that ignore the images."""
    laid, padding = both_collators(model, processor, data, tmp_path)
    rows = [data[1], data[2], data[0]]

    def run(batches):
        model.zero_grad()
        for p in model.parameters():
            p.requires_grad_(True)
        logits = [model(**{k: v for k, v in batch.items() if k != "labels"}).logits for batch in batches]
        sum(x.pow(2).sum() for x in logits).backward()
        return (torch.cat([x.detach().flatten(0, 1) for x in logits]),
                {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})

    alone, alone_gradients = run([padding([row]) for row in rows])
    batch = laid(rows)
    together, gradients = run([batch])
    assert torch.allclose(together, alone, atol=1e-5)
    assert gradients.keys() == alone_gradients.keys() and any(map(in_tower, gradients))
    for name, gradient in gradients.items():
        assert torch.allclose(gradient, alone_gradients[name], rtol=1e-3, atol=1e-4), name
    if is_gemma(model):
        # Its positions are the place in the example; read as one example, the row changes them all
        one = {**batch, "position_ids": torch.arange(batch["input_ids"].shape[1])[None]}
        assert not torch.allclose(run([one])[0], alone, atol=1e-5)
        return
    flat = {**batch, _vision.ROPE_POSITIONS: batch["position_ids"].expand(3, 1, -1)}
    assert not torch.allclose(run([flat])[0], alone, atol=1e-5)


def test_a_batch_laid_end_to_end_is_padded_as_one_more_example(model, processor, data, tmp_path):
    laid = trainer(adapted(model), processor, data, tmp_path, pad_to_multiple_of=64).data_collator
    batch = laid([data[0], data[1]])
    total = sum(_vision.example_lengths(data, processor)[:2])
    length = batch["input_ids"].shape[1]
    assert length % 64 == 0 and 0 < length - total < 64
    assert batch["position_ids"][0, total:].tolist() == list(range(length - total))
    assert (batch["labels"][:, total:] == -100).all() and batch["seq_idx"][0, -1] == 2
    assert is_gemma(model) or batch[_vision.ROPE_POSITIONS].shape == (3, 1, length)
    exact = trainer(adapted(model), processor, data, tmp_path).data_collator([data[0], data[1]])
    with torch.no_grad():
        assert torch.allclose(model(**batch).logits[:, :total], model(**exact).logits, atol=1e-5)


def test_a_worker_s_copy_of_the_collator_holds_no_weights(qwen_processor):
    import pickle

    model = tiny_qwen(qwen_processor, layer_types=["full_attention"] * 2)
    copy = pickle.loads(pickle.dumps(_vision.RopePositions(adapted(model))))
    assert not any(torch.is_tensor(value) or isinstance(value, torch.nn.Module) for value in vars(copy).values())


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("fla") is None,
                    reason="flash-linear-attention's kernels run on a GPU")
def test_linear_attention_restarts_at_each_example_with_images(qwen_processor, data, tmp_path):
    """The kernels a Qwen 3.5 trains with, in FP32: the packed attention, the convolution and the delta rule."""
    from meepsquared import _linear_attention, _varlen

    _varlen.register()
    processor = qwen_processor
    hybrid = tiny_qwen(processor, layer_types=["linear_attention", "full_attention"], linear_key_head_dim=8,
                       linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                       initializer_range=0.5)
    hybrid.set_attn_implementation({"text_config": _varlen.NAME, "vision_config": "sdpa"})
    hybrid.to("cuda", torch.float32)
    _linear_attention.patch(hybrid)
    laid, padding = both_collators(hybrid, processor, data, tmp_path)
    rows = [data[1], data[2], data[0]]

    def logits(batch):
        with torch.no_grad():
            return hybrid(**{k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}).logits[0]

    alone = torch.cat([logits(padding([row])) for row in rows])
    batch = laid(rows)
    assert (logits(batch) - alone).abs().max() / alone.abs().max() < 0.01
    leaking = {k: v for k, v in batch.items() if k not in _vision.BOUNDARIES}
    assert (logits(leaking) - alone).abs().max() / alone.abs().max() > 0.1


def test_images_need_the_vision_tower(tiny_model, processor, data, tmp_path):
    from meepsquared import MeepLanguageModel

    with pytest.raises(ValueError, match="MeepVisionModel"):
        trainer(MeepLanguageModel.get_peft_model(tiny_model, r=4, use_gradient_checkpointing=False), processor, data,
                tmp_path)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_the_language_model_learns_and_the_tower_does_not(model, processor, data, tmp_path, checkpointing):
    peft = adapted(model, use_gradient_checkpointing=checkpointing)
    assert not any(in_tower(name) for name, p in peft.named_parameters() if p.requires_grad)
    before = {name: p.detach().clone() for name, p in peft.named_parameters()}
    features = []
    _vision.tower(model).register_forward_hook(lambda module, args, out: features.append(out.last_hidden_state))
    trainer(peft, processor, data, tmp_path, max_steps=2, learning_rate=0.1).train()
    changed = {name for name, p in peft.named_parameters() if not torch.equal(p, before[name])}
    assert changed and all("language_model" in name and "lora_" in name for name in changed)
    assert features and all(f.grad_fn is None for f in features)


def trained(peft) -> set:
    """The layers with an adapter: the tower's by their path in a block, the language model's by their last name."""
    names = {name.split(".lora_")[0] for name, p in peft.named_parameters() if p.requires_grad}
    return {in_block(name)[1] if in_tower(name) else name.rsplit(".", 1)[-1] for name in names}


ATTENTION, MLP = {"the tower's attention"}, {"the tower's MLP"}
QWEN_TOWER = {"the tower's attention": {"attn.qkv", "attn.proj"},
              "the tower's MLP": {"mlp.linear_fc1", "mlp.linear_fc2"}}
GEMMA_TOWER = {"the tower's attention": {f"self_attn.{name}_proj.linear" for name in "qkvo"},
               "the tower's MLP": {f"mlp.{name}_proj.linear" for name in ("gate", "up", "down")}}
LANGUAGE_ATTENTION, LANGUAGE_MLP = {"q_proj", "k_proj", "v_proj", "o_proj"}, {"gate_proj", "up_proj", "down_proj"}


@pytest.mark.parametrize("chosen, expected", [
    ({}, ATTENTION | MLP | LANGUAGE_ATTENTION | LANGUAGE_MLP),
    ({"finetune_language_layers": False}, ATTENTION | MLP),
    ({"finetune_mlp_modules": False}, ATTENTION | LANGUAGE_ATTENTION),
    ({"finetune_attention_modules": False}, MLP | LANGUAGE_MLP),
    ({"target_modules": ["q_proj"]}, ATTENTION | MLP | {"q_proj"})])
def test_the_vision_layers_chosen_get_adapters_and_the_merger_none(model, chosen, expected):
    peft = adapted(model, finetune_vision_layers=True, **chosen)
    of_tower = GEMMA_TOWER if is_gemma(model) else QWEN_TOWER
    assert trained(peft) == {layer for name in expected for layer in of_tower.get(name, {name})}
    assert not any("merger" in name or "embed_vision" in name for name, p in peft.named_parameters() if p.requires_grad)


def test_a_regular_expression_names_the_vision_layers_itself(model):
    with pytest.raises(ValueError, match="regular expression"):
        adapted(model, finetune_vision_layers=True, target_modules=".*q_proj")
    expression, layer = r".*visual\.blocks\.\d+\.attn\.qkv", "attn.qkv"
    if is_gemma(model):
        layer = "self_attn.q_proj.linear"
        expression = r".*vision_tower\.encoder\.layers\.\d+\." + re.escape(layer)
    peft = adapted(model, target_modules=expression)
    assert trained(peft) == {layer} and _vision.trains(peft)


@pytest.mark.parametrize("checkpointing", [False, True, 1, "selective"])
@pytest.mark.parametrize("language", [False, True])
def test_the_vision_layers_learn(model, processor, data, tmp_path, checkpointing, language):
    peft = adapted(model, finetune_vision_layers=True, finetune_language_layers=language,
                   use_gradient_checkpointing=checkpointing)
    before = {name: p.detach().clone() for name, p in peft.named_parameters()}
    pictures = data.select([0, 1, 3])
    trainer(peft, processor, pictures, tmp_path, max_steps=2, learning_rate=0.1).train()
    changed = {name for name, p in peft.named_parameters() if not torch.equal(p, before[name])}
    assert all("lora_" in name for name in changed)
    assert {in_block(name)[0] for name in changed if in_tower(name)} == {0, 1}
    assert any("language_model" in name for name in changed) is language


def test_recomputing_the_tower_s_blocks_gives_the_same_gradients(model, processor, data, tmp_path):
    peft = adapted(model, finetune_vision_layers=True)
    for name, p in peft.named_parameters():
        if "lora_B" in name:
            p.data.normal_(std=0.1)
    batch = trainer(peft, processor, data, tmp_path).data_collator([data[0], data[1]])
    peft.train()
    runs = []

    def gradients(layout):
        _checkpointing.set_checkpointed(peft, layout)
        runs.clear()
        peft.zero_grad()
        peft(**batch).loss.backward()
        return {name: p.grad.clone() for name, p in peft.named_parameters() if p.grad is not None}, len(runs)

    norm = next(m for name, m in _vision.blocks(peft)[0].named_modules() if "norm" in name)
    norm.register_forward_hook(lambda *_: runs.append(1))
    kept, once = gradients(_checkpointing.Recompute(0, 0, tower=0))
    recomputed, twice = gradients(_checkpointing.Recompute(0, 0, tower=1))
    assert (once, twice) == (1, 2) and any(map(in_tower, kept))
    assert kept.keys() == recomputed.keys()
    for name in kept:
        torch.testing.assert_close(recomputed[name], kept[name])


def test_the_tower_s_blocks_are_laid_out_beside_the_layers(model):
    def flags(peft):
        return [block.gradient_checkpointing for block in _vision.blocks(peft)]

    peft = adapted(model, finetune_vision_layers=True)
    assert flags(peft) == [False, False]
    _checkpointing.set_checkpointed(peft, _checkpointing.Recompute(0, 0, tower=1))
    assert flags(peft) == [True, False] and _checkpointing.kinds(peft) == ["none", "none"]
    # Without a number of blocks, they recompute when a layer does
    _checkpointing.set_checkpointed(peft, 1)
    assert flags(peft) == [True, True] and _checkpointing.kinds(peft) == ["whole", "none"]
    _checkpointing.set_checkpointed(peft, 0)
    assert flags(peft) == [False, False]


def test_a_frozen_tower_s_blocks_are_never_recomputed(model):
    peft = adapted(model, use_gradient_checkpointing=1)
    assert not any(block.gradient_checkpointing for block in _vision.blocks(peft))


def test_the_images_measured_are_the_most_a_micro_batch_can_hold(model):
    assert _vision.most_image_tokens([[4], [6, 2], [], [7]], 2) == (6, 2, 7)
    out = _vision.tower(model)(**_vision.tower_inputs(model, (6, 2, 7)))
    # One feature for each token: Qwen's merger is part of its tower, Gemma's tower ends in its pooler
    assert (out.last_hidden_state if is_gemma(model) else out.pooler_output).shape[0] == 15


def test_image_tokens_are_those_of_each_image(model, processor, data):
    lengths, tokens = _vision.example_tokens(data, processor)
    assert lengths == _vision.example_lengths(data, processor)
    read = _vision.tower_tokens(processor, tokens)
    if is_gemma(model):
        # Each image is scaled to at most 70 tokens of 48 x 48 pixels, its sides kept in proportion, and padded to 70:
        # 6 x 10, 11 x 5 and 8 x 8, no image, and 4 x 16
        assert tokens == [[60], [55, 64], [], [64]] and read == [[70], [70, 70], [], [70]]
    else:
        # 32 x 32 pixels a token: 64 x 96, then 128 x 64 and 32 x 32, no image, and 128 x 32 turned
        assert tokens == [[6], [8, 1], [], [4]] and read == tokens


GIB = 2**30


def layouts(free, per_layer=GIB, per_block=GIB, block_times=(0.010, 0.014)):
    figures = _checkpointing.Figures(None, 0, per_layer, None, {"none": 0.030, "whole": 0.040}, 4)
    tower = _checkpointing.TowerFigures(100, GIB, per_block, dict(zip(("none", "whole"), block_times)), 4)
    return _checkpointing.choose_with_tower(free, GIB, figures, tower)


def test_the_two_layouts_are_chosen_together():
    # 1 GiB of margin and 1 the tower holds at the least; 4 layers and 4 blocks of 1 GiB
    assert layouts(10 * GIB) == _checkpointing.Recompute(0, 0, tower=0)
    # 3 GiB short: a block recomputed costs 4 ms, a layer 10
    assert layouts(7 * GIB) == _checkpointing.Recompute(0, 0, tower=3)
    # A block slower to recompute than a layer: the layers give way first
    assert layouts(7 * GIB, block_times=(0.010, 0.030)) == _checkpointing.Recompute(3, 0, tower=0)
    # Every block recomputed and still 1 GiB short
    assert layouts(5 * GIB) == _checkpointing.Recompute(1, 0, tower=4)
    # Nothing fits: everything recomputes
    assert layouts(GIB) == _checkpointing.Recompute(4, 0, tower=4)


def test_vision_layers_need_images(model, processor, data, tmp_path):
    peft = adapted(model, finetune_vision_layers=True)
    with pytest.raises(ValueError, match="no column of images"):
        trainer(peft, processor, data.remove_columns("images"), tmp_path)


def test_several_processes_need_an_image_in_every_example(model, processor, data, tmp_path, monkeypatch):
    peft = adapted(model, finetune_vision_layers=True)
    args = trainer(peft, processor, data, tmp_path).args
    from trl import SFTTrainer

    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="1 examples have none"):
        SFTTrainer(model=peft, args=args, train_dataset=data, processing_class=processor)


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


@pytest.mark.parametrize("vision", [False, True])
def test_the_merged_model_keeps_the_tower_and_the_checkpoint_s_names(model, processor, data, tmp_path, vision):
    from transformers import AutoModelForImageTextToText

    peft = adapted(model, finetune_vision_layers=vision).eval()
    for name, p in peft.named_parameters():
        if "lora_B" in name:
            p.data.normal_(std=0.1)
    batch = trainer(peft, processor, data, tmp_path / "out", padding_free=False).data_collator([data[1]])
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
    from transformers import Gemma4Config, LlamaConfig

    with pytest.raises(NotImplementedError, match="qwen3_5, gemma4"):
        _vision.check_family(LlamaConfig())
    _vision.check_family(Gemma4Config())
    with pytest.raises(NotImplementedError, match="use_bidirectional_attention"):
        _vision.check_family(Gemma4Config(text_config={"use_bidirectional_attention": "vision"}))


def test_the_tower_stays_in_16_bits(model):
    names = _vision.modules_in_16_bits(model.config)
    assert names == (["model.vision_tower", "model.embed_vision"] if is_gemma(model) else ["model.visual"])
    assert _vision.outside_4_bits(model) == {m for name in names for m in model.get_submodule(name).modules()}


MARKED = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['role'] == 'assistant' %}{% generation %}{% for part in m['content'] %}{{ part['text'] }}{% endfor %}"
    "<|im_end|>{% endgeneration %}\n{% else %}{% for part in m['content'] %}{% if part['type'] == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part['text'] }}{% endif %}{% endfor %}<|im_end|>\n"
    "{% endif %}{% endfor %}"
)


def make_job(model, processor, data, output, recipe=None, overrides=None, **fields):
    from meepsquared import Overrides, Recipe, TrainingJob

    processor.chat_template = processor.tokenizer.chat_template = written_for(MARKED, processor)
    return TrainingJob(model=model, tokenizer=processor, data=data, output=str(output), report_to="none",
                       recipe=Recipe(**{"effective_batch": 2, "optimizer": "adamw_torch", "max_length": 256,
                                        "learning_rate": 0.1, "warmup_steps": 0, **(recipe or {})}),
                       overrides=Overrides(**{"micro_batch": 2, "checkpointed_layers": 0, **(overrides or {})}),
                       **{"steps": 2, **fields})


def test_a_job_trains_on_images(model, processor, data, tmp_path):
    job = make_job(model, processor, data, tmp_path, timed_steps=1)
    plan = job.plan()
    assert plan["data"].text == "a datasets.Dataset: 4 rows of conversations (messages) with images"
    assert "none longer than 256 tokens" in plan["data_checks"].text
    assert plan["vision_layers"].value is False and plan["padding_free"].value is True
    assert plan.seconds_per_step > 0
    assert job.trainer().data_collator.collator.max_length is None
    before = {name: p.detach().clone() for name, p in job.trainer().model.named_parameters()}
    result = job.train()
    changed = {name for name, p in job.trainer().model.named_parameters() if not torch.equal(p, before[name])}
    assert result.steps == 2 and changed and not any(map(in_tower, changed))
    result.save(tmp_path / "adapter")
    assert (tmp_path / "adapter" / "adapter_config.json").exists()


@pytest.mark.parametrize("vision_layers, padding_free", [(False, True), (True, True), (False, False)])
def test_a_job_batches_images_by_tokens(model, processor, data, tmp_path, vision_layers, padding_free):
    """Two updates of 64 tokens: each micro-batch holds as many examples as fit, their images counted."""
    lengths = _vision.example_lengths(data, processor)
    budget = max(lengths) + min(lengths)
    job = make_job(model, processor, data.select([0, 1, 3]) if vision_layers else data, tmp_path, timed_steps=1,
                   recipe={"effective_batch": None, "tokens_per_update": budget, "vision_layers": vision_layers},
                   overrides={"micro_batch": 1, "padding_free": padding_free})
    plan = job.plan()
    assert plan["tokens_per_update"].value == budget and plan["padding_free"].value is padding_free
    trainer = job.trainer()
    counted = trainer.train_dataset[_vision.TOKENS]
    if padding_free:
        assert all(len(batch) == 1 or sum(counted[i] for i in batch) <= budget
                   for batch in trainer._meepsquared_layout.trained)
    assert job.train().steps == 2


def test_a_job_counts_the_loss_on_the_answers_only(model, processor, data, tmp_path):
    job = make_job(model, processor, data, tmp_path)
    assert "assistant-only loss" in job.plan()["answers_only"].text
    trainer = job.trainer()
    rows = trainer.train_dataset
    for index in range(len(rows)):
        labels = trainer.data_collator([rows[index]])["labels"][0]
        read = processor.tokenizer.decode(labels[labels != -100])
        assert read.split() == rows[index]["messages"][1]["content"].split() + ["<|im_end|>"]


def test_a_job_trains_the_vision_layers(model, processor, data, tmp_path):
    job = make_job(model, processor, data.select([0, 1, 3]), tmp_path, recipe={"vision_layers": True}, timed_steps=1)
    plan = job.plan()
    assert plan["vision_layers"].value is True and plan["vision_blocks"].text == "0 of 2 vision blocks recompute"
    before = {name: p.detach().clone() for name, p in job.trainer().model.named_parameters()}
    job.train()
    changed = {name for name, p in job.trainer().model.named_parameters() if not torch.equal(p, before[name])}
    assert any(map(in_tower, changed)) and any("language_model" in name for name in changed)


def test_a_job_lays_out_the_vision_blocks_with_the_layers(model, processor, data, tmp_path, monkeypatch):
    from meepsquared import job as job_module

    times = {"none": 0.030, "whole": 0.040}
    measured = []

    def measure_tower(peft, tokens):
        measured.append(tokens)
        return _checkpointing.TowerFigures(sum(tokens), GIB, GIB, {"none": 0.010, "whole": 0.014}, 2)

    monkeypatch.setattr(_checkpointing, "measure_tower", measure_tower)
    monkeypatch.setattr(job_module, "_measure", lambda peft, shape: (0, GIB, 6.5 * GIB, 16 * GIB))
    monkeypatch.setattr(job_module, "_measure_figures",
                        lambda peft, shape, *_: _checkpointing.Figures(shape, 0, GIB, None, times, 2))
    monkeypatch.setattr(_checkpointing, "margin", lambda device, free, total: 2 * GIB)
    monkeypatch.setattr(_checkpointing, "trainable_bytes", lambda peft, optimizer: 0)
    job = make_job(model, processor, data.select([0, 1, 3]), tmp_path, recipe={"vision_layers": True},
                   overrides={"micro_batch": None, "checkpointed_layers": None})
    plan = job.plan()
    # 4.5 GiB beyond the margin, 1 held by the tower at least: 3 of the 4 GiB of layers and blocks are kept
    assert plan["checkpointed_layers"].value == 0 and plan["vision_blocks"].value == 1
    assert [b.gradient_checkpointing for b in _vision.blocks(job.trainer().model)] == [True, False]
    trained = job.trainer()._meepsquared_layout.trained
    tokens = _vision.tower_tokens(processor, _vision.example_tokens(data.select([0, 1, 3]), processor)[1])
    assert sum(measured[0]) == max(sum(sum(tokens[i]) for i in batch) for batch in trained)


def test_a_job_evaluates_on_images(model, processor, data, tmp_path):
    job = make_job(model, processor, data, tmp_path, eval_share=0.25, eval_every=1, timed_steps=1)
    assert "1 of them held out" in job.plan()["data"].text
    assert [e["step"] for e in job.train().evaluations] == [1, 2]


def test_a_job_on_prompt_and_completion_pairs_with_images(model, processor, data, tmp_path):
    pairs = data.map(lambda row: {"prompt": row["messages"][:1], "completion": row["messages"][1:]},
                     remove_columns=["messages"])
    job = make_job(model, processor, pairs, tmp_path, steps=1, timed_steps=1)
    assert "completion-only loss" in job.plan()["answers_only"].text
    assert job.train().steps == 1


def test_a_job_reads_images_from_parquet_and_finds_its_preprocessing_again(model, processor, data, tmp_path):
    data.to_parquet(tmp_path / "data.parquet")
    first = make_job(model, processor, str(tmp_path / "data.parquet"), tmp_path / "a").preprocess(tmp_path / "cache")
    job = make_job(model, processor, str(tmp_path / "data.parquet"), tmp_path / "b", preprocessed=first.folder)
    assert first.report["images"] == "images" and job.has_images()
    assert make_job(model, processor, str(tmp_path / "data.parquet"), tmp_path / "c").preprocess(
        tmp_path / "cache").found
    job.plan()
    assert job.trainer().train_dataset[0]["images"][0].size == (64, 96)


def test_the_preprocessing_s_key_follows_the_content_of_image_files(tmp_path):
    def named(color):
        Pictures.new("RGB", (32, 32), color).save(tmp_path / "picture.png")
        rows = Dataset.from_dict({"image": [str(tmp_path / "picture.png")], "text": ["the hare"]})
        return _vision.rows_hash(rows.cast_column("image", Image()), ["image", "text"])

    assert named("red") == named("red") != named("blue")


def test_an_evaluation_example_is_the_same_by_its_text_and_its_images(model, processor, data, tmp_path):
    job = make_job(model, processor, data, tmp_path / "a", eval_data=data.select([1]))
    with pytest.raises(ValueError, match="evaluation row 0 is training row 1"):
        job.preprocess(tmp_path / "cache")
    # The same words about another image
    other = Dataset.from_list([{"images": [picture(64, 96, "green")], "messages": data[0]["messages"]}],
                              features=data.features)
    make_job(model, processor, data, tmp_path / "b", eval_data=other).preprocess(tmp_path / "cache")


def test_a_row_without_an_answer_is_left_out_of_a_job_on_images(model, processor, data, tmp_path):
    silent = data.map(lambda row, i: {"messages": row["messages"][:1] if i == 2 else row["messages"]},
                      with_indices=True)
    report = make_job(model, processor, silent, tmp_path).preprocess(tmp_path / "cache").report
    assert report["trained_rows"] == 3 and report["decision"]["value"]["no_answer"] == {"count": 1, "rows": [2]}


@pytest.mark.parametrize("fields, message", [
    ({"recipe": {"max_length": 20}}, "longer than 20 tokens.*raise recipe.max_length"),
    ({"method": "fp8"}, "'lora' or 'qlora'"),
    ({"milestones": 0.5, "milestone_eval": "rows.jsonl", "milestone_scorer": "json:dumps"}, "questions of text"),
])
def test_what_a_job_on_images_refuses(model, processor, data, tmp_path, fields, message):
    with pytest.raises((ValueError, NotImplementedError), match=message):
        make_job(model, processor, data, tmp_path, **fields).plan()


def test_a_job_on_images_needs_the_vision_tower_and_the_processor(model, tiny_model, processor, data, tmp_path):
    with pytest.raises(ValueError, match="without its vision tower"):
        make_job(tiny_model, processor, data, tmp_path).plan()
    job = make_job(model, processor, data, tmp_path)
    job.tokenizer = processor.tokenizer
    with pytest.raises(ValueError, match="take the model's processor"):
        job.plan()
    with pytest.raises(ValueError, match="no column of images"):
        make_job(model, processor, data.remove_columns("images"), tmp_path, recipe={"vision_layers": True}).plan()
    names = data.remove_columns("images").add_column("images", ["a.png"] * 4)
    with pytest.raises(ValueError, match="not images"):
        make_job(model, processor, names, tmp_path).plan()


def test_the_batch_timed_holds_the_most_images_at_the_longest_length(model, processor, data, tmp_path):
    lengths, tokens = _vision.example_tokens(data, processor)
    batches = [[0, 2], [1, 3]]
    shapes = _checkpointing.batch_shapes(batches, lengths, False)
    largest = _checkpointing.Shape(2, max(s.length for s in shapes) + 5)
    batch = _vision.timed_batch(data, batches, shapes, largest, tokens, bound=True)
    assert batch.indices == (1, 3) and batch.tokens == largest.tokens
    laid, padding = both_collators(model, processor, data, tmp_path)
    inputs = batch.inputs(padding, "cpu")
    assert inputs["input_ids"].shape == inputs["labels"].shape == (2, largest.length)
    assert (inputs["labels"][:, -5:] == -100).all() and (inputs["attention_mask"][:, -5:] == 0).all()
    assert model(**inputs).loss.isfinite()
    # Laid end to end, the micro-batch with the most images is padded to the tokens of the longest one
    shapes = _checkpointing.batch_shapes(batches, lengths, True)
    longer = _checkpointing.Shape(1, max(s.length for s in shapes) + 5, (1,))
    batch = _vision.timed_batch(data, batches, shapes, longer, tokens, bound=True)
    inputs = batch.inputs(laid, "cpu")
    assert batch.indices == (1, 3) and inputs["input_ids"].shape == inputs["labels"].shape == (1, longer.length)
    assert inputs["position_ids"][0, -5:].tolist()[-1] >= 4 and (inputs["labels"][:, -5:] == -100).all()
    assert model(**inputs).loss.isfinite()


def test_a_vision_tower_is_estimated_in_16_bits(model):
    from meepsquared import _fit

    shape = _fit.shape(model, ["q_proj"], vision=True)
    tower = sum(p.numel() for p in _vision.tower(model).parameters())
    assert shape.other >= tower and shape.linear + shape.other == sum(p.numel() for p in model.parameters())
