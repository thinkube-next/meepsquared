# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""DPO on images, on the CPU: TRL's loss and gradients with the images read once and the batches packed, and training
jobs, on the random Qwen 3.5 and Gemma 4 of test_vision."""

import pytest
import torch

pytest.importorskip("PIL")
pytest.importorskip("torchvision")

from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from trl import DPOConfig, DPOTrainer, KTOConfig, KTOTrainer  # noqa: E402

from meepsquared import _checkpointing, _preference, _vision  # noqa: E402

from test_preference import assert_the_same, copy_adapter, move  # noqa: E402
from test_vision import (adapted, data, gemma_processor, in_tower, make_job, model, picture,  # noqa: E402
                         processor, qwen_processor, tiny_gemma, tiny_qwen)

REJECTED = ["sleeps and sleeps", "runs", "sleeps fast", "sloth"]


@pytest.fixture
def pairs(data):
    """The conversations of test_vision with a second, rejected answer; the third row has no image."""
    return data.map(lambda row, i: {"prompt": row["messages"][:1], "chosen": row["messages"][1:],
                                    "rejected": [{"role": "assistant", "content": REJECTED[i]}]},
                    with_indices=True, remove_columns=["messages"])


def trainer(model, processor, pairs, tmp_path, collator=None, **config):
    args = DPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to=[], save_strategy="no",
                     **{"max_steps": 1, "per_device_train_batch_size": 2, "max_length": None, **config})
    return DPOTrainer(model=model, args=args, train_dataset=pairs, processing_class=processor, data_collator=collator)


def plain(like, processor):
    """The same model and adapter without meepsquared, for TRL's own trainer."""
    base = (tiny_qwen(processor, layer_types=["full_attention"] * 2) if processor.image_token == "<|image_pad|>"
            else tiny_gemma(processor))
    del base._meepsquared
    config = like.peft_config["default"]
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=config.lora_alpha, lora_dropout=0.0,
                                            target_modules=config.target_modules, task_type="CAUSAL_LM"))
    copy_adapter(like, model)
    return model


@pytest.mark.parametrize("vision_layers", [False, True])
@pytest.mark.parametrize("padding_free", [True, False])
def test_the_loss_and_the_gradients_are_trls(model, processor, pairs, tmp_path, padding_free,
                                             vision_layers):
    peft = adapted(model, finetune_vision_layers=vision_layers)
    other = plain(peft, processor)
    ours = trainer(peft, processor, pairs, tmp_path, padding_free=padding_free)
    trls = trainer(other, processor, pairs, tmp_path)
    assert ours.args.padding_free is padding_free
    move(peft)
    copy_adapter(peft, other)
    read = {}
    for name, m in (("ours", model), ("trls", other)):
        _vision.tower(m).register_forward_pre_hook(
            lambda module, args, kwargs, name=name: read.setdefault(name, []).append(
                len(args[0] if args else kwargs["pixel_values"])), with_kwargs=True)
    assert_the_same(ours, trls)
    # The model that trains, then the reference: each reads an image once, where TRL's reads it for each answer
    assert len(read["ours"]) == 2 and [2 * n for n in read["ours"]] == read["trls"]
    assert any(in_tower(name) and p.grad is not None for name, p in peft.named_parameters()) is vision_layers


def test_pairs_without_images_train_too(model, processor, pairs, tmp_path):
    peft = adapted(model)
    t = trainer(peft, processor, pairs, tmp_path)
    loss = t.compute_loss(peft, t.data_collator([pairs[2]]))
    loss.backward()
    assert loss.item() == pytest.approx(torch.log(torch.tensor(2.0)).item(), rel=1e-4)


def test_the_batches_are_packed(model, processor, pairs, tmp_path):
    peft = adapted(model)
    t = trainer(peft, processor, pairs, tmp_path)
    assert t.args.padding_free is True and t.args.max_length is None
    shapes = []
    layer = _checkpointing.layers(peft)[0]
    layer.register_forward_pre_hook(
        lambda module, args, kwargs: shapes.append(tuple((args[0] if args else kwargs["hidden_states"]).shape[:2])),
        with_kwargs=True)
    batch = t.data_collator([pairs[0], pairs[1]])
    t.compute_loss(peft, batch)
    assert shapes == [(1, int(batch["attention_mask"].sum()))] * 2 and batch["input_ids"].shape[0] == 4


def test_the_lengths_are_the_tokens_the_collator_makes(model, processor, pairs, tmp_path):
    t = trainer(adapted(model), processor, pairs, tmp_path)
    lengths, image_tokens = _vision.example_tokens(pairs, processor)
    collated = [n for i in range(len(pairs)) for n in t.data_collator([pairs[i]])["attention_mask"].sum(1).tolist()]
    assert lengths == collated and [len(held) for held in image_tokens] == [1, 2, 0, 1]


def test_a_pair_too_long_is_refused_and_named(model, processor, pairs, tmp_path):
    lengths = _vision.example_lengths(pairs, processor)
    model.max_seq_length = max(lengths) - 1
    row = lengths.index(max(lengths)) // 2
    with pytest.raises(ValueError, match=rf"of the 4 examples.*first rows are \[{row}"):
        trainer(adapted(model), processor, pairs, tmp_path)


def test_a_collator_of_the_caller_s_own_keeps_its_batches(model, processor, pairs, tmp_path):
    from trl.trainer.dpo_trainer import DataCollatorForVisionPreference

    own = DataCollatorForVisionPreference(processor)
    with pytest.raises(ValueError, match="takes no data_collator"):
        trainer(adapted(model), processor, pairs, tmp_path, collator=own, padding_free=True)


def test_kto_does_not_train_on_images(model, processor, pairs, tmp_path):
    marked = pairs.map(lambda row: {"completion": row["chosen"], "label": True}, remove_columns=["chosen", "rejected"])
    with pytest.raises(NotImplementedError, match="SFTTrainer and DPOTrainer, not KTOTrainer"):
        KTOTrainer(model=adapted(model), args=KTOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False),
                   train_dataset=marked, processing_class=processor)


def test_the_batch_timed_is_filled_up_to_its_tokens(model, processor, pairs, tmp_path):
    peft = adapted(model)
    t = trainer(peft, processor, pairs, tmp_path)
    lengths, tokens = _vision.example_tokens(pairs, processor)
    batches = [[0, 2], [1, 3]]
    shapes = _checkpointing.batch_shapes(_preference.sequences(batches), lengths, True)
    longer = _checkpointing.Shape(1, max(s.length for s in shapes) + 40, (1,))
    batch = _vision.timed_batch(pairs, batches, shapes, longer, tokens, bound=True)
    inputs = batch.inputs(t.data_collator, "cpu")
    assert batch.indices == (1, 3) and int(inputs["attention_mask"].sum()) == longer.tokens
    # What fills it up is scored by nothing: the loss is the micro-batch's own
    move(peft)
    own = t.compute_loss(peft, t.data_collator([pairs[1], pairs[3]]))
    assert t.compute_loss(peft, inputs).item() == pytest.approx(own.item(), rel=1e-5)


@pytest.mark.parametrize("vision_layers, padding_free", [(False, True), (True, True), (False, False)])
def test_a_job_trains_dpo_on_images(model, processor, pairs, tmp_path, vision_layers, padding_free):
    rows = pairs.select([0, 1, 3]) if vision_layers else pairs
    job = make_job(model, processor, rows, tmp_path, task="dpo", timed_steps=1,
                   recipe={"vision_layers": vision_layers}, overrides={"padding_free": padding_free})
    plan = job.plan()
    assert plan["data"].text.endswith("rows of preference pairs (chosen, rejected) with images")
    assert "none longer than 256 tokens, images counted" in plan["data_checks"].text
    assert plan["padding_free"].value is padding_free and plan.seconds_per_step > 0
    before = {name: p.detach().clone() for name, p in job.trainer().model.named_parameters()}
    result = job.train()
    changed = {name for name, p in job.trainer().model.named_parameters() if not torch.equal(p, before[name])}
    assert result.steps == 2 and any("language_model" in name for name in changed)
    assert any(map(in_tower, changed)) is vision_layers


def test_a_job_evaluates_dpo_on_images(model, processor, pairs, tmp_path):
    job = make_job(model, processor, pairs, tmp_path, task="dpo", eval_share=0.25, eval_every=1, timed_steps=1)
    assert "1 of them held out" in job.plan()["data"].text
    assert [e["step"] for e in job.train().evaluations] == [1, 2]


def test_a_pair_that_teaches_nothing_is_left_out(model, processor, pairs, tmp_path):
    def changed(row, i):
        silent = [{"role": "assistant", "content": ""}]
        return {"rejected": row["chosen"] if i == 1 else silent if i == 2 else row["rejected"]}

    rows = pairs.map(changed, with_indices=True)
    report = make_job(model, processor, rows, tmp_path, task="dpo").preprocess(tmp_path / "cache").report
    value = report["decision"]["value"]
    assert report["trained_rows"] == 2
    assert value["same_answers"] == {"count": 1, "rows": [1]} and value["no_answer"] == {"count": 1, "rows": [2]}


@pytest.mark.parametrize("fields, message", [
    ({"recipe": {"max_length": 20}}, "longer than 20 tokens.*raise recipe.max_length"),
    ({"method": "full"}, "'lora' or 'qlora'"),
])
def test_what_a_dpo_job_on_images_refuses(model, processor, pairs, tmp_path, fields, message):
    with pytest.raises((ValueError, NotImplementedError), match=message):
        make_job(model, processor, pairs, tmp_path, task="dpo", **fields).plan()


def test_a_pair_s_image_column_may_hold_one_image(processor):
    from datasets import Image

    rows = Dataset.from_list([{"image": picture(64, 96, "red"), "prompt": "the hare", "chosen": "runs",
                               "rejected": "sleeps"}]).cast_column("image", Image())
    lengths, image_tokens = _vision.example_tokens(
        rows.map(lambda row: {"prompt": processor.image_token + " the hare"}), processor)
    assert len(lengths) == 2 and len(image_tokens[0]) == 1
