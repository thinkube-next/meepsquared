# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""DPO: TRL's loss and gradients from packed batches, the reference of a new and of a trained adapter, the layers'
layout after the reference pass, and a training job on pairs of answers."""

import math

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from trl import DPOConfig, DPOTrainer

import meepsquared as m2
from meepsquared import MeepLanguageModel, _checkpointing, _compile, _preference
from meepsquared.job import TrainingJob

from conftest import CHATML
from test_sessions import make_model

PAIRS = Dataset.from_dict({
    "prompt": ["the hare", "the sloth", "and the sloth", "the hare and the sloth"],
    "chosen": [" runs fast", " sleeps", " sleeps and sleeps", " runs"],
    "rejected": [" sleeps", " runs fast and fast", " runs", " sleeps fast and sleeps"]})


def trainer(model, tokenizer, tmp_path, data=PAIRS, **config):
    args = DPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to=[], max_steps=1,
                     per_device_train_batch_size=2, **config)
    return DPOTrainer(model=model, args=args, train_dataset=data, processing_class=tokenizer)


def adapted(checkpointing=False):
    torch.manual_seed(1)
    return MeepLanguageModel.get_peft_model(make_model(), r=4, use_gradient_checkpointing=checkpointing)


def plain(like):
    """The same model and adapter without meepsquared, for TRL's own trainer."""
    base = make_model()
    del base._meepsquared
    config = like.peft_config["default"]
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=config.lora_alpha, lora_dropout=0.0,
                                            target_modules=config.target_modules, task_type="CAUSAL_LM"))
    copy_adapter(like, model)
    return model


def copy_adapter(source, target):
    values = {name: p for name, p in source.named_parameters() if ".default." in name}
    found = {name: p for name, p in target.named_parameters() if ".default." in name}
    assert values and set(values) == set(found)
    with torch.no_grad():
        for name, parameter in found.items():
            parameter.copy_(values[name])


def move(model):
    """The adapter changed, as after some steps."""
    torch.manual_seed(2)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B.default." in name:
                parameter.normal_(0, 0.2)


def loss_and_gradients(t):
    batch = t.data_collator([t.train_dataset[i] for i in range(len(t.train_dataset))])
    t.model.train()
    t.model.zero_grad(set_to_none=True)
    loss = t.compute_loss(t.model, batch)
    loss.backward()
    return loss.item(), {name: p.grad.clone() for name, p in t.model.named_parameters() if p.grad is not None}


def assert_the_same(ours, trls):
    loss, gradients = loss_and_gradients(ours)
    expected, expected_gradients = loss_and_gradients(trls)
    assert loss == pytest.approx(expected, rel=1e-5) and loss != pytest.approx(math.log(2), rel=1e-4)
    assert set(gradients) == set(expected_gradients) and gradients
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, expected_gradients[name], rtol=1e-4, atol=1e-6)
    metrics, expected_metrics = ours._metrics["train"], trls._metrics["train"]
    assert set(metrics) == set(expected_metrics)
    for name, values in metrics.items():
        assert values == pytest.approx(expected_metrics[name], rel=1e-4, abs=1e-5), name


@pytest.mark.parametrize("padding_free", [True, False])
def test_the_loss_and_the_gradients_are_trls(tokenizer, tmp_path, padding_free):
    model = adapted()
    other = plain(model)
    ours = trainer(model, tokenizer, tmp_path, padding_free=padding_free)
    trls = trainer(other, tokenizer, tmp_path)
    assert ours.args.padding_free is padding_free
    # A new adapter's reference is the base model; TRL keeps a copy of the adapter for it
    assert "ref" not in model.peft_config and "ref" in other.peft_config
    move(model)
    copy_adapter(model, other)
    assert_the_same(ours, trls)


def test_a_trained_adapter_keeps_its_copy_as_the_reference(tokenizer, tmp_path):
    model = adapted()
    move(model)
    other = plain(model)
    ours, trls = trainer(model, tokenizer, tmp_path), trainer(other, tokenizer, tmp_path)
    assert "ref" in model.peft_config
    with torch.no_grad():
        for m in (model, other):
            for name, parameter in m.named_parameters():
                if ".lora_B.default." in name:
                    parameter.mul_(1.5)
    assert_the_same(ours, trls)


def test_the_batches_are_packed_where_the_model_can(tokenizer, tmp_path):
    model = adapted()
    t = trainer(model, tokenizer, tmp_path)
    assert t.args.padding_free is True
    shapes = []
    layer = model.get_base_model().model.layers[0]
    layer.register_forward_pre_hook(lambda module, args: shapes.append(tuple(args[0].shape[:2])))
    batch = t.data_collator([t.train_dataset[i] for i in range(2)])
    t.compute_loss(model, batch)
    # The model that trains, then the reference: the real tokens of the four sequences in one row
    assert shapes == [(1, int(batch["attention_mask"].sum()))] * 2 and batch["input_ids"].shape[0] == 4
    refused = make_model()
    refused._meepsquared = {"padding_free": False, "padding_free_reason": "a test", "liger": False}
    refused = MeepLanguageModel.get_peft_model(refused, r=4, use_gradient_checkpointing=False)
    assert trainer(refused, tokenizer, tmp_path).args.padding_free is False
    with pytest.raises(ValueError, match="cannot train padding-free: a test"):
        trainer(refused, tokenizer, tmp_path, padding_free=True)


@pytest.mark.parametrize("name", ["fp8", "nvfp4", "split"])
def test_what_dpo_does_not_train_is_refused(tokenizer, tmp_path, name):
    model = adapted()
    model.get_base_model()._meepsquared[name] = True
    with pytest.raises(NotImplementedError, match="DPO does not train"):
        trainer(model, tokenizer, tmp_path)


def test_the_reference_pass_keeps_the_layers_layout(tokenizer, tmp_path):
    model = adapted(checkpointing=1)
    t = trainer(model, tokenizer, tmp_path)
    assert _checkpointing.kinds(model) == ["whole", "none"]
    loss_and_gradients(t)
    assert _checkpointing.kinds(model) == ["whole", "none"]


@pytest.mark.parametrize("padding_free", [True, False])
def test_the_reference_runs_the_compiled_layers_that_train(tokenizer, tmp_path, padding_free):
    """A pass without gradients would run another compiled version of the layers, which rounds differently."""
    model = adapted()
    t = trainer(model, tokenizer, tmp_path, padding_free=padding_free)
    move(model)
    expected, expected_gradients = loss_and_gradients(t)
    seen = []
    layer = _checkpointing.layers(model)[0]
    layer.register_forward_hook(lambda module, args, out: seen.append(torch.is_grad_enabled()))
    try:
        _compile.apply(model, backend="aot_eager_decomp_partition", passes=2)
        loss, gradients = loss_and_gradients(t)
        # The model that trains, then the reference
        assert seen == [True, True]
        assert loss == pytest.approx(expected, rel=1e-5)
        for name, gradient in gradients.items():
            torch.testing.assert_close(gradient, expected_gradients[name], rtol=1e-4, atol=1e-6)
        # An evaluation has no gradients in either pass
        seen.clear()
        model.eval()
        with torch.no_grad():
            t.compute_loss(model, t.data_collator([t.train_dataset[0]]))
        assert seen == [False, False]
    finally:
        _compile.uncompiled(model)


def test_every_trainer_with_a_reference_pass_keeps_the_layout():
    from trl.trainer import dpo_trainer, grpo_trainer, kto_trainer

    model = adapted(checkpointing=1)
    for module in (dpo_trainer, grpo_trainer, kto_trainer):
        with module.disable_gradient_checkpointing(model, None):
            assert _checkpointing.kinds(model) == ["none", "none"]
        assert _checkpointing.kinds(model) == ["whole", "none"]


def test_the_copy_of_an_adapter_on_the_experts_is_removed(tiny_moe, tokenizer, tmp_path):
    model = MeepLanguageModel.get_peft_model(
        tiny_moe, r=4, use_gradient_checkpointing=False,
        target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    before = {name for name, _ in model.named_parameters()}
    t = trainer(model, tokenizer, tmp_path)
    assert "ref" not in model.peft_config and {name for name, _ in model.named_parameters()} == before
    loss, gradients = loss_and_gradients(t)
    # TRL adds the balance of the experts' load to the loss of a mixture of experts
    balance = t.router_aux_loss_coef * t._metrics["train"]["aux_loss"][0]
    assert balance > 0 and loss - balance == pytest.approx(math.log(2), rel=1e-4)
    assert any("experts" in name for name in gradients)


def test_auto_measures_the_longest_pairs(tokenizer, tmp_path):
    from meepsquared import _trl

    model = adapted()
    t = trainer(model, tokenizer, tmp_path)
    flat = _preference.lengths(t.train_dataset, None)
    # Each prompt with its chosen answer and with its rejected one, an end token after each answer
    assert flat == [5, 4, 4, 7, 7, 5, 7, 10]
    shape, text = _trl.measured_shape(t, "dpo", 1024)
    assert (shape.rows, shape.lengths) == (1, (10, 7, 7, 5))
    assert text.startswith("the data's 2 longest pairs, 29 tokens")
    padded = _preference.longest_pairs(flat, 2, False, 8)
    assert (padded.rows, padded.length) == (4, 16)
    assert _preference.sequences([[0, 2], [1]]) == [[0, 1, 4, 5], [2, 3]]


def test_the_timed_batch_has_the_shape_and_the_answers_share():
    share = _preference.answer_share(Dataset.from_dict({"prompt_ids": [[1] * 6], "chosen_ids": [[1] * 2],
                                                        "rejected_ids": [[1] * 6]}))
    assert share == 0.4
    batch = _preference.inputs_of(share)(_checkpointing.Shape(1, 15, (10, 5)), "cpu")
    assert batch["attention_mask"].sum(1).tolist() == [10, 5]
    assert batch["completion_mask"].sum(1).tolist() == [4, 2]
    batch = _preference.inputs_of(share)(_checkpointing.Shape(4, 10), "cpu")
    assert batch["input_ids"].shape == (4, 10) and batch["completion_mask"].sum(1).tolist() == [4] * 4


def make_job(tokenizer, output, data=PAIRS, recipe=None, **fields):
    return TrainingJob(model=make_model(), tokenizer=tokenizer, data=data, task="dpo", output=str(output),
                       recipe=m2.Recipe(**{"effective_batch": 2, "optimizer": "adamw_torch", **(recipe or {})}),
                       overrides=m2.Overrides(micro_batch=1, checkpointed_layers=0), **fields)


def test_a_job_learns_the_preference(tokenizer, tmp_path):
    job = make_job(tokenizer, tmp_path / "out", steps=30, recipe={"learning_rate": 5e-3, "beta": 0.5}, timed_steps=1)
    plan = job.plan()
    assert plan["beta"].value == 0.5 and plan["beta"].by == "user" and plan["beta"].auto_value == 0.1
    assert plan["learning_rate"].auto_value == 5e-6
    assert plan["effective_batch"].text == "2 pairs per update"
    assert plan["padding_free"].value is True and plan["accumulation"].value == 2
    assert plan["data"].text == "a datasets.Dataset: 4 rows of preference pairs (chosen, rejected)"
    assert plan["data_checks"].text == ("4 pairs render; 0 with an answer cut at 1024 tokens; 0 whose prompt leaves "
                                        "an answer no token and 0 with two answers alike, left out")
    assert plan.seconds_per_step > 0 and "DPO" in str(plan)
    t = job.trainer()
    assert t.args.beta == 0.5 and set(t.train_dataset.column_names) == set(_preference.IDS)
    result = job.train()
    assert result.steps == 30
    margins = [entry["rewards/margins"] for entry in t.state.log_history if "rewards/margins" in entry]
    losses = [entry["loss"] for entry in t.state.log_history if "loss" in entry]
    assert losses[0] == pytest.approx(math.log(2), rel=1e-3) and losses[-1] < losses[0] / 2
    assert margins[-1] > 1
    result.save(tmp_path / "adapter")
    assert (tmp_path / "adapter" / "adapter_config.json").exists()


def test_a_job_evaluates_on_pairs_held_out(tokenizer, tmp_path):
    job = make_job(tokenizer, tmp_path / "out", steps=2, eval_share=0.25, eval_every=1)
    result = job.train()
    assert [entry["step"] for entry in result.evaluations] == [1, 2]
    assert all(entry["eval_loss"] > 0 for entry in result.evaluations)
    assert len(job.trainer().train_dataset) == 3
    with pytest.raises(ValueError, match="evaluation examples are training examples"):
        make_job(tokenizer, tmp_path / "same", steps=2, eval_data=PAIRS.select([1])).plan()


def test_pairs_that_teach_nothing_are_left_out(tokenizer, tmp_path):
    data = Dataset.from_dict({
        "prompt": ["the hare", "the sloth", "the hare and the sloth and the hare", "the sloth"],
        "chosen": [" runs", " sleeps", " runs", " runs fast and fast and fast"],
        "rejected": [" sleeps", " sleeps", " sleeps", " sleeps"]})
    outcome = make_job(tokenizer, tmp_path / "a", data, {"max_length": 6}, steps=1).preprocess(tmp_path / "cache")
    value = outcome.report["decision"]["value"]
    assert value["same_answers"] == {"count": 1, "rows": [1]} and value["no_answer"] == {"count": 1, "rows": [2]}
    assert value["answers_cut"]["rows"] == [2, 3] and outcome.report["trained_rows"] == 2
    kept = Dataset.load_from_disk(f"{outcome.folder}/train")
    assert _preference.lengths(kept, None) == [4, 4, 6, 4]
    with pytest.raises(ValueError, match="more than max_cut_share"):
        make_job(tokenizer, tmp_path / "b", data, {"max_length": 6, "max_cut_share": 0.1},
                 steps=1).preprocess(tmp_path / "other")


def test_conversations_with_the_prompt_in_each_answer(chat_tokenizer, tmp_path):
    def talk(answer):
        return [{"role": "user", "content": "the hare"}, {"role": "assistant", "content": answer}]

    tokenizer = chat_tokenizer(CHATML)
    both = {"chosen": [talk("runs fast")], "rejected": [talk("sleeps")]}
    apart = {"prompt": [talk("")[:1]], "chosen": [talk("runs fast")[1:]], "rejected": [talk("sleeps")[1:]]}
    rows = []
    for index, columns in enumerate((both, {"prompt": ["the hare"], **both}, apart)):
        folder = make_job(tokenizer, tmp_path / str(index), Dataset.from_dict(columns),
                          steps=1).preprocess(tmp_path / f"cache-{index}").folder
        rows.append(Dataset.load_from_disk(f"{folder}/train")[0])
    assert rows[0] == rows[1] == rows[2]
    assert tokenizer.decode(rows[0]["chosen_ids"]).split()[:2] == ["runs", "fast"]


@pytest.mark.parametrize("columns, message", [
    ({"prompt": ["the hare"], "completion": [" runs"]}, "DPO takes 'chosen' and 'rejected'"),
    ({"chosen": [" runs"], "rejected": ["sleeps"]}, "pairs without a prompt"),
    ({"prompt": ["the hare"], "chosen": [" runs"], "rejected": [" runs"]}, "no pair has two different answers"),
    ({"prompt": ["the hare"], "chosen": [" runs"], "rejected": [[{"role": "assistant", "content": "runs"}]]},
     "both conversations or both text"),
])
def test_data_that_holds_no_pairs_is_refused(tokenizer, tmp_path, columns, message):
    with pytest.raises(ValueError, match=message):
        make_job(tokenizer, tmp_path / "out", Dataset.from_dict(columns), steps=1).preprocess(tmp_path / "cache")


def test_dpo_does_not_train_the_formats_it_cannot():
    with pytest.raises(NotImplementedError, match="DPO trains with 'lora' or 'qlora'"):
        TrainingJob(model="m", data="d", task="dpo", method="fp8")
