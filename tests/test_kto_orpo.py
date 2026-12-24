# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""KTO and ORPO: TRL's losses and gradients from packed batches and from tokens prepared ahead, KTO's mismatched
answers, and training jobs on pairs and on single answers."""

import pytest
import torch
from datasets import Dataset
from trl import KTOConfig, KTOTrainer
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

import meepsquared as m2
from meepsquared import MeepLanguageModel, _checkpointing, _compile, _preference, _trl
from meepsquared.job import TrainingJob

from test_preference import PAIRS, adapted, copy_adapter, loss_and_gradients, move, plain
from test_sessions import make_model

MARKED = Dataset.from_dict({
    "prompt": ["the hare", "the sloth", "and the sloth", "the hare and the sloth"],
    "completion": [" runs fast", " runs", " sleeps and sleeps", " sleeps fast and sleeps"],
    "label": [True, False, True, False]})
CLASSES = {"kto": (KTOTrainer, KTOConfig, MARKED), "orpo": (ORPOTrainer, ORPOConfig, PAIRS)}


def trainer(task, model, tokenizer, tmp_path, data=None, micro=4, **config):
    trainer_cls, config_cls, text = CLASSES[task]
    args = config_cls(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to=[], max_steps=1,
                      per_device_train_batch_size=micro, **config)
    return trainer_cls(model=model, args=args, train_dataset=text if data is None else data,
                       processing_class=tokenizer)


def metrics_of(t) -> dict:
    """What the trainer logged, without the mean logits: TRL's ORPO counts those of the padding too."""
    logged = t._stored_metrics if hasattr(t, "_stored_metrics") else t._metrics
    return {name: values for name, values in logged["train"].items()
            if not (hasattr(t, "_stored_metrics") and name.startswith("logits/"))}


def assert_the_same(ours, trls):
    loss, gradients = loss_and_gradients(ours)
    expected, expected_gradients = loss_and_gradients(trls)
    assert loss == pytest.approx(expected, rel=1e-5)
    assert set(gradients) == set(expected_gradients) and gradients
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, expected_gradients[name], rtol=1e-4, atol=1e-6)
    metrics, expected_metrics = metrics_of(ours), metrics_of(trls)
    assert set(metrics) == set(expected_metrics) and metrics
    for name, values in metrics.items():
        assert values == pytest.approx(expected_metrics[name], rel=1e-4, abs=1e-5), name


@pytest.mark.parametrize("config", [{}, {"padding_free": False}, {"padding_free": False, "pad_to_multiple_of": 8}],
                         ids=["packed", "padded", "to-a-multiple"])
@pytest.mark.parametrize("task", ["kto", "orpo"])
def test_the_loss_and_the_gradients_are_trls(tokenizer, tmp_path, task, config):
    model = adapted()
    other = plain(model)
    ours, trls = trainer(task, model, tokenizer, tmp_path, **config), trainer(task, other, tokenizer, tmp_path)
    assert ours.args.padding_free is config.get("padding_free", True)
    assert "ref" not in model.peft_config
    move(model)
    copy_adapter(model, other)
    seen = []
    layer = model.get_base_model().model.layers[0]
    layer.register_forward_pre_hook(lambda module, args: seen.append(tuple(args[0].shape[:2])))
    assert_the_same(ours, trls)
    # KTO: the mismatched answers and the examples, under the model that trains and under the reference
    assert len(seen) == (4 if task == "kto" else 1)
    if ours.args.padding_free:
        assert all(rows == 1 for rows, _ in seen)
    else:
        assert all(tokens % config.get("pad_to_multiple_of", 1) == 0 for _, tokens in seen)


@pytest.mark.parametrize("task", ["kto", "orpo"])
def test_tokens_prepared_ahead_train_as_the_text_does(tokenizer, tmp_path, task):
    model = adapted()
    move(model)
    text = trainer(task, model, tokenizer, tmp_path)
    if task == "kto":
        tokens = text.train_dataset.select_columns(list(_preference.ANSWER_IDS))
    else:
        tokens = Dataset.from_list([{
            "prompt_ids": row["prompt_input_ids"], "chosen_ids": row["chosen_input_ids"][len(row["prompt_input_ids"]):],
            "rejected_ids": row["rejected_input_ids"][len(row["prompt_input_ids"]):]} for row in text.train_dataset])
    other = adapted()
    copy_adapter(model, other)
    ahead = trainer(task, other, tokenizer, tmp_path, tokens)
    assert ahead.train_dataset.column_names == tokens.column_names and type(ahead.train_dataset) is Dataset
    assert _preference.lengths(ahead.train_dataset, None) == _preference.lengths(text.train_dataset, None)
    batches = [t.data_collator([t.train_dataset[i] for i in range(4)]) for t in (text, ahead)]
    compared = [name for name, value in batches[1].items() if isinstance(value, torch.Tensor)]
    assert compared and (task == "orpo" or "KL_input_ids" in compared)
    for name in compared:
        assert torch.equal(batches[0][name], batches[1][name]), name


def test_each_micro_batch_pairs_its_own_mismatched_answers():
    rows = [{"prompt_ids": [n], "completion_ids": [10 * n], "label": True} for n in (1, 2, 3)]
    paired = _preference.WithMismatched(list)(rows)
    assert [row["KL_completion_ids"] for row in paired] == [[30], [10], [20]]
    assert "KL_completion_ids" not in rows[0]
    # Those the data holds are kept
    assert _preference.WithMismatched(list)(paired[::-1])[0]["KL_completion_ids"] == [20]


def test_ktos_passes_run_the_compiled_layers_that_train(tokenizer, tmp_path):
    model = adapted(checkpointing=1)
    t = trainer("kto", model, tokenizer, tmp_path)
    move(model)
    expected, expected_gradients = loss_and_gradients(t)
    assert _checkpointing.kinds(model) == ["whole", "none"]
    seen = []
    # The second layer is not recomputed in the backward pass, which would run it again
    _checkpointing.layers(model)[1].register_forward_hook(lambda *_: seen.append(torch.is_grad_enabled()))
    try:
        _compile.apply(model, backend="aot_eager_decomp_partition", passes=2)
        loss, gradients = loss_and_gradients(t)
        assert seen == [True] * 4
        assert loss == pytest.approx(expected, rel=1e-5)
        for name, gradient in gradients.items():
            torch.testing.assert_close(gradient, expected_gradients[name], rtol=1e-4, atol=1e-6)
        seen.clear()
        model.eval()
        with torch.no_grad():
            t.compute_loss(model, t.data_collator([t.train_dataset[i] for i in range(2)]))
        assert seen == [False] * 4
    finally:
        _compile.uncompiled(model)


@pytest.mark.parametrize("task", ["kto", "orpo"])
def test_the_experts_balance_is_in_the_loss(tiny_moe, tokenizer, tmp_path, task):
    tiny_moe.config.output_router_logits = True
    model = MeepLanguageModel.get_peft_model(
        tiny_moe, r=4, use_gradient_checkpointing=False,
        target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    t = trainer(task, model, tokenizer, tmp_path)
    assert t.aux_loss_enabled and "ref" not in model.peft_config
    loss, gradients = loss_and_gradients(t)
    assert loss > 0 and any("experts" in name for name in gradients)


def test_auto_measures_the_longest_answers(tokenizer, tmp_path):
    kto = trainer("kto", adapted(), tokenizer, tmp_path, micro=2)
    assert sorted(_preference.lengths(kto.train_dataset, None)) == [4, 5, 7, 10]
    shape, text = _trl.measured_shape(kto, "kto", 1024)
    assert shape.lengths == (10, 7) and text.startswith("the data's 2 longest answers with their prompts, 17 tokens")
    orpo = trainer("orpo", adapted(), tokenizer, tmp_path, micro=2)
    assert _preference.lengths(orpo.train_dataset, None) == [5, 4, 4, 7, 7, 5, 7, 10]
    assert _trl.measured_shape(orpo, "orpo", 1024)[0].lengths == (10, 7, 7, 5)


@pytest.mark.parametrize("task", ["kto", "orpo"])
def test_the_timed_batch_trains(tokenizer, tmp_path, task):
    model = adapted()
    t = trainer(task, model, tokenizer, tmp_path)
    for shape in (_checkpointing.Shape(1, 29, (10, 7, 7, 5)), _checkpointing.Shape(4, 10)):
        batch = _preference.inputs_of(0.4, task)(shape, "cpu")
        held = "KL_input_ids" if task == "kto" else "rejected_input_ids"
        assert len(batch[held]) == (4 if task == "kto" else 2)
        t.compute_loss(model, batch).backward()


def test_the_rarer_label_weighs_more():
    weights = _preference.label_weights
    assert weights(10, 10) == weights(12, 10) == weights(5, 0) == weights(0, 5) == (1.0, 1.0)
    assert weights(5, 20) == (4.0, 1.0)
    desirable, undesirable = weights(20, 5)
    assert desirable == 1.0 and 20 / (5 * undesirable) == pytest.approx(4 / 3)


def make_job(task, tokenizer, output, data=PAIRS, recipe=None, micro=2, **fields):
    return TrainingJob(model=make_model(), tokenizer=tokenizer, data=data, task=task, output=str(output),
                       recipe=m2.Recipe(**{"effective_batch": 4, "optimizer": "adamw_torch", **(recipe or {})}),
                       overrides=m2.Overrides(micro_batch=micro, checkpointed_layers=0), **fields)


@pytest.mark.parametrize("task, rate", [("kto", 5e-6), ("orpo", 8e-6)])
def test_a_job_learns_the_preference(tokenizer, tmp_path, task, rate):
    job = make_job(task, tokenizer, tmp_path / "out", steps=40, recipe={"learning_rate": 5e-3, "beta": 0.5},
                   timed_steps=1)
    plan = job.plan()
    assert plan["beta"].value == 0.5 and plan["beta"].auto_value == 0.1
    assert plan["learning_rate"].auto_value == rate
    assert plan["padding_free"].value is True and plan["accumulation"].value == 2
    assert plan.seconds_per_step > 0
    if task == "kto":
        assert plan["effective_batch"].auto_value == 16
        assert plan["effective_batch"].text == "4 examples per update"
        assert plan["data"].text.endswith("8 rows of answers of preference pairs (chosen: desirable, rejected: not)")
        assert plan["desirable_weight"].value == plan["undesirable_weight"].value == 1.0
        assert "4 desirable and 4 undesirable" in plan["desirable_weight"].reason
        assert plan["data_checks"].text.startswith("8 answers render; 0 cut at 1024 tokens")
    else:
        assert plan["effective_batch"].text == "4 pairs per update"
        assert plan["data"].text.endswith("4 rows of preference pairs (chosen, rejected)")
    t = job.trainer()
    assert t.args.beta == 0.5 and type(t).__name__ == f"{task.upper()}Trainer"
    result = job.train()
    assert result.steps == 40
    losses = [entry["loss"] for entry in t.state.log_history if "loss" in entry]
    # The loss of one batch, which differs between batches; ORPO's counts the prompts too, whose words the model
    # cannot all foresee
    assert losses[-1] < losses[0] * 0.8
    if task == "kto":
        # A new adapter changes nothing: every log-ratio is 0
        assert losses[0] == pytest.approx(0.5, rel=1e-3)
    else:
        margins = [entry["rewards/margins"] for entry in t.state.log_history if "rewards/margins" in entry]
        assert margins[-1] > margins[0]
    result.save(tmp_path / "adapter")
    assert (tmp_path / "adapter" / "adapter_config.json").exists()


@pytest.mark.parametrize("task", ["kto", "orpo"])
def test_a_job_evaluates_on_data_held_out(tokenizer, tmp_path, task):
    job = make_job(task, tokenizer, tmp_path / "out", steps=2, eval_share=0.25, eval_every=1)
    result = job.train()
    assert [entry["step"] for entry in result.evaluations] == [1, 2]
    assert all(entry["eval_loss"] > 0 for entry in result.evaluations)
    t = job.trainer()
    # One pair of the four; KTO trains and evaluates both answers of a pair
    assert (len(t.train_dataset), len(t.eval_dataset)) == ((6, 2) if task == "kto" else (3, 1))
    if task == "kto":
        assert t.eval_dataset["prompt_ids"][0] == t.eval_dataset["prompt_ids"][1]
        assert list(t.eval_dataset["label"]) == [True, False]


def test_a_job_on_answers_marked_one_by_one(tokenizer, tmp_path):
    data = Dataset.from_dict({"prompt": ["the hare"] * 3 + ["the sloth"], "completion": [" runs", " runs fast",
                              " runs and runs", " runs"], "label": [True, True, True, False]})
    plan = make_job("kto", tokenizer, tmp_path / "out", data, steps=1).plan()
    assert plan["desirable_weight"].value == 1.0 and plan["undesirable_weight"].value == pytest.approx(2.25)
    assert plan["data"].text.endswith("4 rows of answers marked desirable or not (completion, label)")
    job = make_job("kto", tokenizer, tmp_path / "given", data, recipe={"desirable_weight": 0.5}, steps=1)
    plan = job.plan()
    assert plan["desirable_weight"].by == "user" and plan["undesirable_weight"].value == 1.0
    assert (job.trainer().desirable_weight, job.trainer().undesirable_weight) == (0.5, 1.0)


def test_ktos_answers_are_cut_by_the_collator(tokenizer, tmp_path):
    data = Dataset.from_dict({
        "prompt": ["the hare", "the hare and the sloth and the hare", "the hare and the sloth"],
        "completion": [" runs fast and fast and fast and fast", " runs", " sleeps"], "label": [True, False, False]})
    outcome = make_job("kto", tokenizer, tmp_path / "a", data, {"max_length": 6},
                       steps=1).preprocess(tmp_path / "cache")
    value = outcome.report["decision"]["value"]
    assert value["no_answer"] == {"count": 1, "rows": [1]} and value["answers_cut"]["rows"] == [0, 1, 2]
    kept = Dataset.load_from_disk(f"{outcome.folder}/train")
    # Whole up to max_length: after another prompt, more or less of it fits
    assert [len(ids) for ids in kept["completion_ids"]] == [6, 2]
    assert _preference.lengths(kept, 6) == [6, 6]


@pytest.mark.parametrize("task, columns, message", [
    ("kto", {"prompt": ["the hare"], "completion": [" runs"]}, "KTO takes a 'prompt', its 'completion' and a 'label'"),
    ("kto", {"prompt": ["the hare"], "completion": [" runs"], "label": [1]}, "true or false; the column holds int64"),
    ("kto", {"prompt": ["the hare"] * 2, "completion": [" runs"] * 2, "label": [True, None]}, "rows without a label"),
    ("kto", {"prompt": ["the hare"], "completion": [[{"role": "assistant", "content": "runs"}]], "label": [True]},
     "both conversations or both text"),
    ("orpo", {"prompt": ["the hare"], "completion": [" runs"]}, "ORPO takes 'chosen' and 'rejected'"),
])
def test_data_without_preferences_is_refused(tokenizer, tmp_path, task, columns, message):
    with pytest.raises(ValueError, match=message):
        make_job(task, tokenizer, tmp_path / "out", Dataset.from_dict(columns),
                 steps=1).preprocess(tmp_path / "cache")


def test_what_kto_and_orpo_do_not_train_is_refused(tokenizer, tmp_path):
    for task in ("kto", "orpo"):
        model = adapted()
        model.get_base_model()._meepsquared["fp8"] = True
        with pytest.raises(NotImplementedError, match=f"{task.upper()} does not train weights in FP8"):
            trainer(task, model, tokenizer, tmp_path)
    with pytest.raises(ValueError, match="takes 2 at least"):
        make_job("kto", tokenizer, tmp_path / "out", recipe={"effective_batch": 1}, micro=None, steps=1).plan()
