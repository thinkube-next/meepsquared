# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Full fine-tuning: the float32 values of bfloat16 weights, the optimizer that updates them, and training jobs that
train every weight."""

import copy
import math

import pytest
import torch
from transformers import AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, KTOConfig, KTOTrainer, SFTConfig, SFTTrainer

import meepsquared as m2
from meepsquared import MeepLanguageModel, _checkpointing, _fit, _full, _preference, _sessions
from meepsquared.job import TrainingJob

from test_job import by_hand
from test_kto_orpo import MARKED
from test_preference import PAIRS
from test_sessions import STEPS, TEXT8, StopAt, logged, make_model


def values() -> torch.Tensor:
    """Float32 numbers of every size and sign, halves between two bfloat16 numbers among them."""
    torch.manual_seed(0)
    spread = torch.randn(4096) * 10.0 ** torch.randint(-20, 20, (4096,)).float()
    halves = torch.tensor([0x3F808000, 0x3F818000, 0x3F807FFF, 0x3F808001, 0, 1, 0x7F7F0000], dtype=torch.int32)
    halves = halves.view(torch.float32)
    return torch.cat([spread, halves, -halves])


def test_the_two_halves_make_the_float32_number_exactly():
    exact = values()
    high, low = torch.empty(exact.shape, dtype=torch.bfloat16), torch.empty(exact.shape, dtype=torch.int16)
    _full.split(exact, high, low)
    assert torch.equal(_full.join(high, low).view(torch.int32), exact.view(torch.int32))
    # The weight the model computes with is the nearest bfloat16 number
    assert torch.all((high.double() - exact.double()).abs() <= (exact.bfloat16().double() - exact.double()).abs())


def halves_of(optimizer, weight) -> torch.Tensor:
    return _full.join(weight.data.view(-1), optimizer.state[weight]["low"]).view(weight.shape)


@pytest.mark.parametrize("chunk", [2**26, 7])
@pytest.mark.parametrize("inner, kwargs", [(torch.optim.AdamW, {"lr": 1e-5, "eps": 1e-8}),
                                           (torch.optim.SGD, {"lr": 1e-5})], ids=["adamw", "sgd"])
def test_small_updates_are_float32s(monkeypatch, inner, kwargs, chunk):
    monkeypatch.setattr(_full, "CHUNK", chunk)
    torch.manual_seed(0)
    start = [torch.randn(5, 6).bfloat16(), torch.randn(9).bfloat16()]
    ours = [torch.nn.Parameter(w.clone()) for w in start]
    exact = [torch.nn.Parameter(w.float()) for w in start]
    groups = [{"params": ps, "weight_decay": decay} for ps, decay in ((ours[:1], 0.1), (ours[1:], 0.0))]
    optimizer = _full.MasterWeights(groups, inner, **kwargs)
    reference = inner([{"params": exact[:1], "weight_decay": 0.1}, {"params": exact[1:], "weight_decay": 0.0}],
                      **kwargs)
    for step in range(20):
        # A schedule changes the rate on the groups
        for group in optimizer.param_groups + reference.param_groups:
            group["lr"] = 1e-5 * (step + 1) / 20
        for mine, other in zip(ours, exact):
            gradient = torch.randn(mine.shape).bfloat16()
            mine.grad, other.grad = gradient, gradient.float()
        optimizer.step()
        reference.step()
    for mine, other, was in zip(ours, exact, start):
        torch.testing.assert_close(halves_of(optimizer, mine), other.data, rtol=1e-6, atol=1e-9)
        torch.testing.assert_close(mine.data.float(), other.data, rtol=2**-8, atol=0)
        # The updates are too small for most bfloat16 weights to move, and none is lost
        assert not torch.equal(halves_of(optimizer, mine), was.float())


def test_the_optimizer_goes_on_from_its_saved_state(tmp_path, monkeypatch):
    monkeypatch.setattr(_full, "CHUNK", 7)

    def steps(optimizer, weight, seeds):
        for seed in seeds:
            weight.grad = torch.randn(weight.shape, generator=torch.Generator().manual_seed(seed)).bfloat16()
            optimizer.step()

    start = torch.randn(5, 6).bfloat16()
    whole, first = torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())
    of_whole = _full.MasterWeights([whole], torch.optim.AdamW, lr=1e-4)
    of_first = _full.MasterWeights([first], torch.optim.AdamW, lr=1e-4)
    steps(of_whole, whole, range(6))
    steps(of_first, first, range(3))
    torch.save(of_first.state_dict(), tmp_path / "optimizer.pt")
    second = torch.nn.Parameter(first.data.clone())
    of_second = _full.MasterWeights([second], torch.optim.AdamW, lr=1.0)
    of_second.load_state_dict(torch.load(tmp_path / "optimizer.pt", weights_only=True))
    assert of_second.param_groups[0]["lr"] == 1e-4
    steps(of_second, second, range(3, 6))
    assert torch.equal(halves_of(of_second, second), halves_of(of_whole, whole))
    with pytest.raises(ValueError, match="another model"):
        _full.MasterWeights([second, first], torch.optim.AdamW, lr=1.0).load_state_dict(of_first.state_dict())


def test_the_state_of_the_embeddings_is_in_32_bits():
    made = []

    class Eight(torch.optim.SGD):
        def __init__(self, params, lr, optim_bits):
            made.append(optim_bits)
            super().__init__(params, lr=lr)

    model = make_model().to(torch.bfloat16)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    embedded = _full.embeddings(model)
    assert len(embedded) == 1
    _full.MasterWeights(list(model.parameters()), Eight, in_32_bits=embedded, lr=0.1, optim_bits=8).step()
    assert sorted(made) == [8] * (len(list(model.parameters())) - 1) + [32]


def full_job(tokenizer, output, dtype=torch.bfloat16, learning_rate=1e-3, **fields):
    fields = {"data": TEXT8, "steps": STEPS, "method": "full", **fields}
    # KTO's micro-batch holds two examples at least
    overrides = m2.Overrides(micro_batch=2, checkpointed_layers=0) if fields.get("task") == "kto" else by_hand()
    return TrainingJob(model=make_model().to(dtype), tokenizer=tokenizer, output=str(output),
                       recipe=m2.Recipe(effective_batch=2, optimizer="adamw_torch", schedule="cosine",
                                        learning_rate=learning_rate),
                       overrides=overrides, **fields)


@pytest.mark.parametrize("task, dtype", [("sft", torch.bfloat16), ("sft", torch.float32), ("orpo", torch.bfloat16),
                                         ("dpo", torch.bfloat16), ("kto", torch.bfloat16)])
def test_a_job_trains_every_weight_and_saves_the_model(tokenizer, tmp_path, task, dtype):
    job = full_job(tokenizer, tmp_path / "out", dtype, learning_rate=1e-2, task=task,
                   data=TEXT8 if task == "sft" else PAIRS)
    plan = job.plan()
    assert plan.method == "full" and "full fine-tuning" in str(plan)
    names = {d.name for d in plan.decisions}
    assert not names & {"rank", "alpha", "dropout", "targets", "experts", "fused_lora"}
    trainer = job.trainer()
    before = {name: p.detach().clone() for name, p in trainer.model.named_parameters()}
    assert all(p.requires_grad for p in trainer.model.parameters())
    result = job.train()
    assert isinstance(trainer.optimizer.optimizer, _full.MasterWeights)
    assert all(not torch.equal(p, before[name]) for name, p in trainer.model.named_parameters())
    assert {p.dtype for p in trainer.model.parameters()} == {dtype}
    result.save(tmp_path / "model")
    assert not (tmp_path / "model" / "adapter_config.json").exists()
    saved = AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype="auto").state_dict()
    for name, p in trainer.model.named_parameters():
        assert torch.equal(saved[name], p.detach()), name
    with pytest.raises(ValueError, match="full fine-tuning has none"):
        trainer.model.save_pretrained_merged(tmp_path / "adapter", save_method="lora")


def test_bfloat16_weights_learn_as_float32_ones(tokenizer, tmp_path):
    losses = {}
    for dtype in (torch.bfloat16, torch.float32):
        job = full_job(tokenizer, tmp_path / str(dtype), dtype, epochs=10, steps=None)
        job.train()
        losses[dtype] = list(logged(job.trainer(), "loss").values())
    assert losses[torch.bfloat16][-1] < 0.8 * losses[torch.bfloat16][0]
    assert losses[torch.bfloat16] == pytest.approx(losses[torch.float32], rel=0.1)


@pytest.mark.parametrize("data", [{}, {"task": "dpo", "data": PAIRS}], ids=["sft", "dpo"])
def test_a_resumed_training_keeps_the_float32_values(tokenizer, tmp_path, data):
    # DPO's second session scores the answers with the model the first one started from
    whole = full_job(tokenizer, tmp_path / "whole", **data)
    whole.train()
    stop = tmp_path / "STOP"
    first = full_job(tokenizer, tmp_path / "out", **data)
    first.trainer().add_callback(StopAt(3, stop))
    assert first.train(stop_file=stop).paused
    stop.unlink()
    second = full_job(tokenizer, tmp_path / "out", **data)
    assert second.train(resume=True, stop_file=stop).steps == STEPS
    ends = [job.trainer() for job in (whole, second)]
    for (name, p), (_, q) in zip(*(t.model.named_parameters() for t in ends)):
        assert torch.equal(halves_of(ends[0].optimizer.optimizer, p), halves_of(ends[1].optimizer.optimizer, q)), name


def moved(model):
    """The model's weights changed, the same way at each call, as after some steps."""
    torch.manual_seed(3)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))


@pytest.mark.parametrize("padding_free", [True, False])
@pytest.mark.parametrize("task", ["dpo", "kto"])
def test_the_scores_ahead_give_the_loss_of_a_second_copy(tokenizer, tmp_path, task, padding_free):
    trainer_cls, config_cls, data = {"dpo": (DPOTrainer, DPOConfig, PAIRS),
                                     "kto": (KTOTrainer, KTOConfig, MARKED)}[task]
    args = {"output_dir": str(tmp_path), "use_cpu": True, "bf16": False, "report_to": [], "max_steps": 1,
            "per_device_train_batch_size": 2}
    ours = trainer_cls(model=MeepLanguageModel.for_full_finetuning(make_model(), use_gradient_checkpointing=False),
                       args=config_cls(**args, optim="adamw_torch", padding_free=padding_free), train_dataset=data,
                       processing_class=tokenizer)
    assert ours.ref_model is None
    _preference.score_ahead(ours, task)
    stock, reference = make_model(), make_model()
    del stock._meepsquared, reference._meepsquared
    trls = trainer_cls(model=stock, ref_model=reference, args=config_cls(**args), train_dataset=data,
                       processing_class=tokenizer)
    moved(ours.model)
    moved(trls.model)
    batch = ours.data_collator([ours.train_dataset[i] for i in range(len(data))])
    assert set(_preference.SCORES[task]) <= set(batch)
    losses, gradients = [], []
    for trainer in (ours, trls):
        trainer.model.train()
        held = {k: v for k, v in batch.items() if trainer is ours or k not in _preference.SCORES[task]}
        loss = trainer.compute_loss(trainer.model, held)
        loss.backward()
        losses.append(loss.item())
        gradients.append({name: p.grad for name, p in trainer.model.named_parameters()})
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    # The model has moved from its reference
    assert losses[0] != pytest.approx(math.log(2) if task == "dpo" else 0.5, rel=1e-3)
    for name, gradient in gradients[0].items():
        torch.testing.assert_close(gradient, gradients[1][name], rtol=1e-4, atol=1e-6)


def test_a_mismatched_answer_is_another_prompts():
    from datasets import Dataset

    # Pairs one answer at a time: two answers to each prompt, one after the other
    data = Dataset.from_dict({"prompt_ids": [[i // 2] for i in range(12)],
                              "completion_ids": [[100 + i] for i in range(12)],
                              "label": [i % 2 == 0 for i in range(12)]})
    paired = _preference.mismatched_ahead(data, seed=1)
    assert all((answer[0] - 100) // 2 != prompt[0] for prompt, answer in
               zip(paired["prompt_ids"], paired[_preference.MISMATCHED_IDS]))
    assert paired[_preference.MISMATCHED_IDS] == _preference.mismatched_ahead(data, seed=1)[_preference.MISMATCHED_IDS]
    alone = _preference.mismatched_ahead(data.select([0, 1]), seed=1)
    assert alone[_preference.MISMATCHED_IDS] == [[101], [100]]


@pytest.mark.parametrize("task", ["dpo", "kto"])
def test_a_job_scores_what_it_trains_and_evaluates(tokenizer, tmp_path, task):
    from datasets import concatenate_datasets

    data = concatenate_datasets([PAIRS] * 3)
    job = full_job(tokenizer, tmp_path / "out", task=task, data=data, eval_data=PAIRS, eval_every=1, steps=2)
    assert "scores each answer once" in job.plan()["reference"].text
    trainer = job.trainer()
    name = _preference.SCORES[task][0]
    assert name not in trainer.train_dataset.column_names
    result = job.train()
    trained = {row for batch in trainer._meepsquared_layout.trained for row in batch}
    scores = trainer.train_dataset[name]
    assert 0 < len(trained) < len(scores)
    assert all(math.isfinite(score) == (row in trained) for row, score in enumerate(scores))
    assert all(math.isfinite(score) for score in trainer.eval_dataset[name])
    assert math.isfinite(result.final_loss)
    assert len(result.evaluations) == 2 and all(math.isfinite(e["eval_loss"]) for e in result.evaluations)
    with pytest.raises(RuntimeError, match="has trained already"):
        _preference.score_ahead(trainer, task)


def test_the_timed_steps_leave_the_weights_as_they_were(tokenizer, tmp_path):
    timed = full_job(tokenizer, tmp_path / "timed", timed_steps=1)
    start = copy.deepcopy(make_model().to(torch.bfloat16).state_dict())
    assert timed.plan().seconds_per_step > 0
    for name, value in timed.trainer().model.state_dict().items():
        assert torch.equal(value, start[name]), name


def test_milestones_save_the_model(tokenizer, tmp_path):
    job = full_job(tokenizer, tmp_path / "out", milestones=0.5)
    assert "the model saved apart" in job.plan()["milestones"].text
    result = job.train()
    assert [m["step"] for m in result.milestones] == [3, 6]
    AutoModelForCausalLM.from_pretrained(result.milestones[0]["folder"])


def test_with_trls_trainer(tokenizer, tmp_path):
    model = MeepLanguageModel.for_full_finetuning(make_model().to(torch.bfloat16), use_gradient_checkpointing=True)
    args = {"output_dir": str(tmp_path), "use_cpu": True, "report_to": [], "max_steps": 1, "optim": "adamw_torch",
            "per_device_train_batch_size": 2}
    trainer = SFTTrainer(model=model, args=SFTConfig(**args), train_dataset=TEXT8, processing_class=tokenizer)
    trainer.train()
    assert isinstance(trainer.optimizer.optimizer, _full.MasterWeights)
    with pytest.raises(NotImplementedError, match="not GRPO"):
        GRPOTrainer(model=model, reward_funcs=lambda completions, **_: [0.0] * len(completions),
                    args=GRPOConfig(**{**args, "num_generations": 2}),
                    train_dataset=PAIRS.select_columns(["prompt"]), processing_class=tokenizer)
    with pytest.raises(ValueError, match="leave ref_model out"):
        DPOTrainer(model=model, ref_model=make_model(), args=DPOConfig(**args), train_dataset=PAIRS,
                   processing_class=tokenizer)
    with pytest.raises(ValueError, match="elementwise"):
        SFTTrainer(model=model, args=SFTConfig(**{**args, "optim": "adafactor"}), train_dataset=TEXT8,
                   processing_class=tokenizer)


@pytest.mark.parametrize("fields, error, message", [
    ({"task": "grpo", "rewards": ["rewards:zero"]}, NotImplementedError, "not 'grpo'"),
    ({"recipe": m2.Recipe(rank=8)}, ValueError, "recipe.rank"),
    ({"recipe": m2.Recipe(experts=True)}, ValueError, "recipe.experts"),
    ({"recipe": m2.Recipe(optimizer="adafactor")}, ValueError, "elementwise"),
    ({"overrides": m2.Overrides(fused_lora=True)}, ValueError, "overrides.fused_lora"),
])
def test_what_a_job_refuses(fields, error, message):
    with pytest.raises(error, match=message):
        TrainingJob(model="m", data="d", method="full", **fields)


def test_what_the_model_must_be(tokenizer):
    with pytest.raises(ValueError, match="float16"):
        MeepLanguageModel.for_full_finetuning(make_model().to(torch.float16))
    with pytest.raises(ValueError, match="has adapters"):
        MeepLanguageModel.for_full_finetuning(MeepLanguageModel.get_peft_model(make_model()))
    with pytest.raises(ValueError, match="16-bit weights"):
        MeepLanguageModel.from_pretrained("m", load_in_4bit=True, full_finetuning=True)


def test_the_memory_counts_every_weight():
    model = MeepLanguageModel.for_full_finetuning(make_model().to(torch.bfloat16))
    total = sum(p.numel() for p in model.parameters())
    embedding = sum(p.numel() for p in _full.embeddings(model))
    # 2 bytes of gradient, 2 of low bits, 2 of state; 8 of state for the embeddings
    counted = _checkpointing.trainable_bytes(model, "adamw_8bit")
    assert counted == total * 6 + embedding * 6
    shape = _fit.shape(make_model(), ["q_proj"])
    assert shape.linear + shape.other == total and shape.embedding == embedding
    need = _fit.need(shape, "full", 512, 16, 2, 0)
    assert need.trainable == counted and need.weights == 2 * total
    assert "gradients and optimizer" in need.text()


def test_the_timed_steps_train_with_the_trainings_optimizer(tokenizer, tmp_path):
    job = full_job(tokenizer, tmp_path / "out")
    inner, kwargs = _full.optimizer_of(job.trainer())
    assert inner is _full.MasterWeights and kwargs["inner"] is torch.optim.AdamW
    assert _sessions.time_steps(job.trainer(), _checkpointing.Shape(1, 4), 1, 1).step_seconds > 0
