# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""A choice job reading several questions per forward pass (packs), and an update's questions shared out among the
GPUs by their cost: the same losses, gradients and updates as one question at a time."""

import pytest
import torch

import meepsquared as m2
from meepsquared import _choice, _choice_job

from conftest import CHATML
from test_choice import chooser_of, make_job, make_sliding_model, rows, write


@pytest.fixture
def tokenizer(chat_tokenizer):
    return chat_tokenizer(CHATML)


# Questions of different lengths and candidates; the last one's shared text is longer than the sliding window of 4
QUESTIONS = rows(4) + [{**rows(1)[0], "prompt": "the sloth sleeps and the hare runs fast and the sloth sleeps "}]


def encoded(tokenizer):
    return [_choice.encode(tokenizer, r) for r in QUESTIONS]


def losses_and_gradients(chooser, found, pack: bool):
    """Each question's loss, and the gradients of the adapter and the head of their sum: one pack of all of them,
    or one question at a time."""
    chooser.zero_grad(set_to_none=True)
    if pack:
        losses = chooser.pack_losses(found, grad=True)
    else:
        losses = [chooser.pack_losses([r], grad=True)[0] for r in found]
    torch.stack(losses).sum().backward()
    gradients = {n: p.grad.detach().clone() for n, p in chooser.trainable().items() if p.grad is not None}
    return [float(x) for x in losses], gradients


@pytest.mark.parametrize("make", [None, make_sliding_model], ids=["llama", "sliding-window"])
@pytest.mark.parametrize("per_pass,pass_tokens", [(2, 10_000), (None, 10_000), (None, 30)])
def test_a_pack_gives_the_losses_and_gradients_of_one_question_at_a_time(tokenizer, make, per_pass, pass_tokens):
    found = encoded(tokenizer)
    alone, alone_gradients = losses_and_gradients(chooser_of(tokenizer, per_pass=1, make=make), found, False)
    packed, packed_gradients = losses_and_gradients(
        chooser_of(tokenizer, per_pass=per_pass, pass_tokens=pass_tokens, make=make), found, True)
    assert packed == pytest.approx(alone, abs=1e-5)
    assert set(packed_gradients) == set(alone_gradients) and alone_gradients
    for name, gradient in alone_gradients.items():
        assert torch.allclose(packed_gradients[name], gradient, atol=1e-5), name


@pytest.mark.parametrize("make", [None, make_sliding_model], ids=["llama", "sliding-window"])
def test_checkpointing_the_layers_changes_no_loss_and_no_gradient(tokenizer, make, monkeypatch):
    """A training reads each layer again in the backward pass; the layers write their keys and values into the
    cache once, so the losses and gradients are those of keeping every activation."""
    import contextlib

    found = encoded(tokenizer)
    checkpointed = losses_and_gradients(chooser_of(tokenizer, pass_tokens=30, make=make), found, True)
    monkeypatch.setattr(_choice.Chooser, "_layer_checkpoints", lambda self: contextlib.nullcontext())
    kept = losses_and_gradients(chooser_of(tokenizer, pass_tokens=30, make=make), found, True)
    assert checkpointed[0] == pytest.approx(kept[0], abs=1e-6)
    assert set(checkpointed[1]) == set(kept[1]) and kept[1]
    for name, gradient in kept[1].items():
        assert torch.allclose(checkpointed[1][name], gradient, atol=1e-6), name


def test_the_layers_are_put_back_after_a_training_pass(tokenizer):
    chooser = chooser_of(tokenizer, pass_tokens=30)
    layers = chooser.decoder.layers
    chooser.pack_losses(encoded(tokenizer), grad=True)
    assert all("forward" not in layer.__dict__ for layer in layers)


# Candidates longer than the sliding window of 4, after shared texts longer than it
LONG = [{**rows(1)[0], "prompt": "the sloth sleeps and the hare runs fast and the sloth sleeps ",
         "candidates": ["the sloth sleeps and the hare runs", "fast", "the hare runs fast and"]}] + rows(3)


@pytest.mark.parametrize("make", [None, make_sliding_model], ids=["llama", "sliding-window"])
@pytest.mark.parametrize("pass_tokens", [10_000, 30])
def test_each_candidate_reads_as_its_whole_text_read_alone(tokenizer, make, pass_tokens):
    """The state of each candidate's last token is the one of reading its shared text and itself as one text, with
    no cache: the mask lets a candidate see nothing of the others."""
    found = [_choice.encode(tokenizer, r) for r in LONG]
    chooser = chooser_of(tokenizer, per_pass=None, pass_tokens=pass_tokens, make=make).eval()
    with torch.no_grad():
        packed = chooser.pack_leaves([(r["shared"], r["own"]) for r in found], grad=False)
        for states, r in zip(packed, found):
            for state, own in zip(states, r["own"]):
                whole = chooser.decoder(input_ids=torch.tensor([r["shared"] + own])).last_hidden_state[0, -1]
                assert torch.allclose(state, whole, atol=1e-5)


def test_a_pack_reads_the_questions_without_gradients_as_answering_does(tokenizer):
    found = encoded(tokenizer)
    chooser = chooser_of(tokenizer, pass_tokens=10_000).eval()
    packed = chooser.pack_outputs([(r["shared"], r["own"]) for r in found], grad=False)
    for (z, _), r in zip(packed, found):
        assert torch.allclose(z, chooser.scores(r["shared"], r["own"], grad=False), atol=1e-5)


def test_questions_and_candidates_go_together_as_their_tokens_allow():
    def row(shared, *owns):
        return {"shared": [0] * shared, "own": [[0] * n for n in owns]}

    found = [row(10, 2, 2), row(40, 1, 1), row(12, 3), row(100, 1)]
    # Longest first; the 100-token question is longer than the budget and alone
    assert _choice.packs(found, 79) == [[3], [1], [2, 0]]
    assert _choice.packs(found, 1000) == [[3, 1, 2, 0]]
    # A pass holds its questions x (the longest shared text + the longest question's candidate tokens)
    owns = [[[0] * 2, [0] * 2], [[0] * 3]]
    assert _choice.candidate_passes(owns, 12, None, 100) == [[(0, [0, 1]), (1, [0])]]
    assert _choice.candidate_passes(owns, 12, None, 20) == [[(0, [0, 1])], [(1, [0])]]
    # A question's candidates are split where they do not fit, and per_pass limits them
    assert _choice.candidate_passes(owns, 12, None, 15) == [[(0, [0])], [(0, [1])], [(1, [0])]]
    assert _choice.candidate_passes(owns, 12, 1, 100) == [[(0, [0]), (0, [1]), (1, [0])]]
    # A long shared text: its candidates read after one copy of it, all in one pass
    assert _choice.candidate_passes([[[0] * 5] * 8], 10_102, None, 32_768) == [[(0, list(range(8)))]]
    reading = _choice.pack_reading(found, None, 79)
    # Packs [100], [40], [12, 10 padded to 12]; candidate passes: [1], [1, 1] (2 tokens), [3] and [2, 2] (4 tokens)
    assert reading == {"tokens": 100 + 1 + 40 + 2 + 2 * 12 + 2 * 4, "passes": 6, "questions": 4,
                       "largest": 101}


def test_an_updates_questions_are_shared_out_by_their_cost():
    def row(shared):
        return {"shared": [0] * shared, "own": [[0], [0]]}

    found = [row(400), row(10), row(10), row(10), row(10), row(10), row(10), row(500)]
    schedule = _choice_job.Schedule(found, 4, 8, 2, 4, 2048, _choice_job.BY_TOKENS)
    assert schedule.updates == 2
    # The long question alone, the three short ones on the other GPU
    assert schedule.shares(0) == [[0], [1, 2, 3]]
    assert schedule.shares(1) == [[7], [4, 5, 6]]
    for update in range(2):
        assert sorted(p for share in schedule.shares(update) for p in share) == list(schedule.positions(update))
    assert schedule.seconds(0, _choice_job.BY_TOKENS) == pytest.approx(
        _choice_job.cost_of(schedule.reading([0]), _choice_job.BY_TOKENS))


def test_a_training_reads_its_shares_in_packs_and_makes_the_same_updates(tokenizer, tmp_path):
    data = write(tmp_path / "train.jsonl", QUESTIONS * 2)
    one = make_job(tokenizer, tmp_path, output="one", data=data, report_to=[], overrides=m2.Overrides(pass_tokens=1))
    packed = make_job(tokenizer, tmp_path, output="packed", data=data, report_to=[],
                      overrides=m2.Overrides(pass_tokens=10_000))
    found = []
    for job in (one, packed):
        trainer = job.trainer()
        result = job.train()
        found.append(({n: p.detach().clone() for n, p in result._model.trainable().items()},
                      [e["loss"] for e in trainer.state.log_history if "loss" in e]))
    (a, a_losses), (b, b_losses) = found
    assert b_losses == pytest.approx(a_losses, abs=1e-5)
    # Adam divides each gradient by its own size: a rounding of a gradient near zero moves its weight by a share of a
    # step, up to the learning rate, 1e-2; a question left out would move the weights by that much
    # The biases of the scalar score and of the set head's output add the same to every candidate's score, so the
    # softmax's loss does not depend on them: their gradient is 0 but for rounding, which Adam makes a step of
    moved_by_rounding = {"head.scalar.bias", "head.set_output.bias"}
    for name in a:
        if name not in moved_by_rounding:
            assert torch.allclose(a[name], b[name], atol=1e-3), name
    assert packed.plan()["pass_tokens"].value == 10_000 and packed.plan()["pass_tokens"].by == "user"


def test_the_plan_halves_the_passes_until_the_timed_updates_fit(tokenizer, tmp_path, monkeypatch):
    real = _choice_job.time_updates
    tried = []

    def time_updates(trainer, schedule, updates):
        tried.append(schedule.pass_tokens)
        # Passes above 4,096 tokens do not fit
        return None if schedule.pass_tokens > 4096 else real(trainer, schedule, updates)

    monkeypatch.setattr(_choice_job, "time_updates", time_updates)
    plan = make_job(tokenizer, tmp_path, timed_steps=1, report_to=[]).plan()
    assert tried == [16384, 8192, 4096]
    assert plan["pass_tokens"].value == 4096 and plan["pass_tokens"].by == "auto"
    assert "(16,384, 8,192 did not)" in plan["pass_tokens"].reason
    monkeypatch.setattr(_choice_job, "time_updates", lambda trainer, schedule, updates: None)
    with pytest.raises(RuntimeError, match="passes of 512 tokens did not fit the GPU's memory, nor any of 16,384"):
        make_job(tokenizer, tmp_path, output="none", timed_steps=1, report_to=[]).plan()


def test_the_fit_leaves_out_a_negative_coefficient():
    def share(tokens, passes, questions):
        return {"tokens": tokens, "passes": passes, "questions": questions}

    # Seconds of 0.5 per 1,000 tokens and 0.25 per pass, and nothing per question or share
    points = [(share(t, p, q), 0.5 * t / 1000 + 0.25 * p) for t, p, q in
              [(1000, 2, 1), (3000, 4, 2), (200, 6, 2), (5000, 3, 1), (800, 8, 3)]]
    found = _choice_job.fit_shares(points)
    assert found["tokens"] == pytest.approx(0.5, abs=1e-6) and found["passes"] == pytest.approx(0.25, abs=1e-6)
    assert all(v >= 0 for v in found.values())


def test_pass_tokens_is_a_choice_setting_and_micro_batch_names_it():
    with pytest.raises(ValueError, match="pass_tokens must be a positive int"):
        m2.Overrides(pass_tokens=0)
    with pytest.raises(ValueError, match="overrides.pass_tokens is a choice setting"):
        m2.TrainingJob(model="m", data="d.jsonl", overrides=m2.Overrides(pass_tokens=512))
    with pytest.raises(ValueError, match="by overrides.pass_tokens"):
        m2.TrainingJob(model="m", data="d.jsonl", task="choice", overrides=m2.Overrides(micro_batch=2))
