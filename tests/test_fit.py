# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from meepsquared import _fit
from meepsquared.job import TrainingJob

GIB = 2**30
# About an 8B model: 7B parameters in the decoder's linear layers, 1B in the embeddings and the output layer
EIGHT_B = _fit.Shape(linear=7 * 10**9, other=10**9, lora_per_rank=10**6, layers=32, hidden=4096,
                     intermediate=14336, vocab=128256)


def choose(free, **kwargs):
    args = dict(method=None, max_length=None, default_length=1024, rank=16, optimizer_state=2, margin=GIB)
    args.update(kwargs)
    return _fit.choose(EIGHT_B, free, **args)


def test_lora_where_it_fits():
    fit = choose(40 * GIB)
    assert (fit.method, fit.max_length, fit.fits) == ("lora", 1024, True)
    assert "LoRA needs about" in fit.method_reason


def test_qlora_where_lora_does_not_fit():
    fit = choose(12 * GIB)
    assert (fit.method, fit.max_length, fit.fits) == ("qlora", 1024, True)
    assert "QLORA needs about" in fit.method_reason


def test_the_person_s_method_is_kept_and_may_not_fit():
    fit = choose(12 * GIB, method="lora")
    assert (fit.method, fit.fits) == ("lora", False)
    assert fit.method_reason == "the person's"
    assert "It does not fit: it would swap" in fit.memory_text()


def test_the_length_is_lowered_when_qlora_does_not_fit_at_the_default():
    qlora_1024 = _fit.need(EIGHT_B, "qlora", 1024, 16, 2, GIB).total
    qlora_512 = _fit.need(EIGHT_B, "qlora", 512, 16, 2, GIB).total
    fit = choose((qlora_1024 + qlora_512) // 2, default_length=1024)
    assert (fit.method, fit.max_length, fit.fits) == ("qlora", 768, True)
    assert fit.length_reason.startswith("the longest that fits")


def test_a_length_given_is_not_lowered():
    qlora_1024 = _fit.need(EIGHT_B, "qlora", 1024, 16, 2, GIB).total
    fit = choose(qlora_1024 - 1, max_length=1024)
    assert (fit.max_length, fit.fits) == (1024, False)


def test_nothing_fits():
    fit = choose(2 * GIB)
    assert (fit.method, fit.max_length, fit.fits) == ("qlora", 1024, False)
    assert fit.need.total > 2 * GIB


def test_grpo_does_not_cut():
    qlora_1024 = _fit.need(EIGHT_B, "qlora", 1024, 16, 2, GIB).total
    assert not choose(qlora_1024 - 1, may_cut=False).fits


def test_lengths():
    assert _fit.lengths(1024) == [768, 512]
    assert _fit.lengths(1000) == [768, 512]
    assert _fit.lengths(512) == []


def test_weights_by_method():
    lora, qlora = (_fit.need(EIGHT_B, m, 1024, 16, 2, 0).weights for m in ("lora", "qlora"))
    assert lora == 7 * 10**9 * 2 + 10**9 * 2
    assert qlora == int(7 * 10**9 * 0.52) + 10**9 * 2


def test_shape_of_a_meta_model(tiny_model):
    shape = _fit.shape(tiny_model, ["q_proj", "v_proj"])
    assert shape.linear > 0 and shape.other > 0
    assert shape.lora_per_rank > 0
    assert shape.layers == tiny_model.config.num_hidden_layers


def test_auto_in_yaml_is_auto_mode():
    assert TrainingJob(model="m", data="d", method="auto").method is None
    with pytest.raises(ValueError, match="'auto'"):
        TrainingJob(model="m", data="d", method="prefix")


def test_meminfo_reads_bytes():
    from meepsquared import _sessions

    text = "MemTotal:       16000 kB\nMemAvailable:    8000 kB\nSwapTotal:       4000 kB\nSwapFree:        1000 kB\n"
    fields = _sessions.meminfo(text)
    assert fields["MemAvailable"] == 8000 * 1024
    assert fields["SwapTotal"] - fields["SwapFree"] == 3000 * 1024


def test_the_gb10_refuses_swap(monkeypatch):
    from meepsquared import _managed

    monkeypatch.setattr(_managed, "integrated", lambda device: True)
    monkeypatch.setattr(_managed, "install", lambda: pytest.fail("a GB10 gets no managed memory"))
    with pytest.raises(RuntimeError, match="pinned"):
        _fit.swap_way(0)


def test_the_plan_names_the_managed_allocator_of_a_swap(monkeypatch):
    from meepsquared import _allocator, _managed

    monkeypatch.setattr(_managed, "integrated", lambda device: False)
    monkeypatch.setattr(_managed, "install", lambda: None)
    monkeypatch.setattr(_allocator, "DECISION", "expandable segments")
    _fit.swap_way(0)
    assert _allocator.DECISION == _fit.MANAGED_ALLOCATOR


def test_the_free_memory_on_a_gb10_is_no_more_than_the_gpus_total(monkeypatch):
    # A job that shares the GPU: HAMi-core reports its share, 40 GiB, as the GPU's total memory, while the system
    # has 100 GiB available
    import types

    import torch

    from meepsquared import _unified_memory

    monkeypatch.setattr(_unified_memory, "shares_system_memory", lambda device=0: True)
    monkeypatch.setattr(_unified_memory, "available_memory", lambda: 100 * GIB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=40 * GIB))
    assert _fit.free_before_load(0) == (40 * GIB, 40 * GIB)
    monkeypatch.setattr(_unified_memory, "available_memory", lambda: 30 * GIB)
    assert _fit.free_before_load(0) == (30 * GIB - _unified_memory.HEADROOM, 40 * GIB)


@pytest.fixture
def short_of_memory(monkeypatch):
    """A job of EIGHT_B on CUDA GPU 0 that does not fit: on a discrete GPU, 6 GiB free of 24 reported by CUDA; on a
    GPU that shares the system's memory, MemAvailable 8 GiB. The plan reads no swap: a discrete GPU swaps through
    CUDA managed memory, and a GB10 cannot swap. install() of CUDA managed memory is recorded, not made."""
    import types

    import torch

    from meepsquared import _checkpointing, _managed, _unified_memory

    installed = []
    state = types.SimpleNamespace(shared=False, installed=installed, events=[])

    def mem_get_info(device=0):
        state.events.append("free memory read")
        return 6 * GIB, 24 * GIB

    def install():
        installed.append(True)
        state.events.append("installed")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=128 * GIB))
    monkeypatch.setattr(_unified_memory, "shares_system_memory", lambda device=0: state.shared)
    monkeypatch.setattr(_unified_memory, "available_memory", lambda: 8 * GIB)
    monkeypatch.setattr(_checkpointing, "margin", lambda device, free, total: GIB)
    monkeypatch.setattr(_fit, "model_shape", lambda name, targets, trust_remote_code=False: EIGHT_B)
    monkeypatch.setattr(TrainingJob, "has_images", lambda self: False)
    monkeypatch.setattr(_managed, "install", install)
    monkeypatch.setattr(_managed, "integrated", lambda device: state.shared)
    return state


def job(swap=None):
    import meepsquared as m2

    return TrainingJob(model="org/model", data="d", recipe=m2.Recipe(max_length=1024), overrides=m2.Overrides(swap=swap))


def fit_line(a_job):
    return next(d for d in a_job._fit_decisions(a_job._fitting()) if d.name == "fit")


def test_a_job_that_does_not_fit_says_it_would_swap_and_loads_nothing(short_of_memory):
    a_job = job()
    fit = a_job._fitting()
    assert (fit.fits, fit.swap, fit.free) == (False, None, 6 * GIB)
    assert "It does not fit: it would swap" in fit_line(a_job).text
    assert short_of_memory.installed == []


def test_the_person_s_choice_to_swap_trains_in_cuda_managed_memory(short_of_memory):
    a_job = job(swap=True)
    fit = a_job._fitting()
    assert not fit.fits and fit.swap.startswith("CUDA managed memory")
    # PyTorch takes another allocator only before its first use of the GPU, which reading the free memory is
    assert short_of_memory.events == ["installed", "free memory read"]
    assert "The person chose to swap: CUDA managed memory" in fit_line(a_job).text


def test_on_a_gb10_a_job_that_does_not_fit_cannot_swap(short_of_memory):
    # The GPU's allocations are pinned memory, which never goes to swap
    from meepsquared import _unified_memory

    short_of_memory.shared = True
    fit = job()._fitting()
    assert not fit.fits and fit.free == 8 * GIB - _unified_memory.HEADROOM
    with pytest.raises(RuntimeError, match="pinned"):
        job(swap=True)._fitting()
    assert short_of_memory.installed == []
