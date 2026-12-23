# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from meepsquared import MeepLanguageModel, _checkpointing, _compile


def test_the_layer_class_is_compiled_once(tiny_model):
    model = MeepLanguageModel.get_peft_model(tiny_model, r=4, use_gradient_checkpointing=False, compile_layers=True)
    assert model._meepsquared_compile_layers is True
    layer_cls = type(_checkpointing.layers(model)[0])
    original = layer_cls.forward
    try:
        assert _compile.apply(model, backend="eager") == 2
        compiled = layer_cls.forward
        assert compiled is not original
        assert _compile.apply(model, backend="eager") == 2
        assert layer_cls.forward is compiled
        ids = torch.tensor([[3, 4, 5, 6]])
        out = model(input_ids=ids, labels=ids)
        assert torch.isfinite(out.loss)
    finally:
        _compile.uncompiled(model)
    assert layer_cls.forward is original


@pytest.mark.parametrize("name, checkpointed", [("tiny_model", 1), ("tiny_gemma4", 4)])
def test_compiled_layers_are_recomputed_as_laid_out(request, name, checkpointed):
    """The checkpointed layers alone go through the checkpoint function, and the gradients are those of the layers as
    they are. The backend chooses what a compiled layer saves for its backward pass, as Inductor does."""
    model = MeepLanguageModel.get_peft_model(request.getfixturevalue(name), r=4, compile_layers=True,
                                             use_gradient_checkpointing=checkpointed)
    model.train()
    # Lengths that come back after others were compiled
    lengths = (4, 7, 12, 4, 7)

    def gradients():
        model.zero_grad()
        for length in lengths:
            ids = torch.arange(3, 3 + length)[None] % 10
            model(input_ids=ids, labels=ids).loss.backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    expected = gradients()
    recomputed = []
    for index, layer in enumerate(_checkpointing.layers(model)):
        def counting(function, *args, index=index, checkpoint=layer._gradient_checkpointing_func):
            recomputed.append(index)
            return checkpoint(function, *args)

        layer._gradient_checkpointing_func = counting
    try:
        _compile.apply(model, backend="aot_eager_decomp_partition")
        found = gradients()
    finally:
        _compile.uncompiled(model)
    assert recomputed == [*range(checkpointed)] * len(lengths)
    assert found.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(found[name], expected[name], rtol=1e-4, atol=1e-5)


def test_bitsandbytes_layers_stay_outside_the_compiled_region(tiny_model):
    bnb = pytest.importorskip("bitsandbytes")
    model = MeepLanguageModel.get_peft_model(tiny_model, r=4, use_gradient_checkpointing=False, compile_layers=True)
    try:
        _compile.apply(model, backend="eager")
        assert getattr(bnb.nn.Linear4bit.forward, "_meepsquared_outside", False)
    finally:
        _compile.uncompiled(model)


def test_the_recompile_limit_lets_every_kind_of_layer_compile(tiny_model):
    """Dynamo's limit is raised to two versions per layer, and never lowered."""
    import torch._dynamo.config as dynamo_config

    model = MeepLanguageModel.get_peft_model(tiny_model, r=4, use_gradient_checkpointing=False, compile_layers=True)
    before = dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit
    try:
        dynamo_config.recompile_limit = 1
        _compile.apply(model, backend="eager")
        assert dynamo_config.recompile_limit == _compile.recompile_limit_for(2) == 4
        dynamo_config.recompile_limit = 1000
        _compile.apply(model, backend="eager")
        assert dynamo_config.recompile_limit == 1000
    finally:
        _compile.uncompiled(model)
        dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit = before
