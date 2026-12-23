# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys

import pytest

from meepsquared import _linear_attention


@pytest.mark.skipif(sys.platform != "linux", reason="meepsquared installs flash-linear-attention on Linux")
def test_the_pinned_kernels_import():
    assert _linear_attention.available() is True


@pytest.mark.parametrize("missing", ["fla", "fla.ops"])
def test_fla_without_its_kernels_is_not_available(monkeypatch, missing):
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None if name == missing else find(name, *args))
    assert _linear_attention.available() is False


@pytest.mark.skipif(sys.platform != "linux", reason="meepsquared installs flash-linear-attention on Linux")
def test_installed_kernels_that_do_not_import_are_an_error(monkeypatch):
    # None in sys.modules makes the import fail as a module that moved does
    monkeypatch.setitem(sys.modules, "fla.modules.causal_conv1d", None)
    with pytest.raises(ImportError):
        _linear_attention.available()
