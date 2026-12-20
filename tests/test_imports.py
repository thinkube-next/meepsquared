# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Importing meepsquared does not import the modules that initialize CUDA, and still changes them once they are
imported: PyTorch takes the allocator of a training the person chose to swap only before CUDA is initialized."""

import subprocess
import sys
import types

from meepsquared import _imports


def test_importing_meepsquared_leaves_trls_vllm_generation_and_bitsandbytes_unimported():
    found = subprocess.run([sys.executable, "-c", "import sys, meepsquared; print(sorted(m for m in ("
                            "'trl.generation.vllm_generation', 'trl.trainer.grpo_trainer', 'bitsandbytes') "
                            "if m in sys.modules))"], capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "[]"


def test_grpo_trainer_is_changed_once_trl_imports_it():
    found = subprocess.run([sys.executable, "-c", "import meepsquared\nfrom trl import GRPOTrainer\n"
                            "print(getattr(GRPOTrainer.__init__, '_meepsquared', False))"],
                           capture_output=True, text=True, check=True)
    assert found.stdout.strip().splitlines()[-1] == "True"


def test_a_module_already_imported_is_changed_at_once(monkeypatch):
    module = types.ModuleType("meep_test_imported")
    monkeypatch.setitem(sys.modules, "meep_test_imported", module)
    _imports.when_imported("meep_test_imported", lambda m: setattr(m, "changed", True))
    assert module.changed


def test_a_module_is_changed_right_after_its_import(tmp_path, monkeypatch):
    (tmp_path / "meep_test_later.py").write_text("value = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = []
    _imports.when_imported("meep_test_later", lambda m: seen.append(m.value))
    import meep_test_later  # noqa: F401

    assert seen == [1]
    monkeypatch.delitem(sys.modules, "meep_test_later")
