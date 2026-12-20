# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Changes to other packages' modules, made when those modules are imported, so that importing meepsquared does not
import them.

Some modules initialize CUDA when they are imported: TRL's GRPOTrainer imports TRL's vLLM generation, which imports
bitsandbytes, which asks PyTorch for the GPU. PyTorch takes another allocator only before CUDA is initialized, and
a training the person chose to swap installs one (meepsquared._managed) once its job is read, after meepsquared is
imported. So meepsquared changes such a module when it is imported, or at once when it already is.
"""

import importlib.abc
import sys
from typing import Callable, Dict, List

_waiting: Dict[str, List[Callable]] = {}


class _AfterImport(importlib.abc.MetaPathFinder):
    """Finds a waited-for module with the other finders, and runs the changes waiting for it after the module ran."""

    def find_spec(self, name, path=None, target=None):
        if name not in _waiting:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        run_module = spec.loader.exec_module

        def exec_module(module):
            run_module(module)
            for change in _waiting.pop(name, []):
                change(module)

        spec.loader.exec_module = exec_module
        return spec


def when_imported(name: str, change: Callable) -> None:
    """change(module) once the module `name` is imported: now when it is, else right after its import."""
    module = sys.modules.get(name)
    if module is not None:
        change(module)
        return
    _waiting.setdefault(name, []).append(change)
    if not any(isinstance(finder, _AfterImport) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AfterImport())
