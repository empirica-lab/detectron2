# Copyright (c) Facebook, Inc. and its affiliates.

def _restore_torchscript_api():
    """
    PyTorch 2.16 no longer exposes the TorchScript entry points (script, trace, save, ...)
    in ``torch.jit``, while they are still implemented in its private modules. fvcore calls
    ``torch.jit.script`` when it is imported, and detectron2 uses them in its box regression
    and export code, so put back the ones that are missing before anything else is imported.
    """
    import importlib

    import torch

    moved = {
        "torch.jit._script": ("script", "script_method", "interface"),
        "torch.jit._trace": ("trace", "trace_module"),
        "torch.jit._serialization": ("save", "load"),
        "torch.jit._freeze": ("freeze", "optimize_for_inference"),
        "torch.jit._async": ("fork", "wait"),
        "torch.jit._fuser": ("set_fusion_strategy",),
    }
    for module_name, names in moved.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in names:
            if not hasattr(torch.jit, name) and hasattr(module, name):
                setattr(torch.jit, name, getattr(module, name))


_restore_torchscript_api()

from .utils.env import setup_environment  # noqa: E402

setup_environment()


# This line will be programatically read/write by setup.py.
# Leave them at the bottom of this file and don't touch them.
__version__ = "0.6"
