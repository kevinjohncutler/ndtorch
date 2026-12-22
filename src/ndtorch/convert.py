"""Switch a model's PyTorch convolution, batch-norm and upsampling layers to ndtorch's, in place.

Conversion changes each module's class to the ndtorch subclass of its own PyTorch class
(nn.Conv3d -> ndtorch.layers.Conv3d, nn.BatchNorm3d -> ndtorch.layers.BatchNorm3d). The module
objects, their parameters and buffers, their training/eval flag, the state_dict keys and every
`isinstance(m, nn.Conv3d)` style check stay exactly as they were; `convert(model, undo=True)`
switches back. Pooling layers are left alone: up to 3D PyTorch's are the fastest and repeatable.
"""
from __future__ import annotations

import torch.nn as nn

from . import layers

_SWAP = {nn.Conv1d: layers.Conv1d, nn.Conv2d: layers.Conv2d, nn.Conv3d: layers.Conv3d,
         nn.BatchNorm1d: layers.BatchNorm1d, nn.BatchNorm2d: layers.BatchNorm2d, nn.BatchNorm3d: layers.BatchNorm3d,
         nn.Upsample: layers.Upsample}
_UNDO = {v: k for k, v in _SWAP.items()}


def convert(model: nn.Module, undo: bool = False) -> nn.Module:
    """Convert (or, with undo=True, restore) every plain PyTorch conv / batch-norm / upsample layer; returns the model.
    Only exact PyTorch classes are switched, so a model's own subclasses are never touched."""
    table = _UNDO if undo else _SWAP
    for m in model.modules():
        cls = table.get(type(m))
        if cls is not None:
            m.__class__ = cls
    return model
