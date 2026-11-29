"""FSLA sequence mixer for zoology: a thin adapter over `fla.layers.FSLA`, as `gla.py` adapts fla's GLA.

It adds zoology's mixer convention and nothing else: the model builds ``mixer(d_model=..., layer_idx=..., **kwargs)``
from a serializable kwargs dict and calls ``mixer(x)`` expecting a tensor. ``routing`` is fsla's own declaration, a
``fsla.Routing`` as JSON (``fla.layers.fsla.encode``), and every other argument keeps fsla's name; everything is
validated and refused by fsla, never here.
"""
from __future__ import annotations

from typing import Optional

import torch.nn as nn
from fla.layers.fsla import FSLA


class FSLAMixer(nn.Module):
    """zoology's mixer over fla's FSLA layer: ``d_model`` is the layer's ``hidden_size`` and ``n_heads`` its
    ``num_heads``, zoology's names for them; ``routing`` and ``d_v`` are fsla's."""

    def __init__(self, d_model: int, layer_idx: Optional[int] = None, *, n_heads: int, routing: dict, d_v: int = 64):
        super().__init__()
        self.layer = FSLA(hidden_size=d_model, num_heads=n_heads, routing=routing, d_v=d_v, layer_idx=layer_idx)

    def forward(self, x):
        return self.layer(x)[0]

    def state_size(self, sequence_length: Optional[int] = None, **kwargs) -> int:
        return self.layer.state_size(sequence_length)
