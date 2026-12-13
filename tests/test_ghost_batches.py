"""The ghost-batch count of ``GhostBatchNorm1d`` is kept as a Python int for the forward pass; the buffers
``nGhostBatches`` and ``ghost_batch_size`` stay in the state dict. Checked here: the int follows
``setGhostBatches`` and every ``load_state_dict`` (without a call to ``setGhostBatches``), the buffer
``ghost_batch_size`` is updated by a training-mode forward as before, and a loaded copy gives the same
training-mode outputs."""

from __future__ import annotations

import copy

import torch
from helpers import hh4b_config, make_inputs

from corenet.models.blocks import GhostBatchNorm1d
from corenet.models.config import parse_config
from corenet.models.network import CoReNet


def test_block_follows_set_and_load():
    torch.manual_seed(0)
    a = GhostBatchNorm1d(8, conv=True, device="cpu")
    keys = {k: (v.shape, v.dtype) for k, v in a.state_dict().items()}
    assert "nGhostBatches" in keys and "ghost_batch_size" in keys
    a.setGhostBatches(4)
    a.train()
    x = torch.randn(64, 8, 3)
    y = a(x)
    assert int(a.ghost_batch_size) == 16 and a._n_ghost == 4
    assert {k: (v.shape, v.dtype) for k, v in a.state_dict().items()} == keys
    b = GhostBatchNorm1d(8, conv=True, device="cpu")  # count 64, size 32
    b.load_state_dict(a.state_dict())
    assert (b._n_ghost, b._ghost_batch_size) == (4, 16)
    b.train()
    a2 = copy.deepcopy(a)
    assert torch.equal(b(x), a2(x)) and y.shape == x.shape


def test_network_load_without_set():
    spec = parse_config(hh4b_config())
    torch.manual_seed(0)
    m = CoReNet(spec, device="cpu")
    x = make_inputs()
    m.updateMeanStd(x)
    m.initMeanStd()
    m.setGhostBatches(4)
    m.train()
    out = m(x)["logits"]
    n = CoReNet(spec, device="cpu")
    n.load_state_dict(m.state_dict(), strict=True)
    gbn = [g for g in n.modules() if isinstance(g, GhostBatchNorm1d)]
    assert gbn and all(g._n_ghost == 4 for g in gbn)
    n.train()
    m2 = copy.deepcopy(m)
    assert torch.equal(n(x)["logits"], m2(x)["logits"]) and out.shape == (64, 2)
