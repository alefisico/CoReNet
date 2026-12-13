"""Helpers shared by the tests.

* The HH -> 4b example network on random inputs (tests/test_symmetric_pairs.py,
  tests/test_candidate_order.py): ``hh4b_config``, ``make_inputs``, ``permuted``, ``build``.
* A short corenet-train run on a synthetic HH -> 4b file (tests/test_train.py,
  tests/test_recipe_options.py): ``train_hh4b``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import yaml

from corenet import train
from corenet.models.network import CoReNet

REPO = Path(__file__).resolve().parent.parent
HH4B = REPO / "examples/hh4b/hh4b.yaml"


def hh4b_config(b=None, symmetric_pairs=None, reflect_eta=None) -> dict:
    """examples/hh4b/hh4b.yaml with the ``b`` role line, ``training.symmetric_pairs`` and
    ``training.reflect_eta`` replaced where given."""
    cfg = yaml.safe_load(HH4B.read_text())
    if b is not None:
        cfg["objects"]["b"] = b
    if symmetric_pairs is not None:
        cfg["training"]["symmetric_pairs"] = symmetric_pairs
    if reflect_eta is not None:
        cfg["training"]["reflect_eta"] = reflect_eta
    return cfg


def make_inputs(n=64, seed=0, rank=False):
    """Random inputs in the loader layout: 4 ``b`` jets and 8 ``other`` jets in decreasing-pT slot
    order (pt, eta, phi, mass, [rank,] presence flag) and the event scalars nSelJets, HT; with
    ``rank`` the ``b`` jets carry a random rank channel (a permutation of 0, 1/3, 2/3, 1)."""
    g = torch.Generator().manual_seed(seed)

    def jets(k, extra=False):
        pt = (30 + 120 * torch.rand(n, k, generator=g)).sort(dim=1, descending=True)
        eta = 4.8 * torch.rand(n, k, generator=g) - 2.4
        phi = math.tau * torch.rand(n, k, generator=g) - math.pi
        m = 5 + 20 * torch.rand(n, k, generator=g)
        chans = [pt.values, eta, phi, m]
        if extra:
            chans.append(torch.rand(n, k, generator=g).argsort(dim=1) / (k - 1))
        return torch.stack([*chans, torch.ones(n, k)], dim=1)

    event = torch.stack(
        [torch.full((n,), 12.0), 200 + 400 * torch.rand(n, generator=g)], dim=1
    )
    return {"b": jets(4, rank), "other": jets(8), "event": event}


def permuted(x, perm):
    """The inputs with the ``b`` slots in the order ``perm``."""
    return {**x, "b": x["b"][:, :, perm]}


def build(spec, rank=False, warm=3):
    """(network, inputs): frozen input statistics and, after ``warm`` train-mode forwards with 4
    ghost batches, non-trivial running statistics in every GBN; the network is left in train mode."""
    torch.manual_seed(0)
    model = CoReNet(spec, device="cpu")
    x = make_inputs(rank=rank)
    model.updateMeanStd(x)
    model.initMeanStd()
    model.train()
    model.setGhostBatches(4)
    with torch.no_grad():
        for i in range(warm):
            model(make_inputs(seed=100 + i, rank=rank))
    return model, x


def train_hh4b(
    data: Path,
    out_dir: Path,
    *extra: str,
    epochs: int = 2,
    batch_size: int = 128,
    freeze_epoch: int = 1,
) -> dict:
    """corenet-train with examples/hh4b/hh4b.yaml on ``data`` on the CPU: fold 0 held out, fold 1
    for validation; returns the history."""
    train.main(
        [
            "--config",
            str(HH4B),
            "--input",
            str(data),
            "--output-dir",
            str(out_dir),
            "--fold",
            "0",
            "--exclude-folds",
            "1",
            "--epochs",
            str(epochs),
            "--batch-size-init",
            str(batch_size),
            "--freeze-epoch",
            str(freeze_epoch),
            "--device",
            "cpu",
            *extra,
        ]
    )
    return json.loads((out_dir / "history_fold0.json").read_text())
