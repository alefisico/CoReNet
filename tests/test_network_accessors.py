"""``CoReNet.view_names`` and ``CoReNet.head_parameters`` on the example configurations."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from helpers import hh4b_config, make_inputs

from corenet.models.config import load_config, parse_config
from corenet.models.network import CoReNet
from corenet.train import HEAD_PREFIXES, freeze_heads

REPO = Path(__file__).resolve().parent.parent


def test_view_names_hh4b():
    model = CoReNet(parse_config(hh4b_config()), device="cpu")
    assert model.view_names("HH") == ["01|23", "02|13", "03|12"]
    model.eval()
    with torch.no_grad():
        assert model(make_inputs())["views"]["HH"].shape[1] == 3


@pytest.mark.parametrize("example", ["hh4b", "bbww", "tth"])
def test_view_names_follow_the_view_columns(example):
    model = CoReNet(
        load_config(REPO / f"examples/{example}/{example}.yaml"), device="cpu"
    )
    for h, T in model.tables.items():
        names = model.view_names(h)
        assert len(names) == T.nodes[h].n == len(set(names))
        # column v of views[h] is candidate v of the top node: its assignment, child by child
        for v, name in enumerate(names):
            slots = {s for child in T.views[v] for _, s in child}
            assert {s for _, s in T.nodes[h].candidates[v]} == slots and name


@pytest.mark.parametrize("example", ["hh4b", "bbww", "tth"])
def test_head_parameters_are_the_default_finetune_layers(example):
    model = CoReNet(
        load_config(REPO / f"examples/{example}/{example}.yaml"), device="cpu"
    )
    by_name = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES)]
    heads = model.head_parameters()
    assert [id(p) for p in heads] == [id(p) for p in by_name]
    freeze_heads(model)
    assert [p for p in model.parameters() if p.requires_grad] == heads
