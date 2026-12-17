"""Per-era additive logit bias (``head_era``) when ``event:`` carries one-hot ``year_*`` features."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from helpers import hh4b_config, make_inputs

from corenet.models.config import parse_config
from corenet.models.network import CoReNet
from corenet.train import HEAD_PREFIXES, freeze_heads


def test_no_era_head_with_scalar_year():
    model = CoReNet(parse_config(hh4b_config()), device="cpu")
    assert model.head_era is None
    assert not any(n.startswith("head_era.") for n, _ in model.named_parameters())


def test_era_head_with_onehot_years():
    cfg = hh4b_config()
    cfg["event"] = ["xW", "nSelJets", "xbW", "year_UL16", "year_UL17", "year_UL18"]
    spec = parse_config(cfg)
    model = CoReNet(spec, device="cpu")

    assert model.head_era is not None
    assert model.head_era.module.weight.shape == (len(spec.classes), 3)
    assert torch.all(model.head_era.module.weight == 0)

    # head_era is included in head_parameters() and kept trainable by freeze_heads()
    by_name = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES)]
    heads = model.head_parameters()
    assert [id(p) for p in heads] == [id(p) for p in by_name]
    assert any(p is model.head_era.module.weight for p in heads)

    inputs = make_inputs(n=12, seed=0)
    event = torch.zeros(12, 6)
    event[:, :3] = inputs["event"][:, :3]
    for i in range(12):
        event[i, 3 + (i % 3)] = 1.0
    inputs["event"] = event

    model.eval()
    with torch.no_grad():
        base_logits = model(inputs)["logits"].clone()

    # Setting a per-era weight shifts only that era's logits by the exact offset
    with torch.no_grad():
        model.head_era.module.weight[:, 1] = torch.tensor([0.5, -0.25, 0.75, -1.0])
        shifted_logits = model(inputs)["logits"]

    diff = shifted_logits - base_logits
    era1_mask = event[:, 4] == 1.0
    expected_shift = torch.tensor([0.5, -0.25, 0.75, -1.0])
    assert torch.allclose(
        diff[era1_mask], expected_shift.expand(int(era1_mask.sum()), -1), atol=1e-6
    )
    assert torch.allclose(
        diff[~era1_mask], torch.zeros_like(diff[~era1_mask]), atol=1e-6
    )

    # Freezing keeps head_era trainable and gradients flow into it
    freeze_heads(model)
    assert model.head_era.module.weight.requires_grad
    model.train()
    model.setGhostBatches(0)
    out = model(inputs)["logits"]
    loss = F.cross_entropy(out, torch.zeros(12, dtype=torch.long))
    loss.backward()
    assert model.head_era.module.weight.grad is not None
    assert model.head_era.module.weight.grad.abs().sum().item() > 0
