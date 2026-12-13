"""``training.symmetric_pairs`` on the HH -> 4b example configuration (examples/hh4b/hh4b.yaml; H1 = [b, b]
is a node of two interchangeable leaves, HH = [H1, H2] one of two interchangeable composites).

    false (default)  H1 reads its two jets in slot order; HH uses the fixed (a+b)/2, |a-b|/2
                     (``ReinforceLayer(symmetric_pair=True)``): the network of v1.0.0
    true             H1 runs its block for both orders with the same weights and averages the outputs
                     (``ResNetBlock(symmetric_output=True)``); HH as in the default

Checked here:
  * the configuration key, its default, its type, and that the former ``pair_symmetry`` key is rejected;
  * block level: exchange invariance of ``symmetric_output`` in train and eval mode, identical GBN
    statistics for both presentations, unchanged ghost-batch splitting, no parameter or buffer added,
    and what the residual of the averaged block depends on (more than a+b with two layers, a+b only
    with one);
  * network level: with ``true`` the logits are unchanged under b-jet exchanges, in train mode (ghost
    batches) and eval mode; the default must NOT pass (sensitivity guard);
  * parameter counts and state-dict keys of both networks; GBN running statistics after training steps
    with either presentation.

A permutation of the four b slots moves jets between the two slots of a dijet AND dijets between the two
slots of a pairing (e.g. swapping slots 0 and 1 turns the pairing (02)(13) into (03)(12) with its two
dijets exchanged), so the logits are invariant only when both levels are symmetric; a single level is
tested on its block. ``reflect_eta`` keys on slot 0 of the first role, so with it on only permutations
that keep slot 0 are used.
"""

from __future__ import annotations

import copy

import pytest
import torch
from helpers import build, hh4b_config, make_inputs, permuted

from corenet.models.combinatorics import ResNetBlock
from corenet.models.config import ConfigError, parse_config
from corenet.models.network import CoReNet

# b-slot permutation -> permutation of the views {01|23}, {02|13}, {03|12}
SWAPS = [
    ([1, 0, 2, 3], [0, 2, 1]),  # the two jets of the first dijet
    ([0, 1, 3, 2], [0, 2, 1]),  # the two jets of the second dijet
    ([1, 0, 3, 2], [0, 1, 2]),  # both
    ([2, 3, 0, 1], [0, 1, 2]),  # the two dijets
]


def spec_of(symmetric_pairs, reflect_eta=False):
    return parse_config(
        hh4b_config(symmetric_pairs=symmetric_pairs, reflect_eta=reflect_eta)
    )


def swaps_for(reflect_eta):
    return [s for s in SWAPS if not reflect_eta or s[0][0] == 0]


# ----------------------------------------------------------------------------------- configuration
def test_config_key_and_default():
    cfg = hh4b_config()
    assert parse_config(cfg).training.symmetric_pairs is False
    cfg["training"]["symmetric_pairs"] = True
    assert parse_config(cfg).training.symmetric_pairs is True
    for bad in ("yes", 1, {"leaves": "output"}):
        cfg["training"]["symmetric_pairs"] = bad
        with pytest.raises(
            ConfigError, match=r"training\.symmetric_pairs must be true or false"
        ):
            parse_config(cfg)
    cfg = hh4b_config()
    cfg["training"]["pair_symmetry"] = {"leaves": "output"}
    with pytest.raises(ConfigError, match=r"unknown keys \['pair_symmetry'\]"):
        parse_config(cfg)


@pytest.mark.parametrize("symmetric_pairs", [None, False, True])
def test_blocks_follow_the_configuration(symmetric_pairs):
    model = CoReNet(spec_of(symmetric_pairs), device="cpu")
    h1, hh = model.resnet["H1"], model.resnet["HH"]
    assert h1.symmetric_output is bool(symmetric_pairs)
    assert not any(r.symmetric_pair for r in h1.reinforce)
    assert not hh.symmetric_output and all(r.symmetric_pair for r in hh.reinforce)


# ----------------------------------------------------------------------------------- the block
D, BS, P = 8, 64, 3
PAIRS = [[2 * p, 2 * p + 1] for p in range(P)]
EXCHANGE = [1, 0, 3, 2, 5, 4]  # the two children of every parent


def make_block(nLayers=2, xx0Update=True, **kw):
    torch.manual_seed(1)
    return ResNetBlock(
        D,
        PAIRS,
        phase_symmetric=True,
        device="cpu",
        nLayers=nLayers,
        xx0Update=xx0Update,
        **kw,
    )


def block_inputs(seed=2):
    g = torch.Generator().manual_seed(seed)
    x0, xx0 = torch.randn(BS, D, 2 * P, generator=g), torch.randn(BS, D, P, generator=g)
    return torch.relu(x0), torch.relu(xx0), x0, xx0  # x, xx, x0, xx0


def exchanged(args):
    x, xx, x0, xx0 = args
    return x[:, :, EXCHANGE], xx, x0[:, :, EXCHANGE], xx0


def test_block_adds_no_parameters_or_buffers():
    ordered, output = make_block(), make_block(symmetric_output=True)
    so, sy = ordered.state_dict(), output.state_dict()
    assert list(so) == list(sy)
    assert all(so[k].shape == sy[k].shape and torch.equal(so[k], sy[k]) for k in so)
    assert not any("sym" in k for k in sy)
    assert [n for n, _ in ordered.named_parameters()] == [
        n for n, _ in output.named_parameters()
    ]


@pytest.mark.parametrize("top", [False, True])
def test_block_exchange_invariance_train_and_eval(top):
    """Both presentations give the same outputs in train mode (ghost batches) and leave the same running
    statistics, which then give the same eval-mode outputs; the ordered block does neither."""
    args = block_inputs()

    def run(block, a):
        out = block(*a)
        return torch.cat(out, 1) if isinstance(out, tuple) else out

    for symmetric in (True, False):
        b1 = make_block(xx0Update=not top, symmetric_output=symmetric)
        b2 = copy.deepcopy(b1)
        for b in (b1, b2):
            b.train()
            b.setGhostBatches(4)
        with torch.no_grad():
            for i in range(3):  # running statistics from either presentation
                a = block_inputs(seed=10 + i)
                b1(*a)
                b2(*exchanged(a))
            stats = [
                torch.allclose(m1, m2, atol=1e-5) and bool(torch.isfinite(m1).all())
                for (k, m1), m2 in zip(
                    b1.state_dict().items(), b2.state_dict().values()
                )
                if k.endswith((".m", ".s"))
            ]
            train_same = torch.allclose(
                run(b1, args), run(b1, exchanged(args)), atol=1e-5
            )
            b1.eval()
            eval_same = torch.allclose(
                run(b1, args), run(b1, exchanged(args)), atol=1e-5
            )
        if symmetric:
            assert train_same and eval_same and all(stats)
            # the statistics of the two child positions of the reinforce convolutions are those of
            # the same pixels (both orders in one call)
            for r in b1.reinforce:
                assert torch.allclose(r.conv.m[0, 0, 0], r.conv.m[0, 0, 1], atol=1e-5)
                assert torch.allclose(r.conv.s[0, 0, 0], r.conv.s[0, 0, 1], atol=1e-5)
        else:
            assert not train_same and not eval_same and not all(stats)


def test_block_keeps_the_ghost_batch_splitting():
    """Ghost batches are slices of the batch axis: with 4 ghost batches of 16 events, changing the events
    of the last three leaves the outputs of the first unchanged, and every GBN reports 16."""
    block = make_block(symmetric_output=True)
    block.train()
    block.setGhostBatches(4)
    a = block_inputs()
    b = [t.clone() for t in a]
    for t, other in zip(b, block_inputs(seed=3)):
        t[16:] = other[16:]
    with torch.no_grad():
        ya, ya0 = block(*a)
        yb, yb0 = block(*b)
    assert torch.equal(ya[:16], yb[:16]) and torch.equal(ya0[:16], yb0[:16])
    assert not torch.allclose(ya[16:], yb[16:])
    for g in [r.conv for r in block.reinforce] + list(block.conv):
        assert int(g.ghost_batch_size) == 16


@pytest.mark.parametrize("nLayers,more_than_sum", [(2, True), (1, False)])
def test_residual_of_the_averaged_block(nLayers, more_than_sum):
    """Move the two children against each other at fixed a + b (pixels and residuals). With two reinforce
    layers the averaged residual changes: the second layer reads a parent that went through the
    non-linearity in an order-dependent state. With one layer it is the average of a linear map over
    both orders, a function of a + b only; the activated output depends on more in both cases."""
    block = make_block(nLayers=nLayers, symmetric_output=True)
    block.eval()
    block.setGhostBatches(0)
    x, xx, x0, xx0 = block_inputs()
    delta = torch.randn(BS, D, P, generator=torch.Generator().manual_seed(5))
    shift = torch.stack([delta, -delta], dim=3).reshape(BS, D, 2 * P)
    with torch.no_grad():
        y, y0 = block(x, xx, x0, xx0)
        z, z0 = block(x + shift, xx, x0 + shift, xx0)
    assert not torch.allclose(y, z, atol=1e-3)
    assert torch.allclose(y0, z0, atol=1e-5) != more_than_sum


# ----------------------------------------------------------------------------------- the network
@pytest.mark.parametrize("reflect_eta", [False, True])
def test_jet_exchange_invariance(reflect_eta):
    model, x = build(spec_of(True, reflect_eta))
    with torch.no_grad():
        for mode in ("train", "eval"):
            # train: 4 ghost batches, statistics of the batch itself
            model.train(mode == "train")

            # a copy, so that every forward starts from the same GBN state
            def forward(inp):
                return copy.deepcopy(model)(inp)

            out = forward(x)
            for perm, views in swaps_for(reflect_eta):
                swapped = forward(permuted(x, perm))
                assert torch.allclose(swapped["logits"], out["logits"], atol=1e-5), (
                    mode,
                    perm,
                )
                assert torch.allclose(
                    swapped["views"]["HH"], out["views"]["HH"][:, views], atol=1e-5
                ), (mode, perm)


def test_ordered_dijets_are_not_exchange_invariant():
    """Sensitivity guard: with the default (dijets read in slot order) the same check fails."""
    model, x = build(spec_of(False))
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(mode == "train")
            out = copy.deepcopy(model)(x)
            for perm, _ in SWAPS:
                swapped = copy.deepcopy(model)(permuted(x, perm))
                assert not torch.allclose(
                    swapped["logits"], out["logits"], atol=1e-3
                ), (mode, perm)


@pytest.mark.parametrize("symmetric_pairs", [False, True])
def test_single_level_exchange(symmetric_pairs):
    """Each level on its own block, with the child pixels the network would feed it replaced by random
    ones: exchanging the two children of every candidate leaves HH unchanged in both networks, and H1
    unchanged only with ``symmetric_pairs``."""
    model, _ = build(spec_of(symmetric_pairs))
    model.eval()
    g = torch.Generator().manual_seed(7)
    for node, invariant in (("H1", symmetric_pairs), ("HH", True)):
        n_cand = model.tables["HH"].nodes[node].n
        x0 = torch.randn(BS, D, 2 * n_cand, generator=g)
        xx0 = torch.randn(BS, D, n_cand, generator=g)
        swap = [i ^ 1 for i in range(2 * n_cand)]
        with torch.no_grad():
            a = model.resnet[node](torch.relu(x0), torch.relu(xx0), x0, xx0)
            b = model.resnet[node](
                torch.relu(x0)[:, :, swap], torch.relu(xx0), x0[:, :, swap], xx0
            )
        a, b = (torch.cat(t, 1) if isinstance(t, tuple) else t for t in (a, b))
        assert torch.allclose(a, b, atol=1e-5) == invariant, node


def test_parameter_counts():
    """``symmetric_pairs`` adds no parameters: both networks have 1,508 parameters (1,444 trainable and
    the fixed sym / antisym kernels of HH) and the same state-dict keys and shapes."""
    models = {v: CoReNet(spec_of(v), device="cpu") for v in (False, True)}
    for model in models.values():
        assert sum(p.numel() for p in model.parameters()) == 1508
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1444
    keys = {
        v: {k: tuple(t.shape) for k, t in m.state_dict().items()}
        for v, m in models.items()
    }
    assert keys[True] == keys[False]
    fixed = {k for k in keys[False] if ".sym." in k or ".antisym." in k}
    assert len(fixed) == 4 and all(k.startswith("resnet.HH.") for k in fixed)


def test_running_statistics_do_not_depend_on_the_presentation(steps=5):
    """N optimiser steps (4 ghost batches) on batches presented as (a, b) or as (b, a): every buffer and
    parameter stays finite and the two networks agree (to float rounding; the sums run in another order)."""
    torch.manual_seed(0)
    m1 = CoReNet(spec_of(True), device="cpu")
    x = make_inputs()
    m1.updateMeanStd(x)
    m1.initMeanStd()
    m2 = copy.deepcopy(m1)
    y = (torch.arange(64) % 2).long()
    for model, perm in ((m1, [0, 1, 2, 3]), (m2, [1, 0, 3, 2])):
        model.train()
        model.setGhostBatches(4)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        for i in range(steps):
            opt.zero_grad()
            out = model(permuted(make_inputs(seed=20 + i), perm))
            torch.nn.functional.cross_entropy(out["logits"], y).backward()
            opt.step()
    s1, s2 = m1.state_dict(), m2.state_dict()
    stats = [k for k in s1 if k.endswith((".m", ".s"))]
    assert len(stats) > 20
    for k in s1:
        assert torch.isfinite(s1[k].float()).all(), k
        assert torch.allclose(s1[k].float(), s2[k].float(), atol=1e-4, rtol=1e-4), k
    # the running statistics moved away from their initial values (0 / 1) in the reinforce layers
    assert not torch.allclose(s1["resnet.H1.reinforce.1.conv.m"], torch.zeros(1))
