"""Role options ``order <column>`` and ``rank <column>`` (``b: jets btag 4 order pt rank btag``), on the HH -> 4b
example.

    order <column>   the selected members are presented by decreasing <column>; the selection is unchanged
    rank <column>    extra input channel of the role: position of the member when the selected members are
                     ranked by <column> (selection direction; ties: highest pT, then file order) / (n - 1)

Checked here:
  * the grammar, its defaults (none of the two: the default loader and network) and its errors, among
    them the bare ``rank`` without a column;
  * loader: same members with and without ``order``, slots in decreasing pT, absent slots last, ``rank`` =
    position in the b-tag ordering / 3 and attached to its jet; the ``other`` role is untouched; ``rank``
    by another column than the selection's (ties, ``lowest``); with tied b tags and tied pT, ``rank btag``
    is the position in the selection with and without ``order``; the validator names a missing rank column;
  * network: ``rank`` is one more input of the b embedding only (not of the context objects);
  * permutation invariance of the candidates. With ``symmetric_pairs`` (the dijet level exchange symmetric;
    the quadjet level is symmetric in every network) the logits do not depend on the order of the four
    candidates, with or without ``rank`` -- except through ``reflect_eta``, which flips every eta by the
    sign of slot 0 of the first role: a permutation that brings a jet of the opposite eta sign to slot 0
    mirrors the event, and the network is not mirror symmetric. The ordered dijet level is not invariant.
"""

from __future__ import annotations

import copy
import itertools

import h5py
import numpy as np
import pytest
import torch
import yaml
from helpers import build, hh4b_config, permuted

from corenet.data.h5 import H5Dataset
from corenet.models.config import ConfigError, parse_config
from corenet.models.network import CoReNet

PERMS = [list(p) for p in itertools.permutations(range(4))]

# run -> (b role line, training.symmetric_pairs)
RUNS = {
    "btag-symmetric": ("jets btag 4", True),
    "pt-symmetric": ("jets btag 4 order pt", True),
    "pt-symmetric-rank": ("jets btag 4 order pt rank btag", True),
    "pt-ordered": ("jets btag 4 order pt", False),
}


def cfg_of(b="jets btag 4", symmetric_pairs=None, reflect_eta=None):
    return hh4b_config(b, symmetric_pairs, reflect_eta)


def spec_of(run, reflect_eta=None):
    return parse_config(cfg_of(*RUNS[run], reflect_eta=reflect_eta))


# ----------------------------------------------------------------------------------- configuration
def test_grammar_and_defaults():
    r = parse_config(cfg_of()).roles["b"]
    assert (r.order, r.rank, r.columns) == (None, None, ("btag", "pt"))
    spec = parse_config(cfg_of("jets btag 4 order pt rank btag"))
    r = spec.roles["b"]
    assert (r.selector, r.n, r.ascending, r.order, r.rank) == (
        "btag",
        4,
        False,
        "pt",
        "btag",
    )
    assert spec.features_of("b") == ["pt", "eta", "phi", "mass", "rank"]
    assert spec.features_of("other") == ["pt", "eta", "phi", "mass"]  # the role only
    r = parse_config(cfg_of("jets btag 4 lowest order mass")).roles["b"]
    assert (r.ascending, r.order, r.rank, r.columns) == (
        True,
        "mass",
        None,
        ("btag", "pt", "mass"),
    )
    assert parse_config(cfg_of("jets btag 4 rank btag")).roles["b"].order is None
    r = parse_config(cfg_of("jets btag 4 rank qgl")).roles["b"]
    assert (r.rank, r.columns) == ("qgl", ("btag", "pt", "qgl"))
    for bare in ("jets btag 4 rank", "jets btag 4 order pt rank"):
        with pytest.raises(
            ConfigError, match=r"'rank' needs its column, 'rank <column>'"
        ):
            parse_config(cfg_of(bare))
    for bad in (
        "jets btag 4 rank btag order pt",
        "jets btag 4 order",
        "jets btag 4 order pt lowest",
    ):
        with pytest.raises(ConfigError, match=r"objects\.b"):
            parse_config(cfg_of(bad))
    cfg = cfg_of()
    for bad in ("jets rest 8 rank btag", "jets rest 8 order pt"):
        cfg["objects"]["other"] = bad
        with pytest.raises(ConfigError, match="rest"):
            parse_config(cfg)
    cfg = cfg_of("jets btag 4 rank btag")
    cfg["objects"]["jets"]["features"] = ["pt", "eta", "phi", "mass", "rank"]
    with pytest.raises(ConfigError, match="already has"):
        parse_config(cfg)


# ----------------------------------------------------------------------------------- the loader
@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """Synthetic hh4b file (4-8 jets, 0/1 btag); the first 40 events cut down to 2 or 3 jets."""
    from synthetic import write_synthetic

    path = write_synthetic(tmp_path_factory.mktemp("order") / "s.h5", "hh4b", n=600)
    with h5py.File(path, "r+") as f:
        mask = f["INPUTS/Source/MASK"][...]
        mask[:20, 2:] = False
        mask[20:40, 3:] = False
        f["INPUTS/Source/MASK"][...] = mask
    with h5py.File(path, "r") as f:
        cols = {k: f[f"INPUTS/Source/{k}"][...] for k in ("MASK", "pt", "btag")}
    return path, cols


def test_loader_order_and_rank(sample):
    path, cols = sample
    ds = {k: H5Dataset(path, parse_config(cfg_of(v[0]))) for k, v in RUNS.items()}
    ds["rank"] = H5Dataset(path, parse_config(cfg_of("jets btag 4 rank btag")))
    ref, a, b = ds["btag-symmetric"], ds["pt-symmetric"], ds["pt-symmetric-rank"]
    n = len(ref)
    assert a.inputs["b"].shape == (n, 5, 4) and b.inputs["b"].shape == (n, 6, 4)
    for d in ds.values():  # the other jets, the event scalars: untouched
        assert torch.equal(d.inputs["other"], ref.inputs["other"])
        assert torch.equal(d.inputs["event"], ref.inputs["event"])
    assert torch.equal(ds["pt-ordered"].inputs["b"], a.inputs["b"])
    # rank by the selection column, without order: the default tensor plus the channel 0, 1/3, 2/3, 1
    # (-1 in an absent slot)
    r = ds["rank"].inputs["b"]
    assert torch.equal(r[:, [0, 1, 2, 3, 5]], ref.inputs["b"])
    present = ref.inputs["b"][:, -1] > 0
    expect = torch.where(present, torch.arange(4) / 3.0, torch.tensor(-1.0))
    assert torch.equal(r[:, 4], expect.float())
    assert (~present).any()  # the file has events with absent candidates
    # B = A plus the rank channel
    assert torch.equal(b.inputs["b"][:, [0, 1, 2, 3, 5]], a.inputs["b"])
    for i in range(n):
        jets = np.flatnonzero(cols["MASK"][i])
        by_btag = sorted(jets, key=lambda j: (-cols["btag"][i, j], -cols["pt"][i, j]))[
            :4
        ]
        k = len(by_btag)
        assert ref.selected["b"][i].tolist() == by_btag + [-1] * (4 - k)
        # same members, decreasing pT, absent slots last
        by_pt = sorted(by_btag, key=lambda j: -cols["pt"][i, j])
        assert a.selected["b"][i].tolist() == by_pt + [-1] * (4 - k), i
        assert b.selected["b"][i].tolist() == a.selected["b"][i].tolist()
        assert np.array_equal(a.inputs["b"][i, 0, :k].numpy(), cols["pt"][i, by_pt])
        assert (a.inputs["b"][i, :, k:] == -1).all()
        # rank = position in the b-tag ordering / 3, attached to its jet
        rank = [by_btag.index(j) / 3 for j in by_pt] + [-1] * (4 - k)
        assert np.allclose(b.inputs["b"][i, 4].numpy(), rank, atol=1e-7), i
    # the two orders differ in a good fraction of the events (the test is not vacuous)
    assert (a.selected["b"] != ref.selected["b"]).any(1).mean() > 0.3


@pytest.mark.parametrize(
    "line,col,lowest",
    [
        ("jets btag 4 rank pt", "pt", False),
        ("jets btag 4 lowest rank pt", "pt", True),
        ("jets pt 4 rank btag", "btag", False),  # 0/1 values: many ties
    ],
)
def test_rank_by_another_column(sample, line, col, lowest):
    """Position of each selected jet when the selected jets are ranked by ``col`` (highest first, lowest
    first with ``lowest``; ties: highest pT, then file order), / 3; the values of ``col`` are not an input."""
    path, cols = sample
    ds = H5Dataset(path, parse_config(cfg_of(line)))
    x = ds.inputs["b"]
    assert x.shape[1] == 6  # pt, eta, phi, mass, rank, presence
    sign = 1 if lowest else -1
    ties = 0
    for i in range(len(ds)):
        sel = [j for j in ds.selected["b"][i].tolist() if j >= 0]
        by = sorted(
            range(len(sel)),
            key=lambda s: (sign * cols[col][i, sel[s]], -cols["pt"][i, sel[s]], sel[s]),
        )
        ties += len({cols[col][i, j] for j in sel}) < len(sel)
        expect = [by.index(s) / 3 for s in range(len(sel))] + [-1] * (4 - len(sel))
        assert x[i, 4].tolist() == pytest.approx(expect, abs=1e-7), i
    assert col != "btag" or ties > 100  # the tie rule is exercised


def test_rank_of_the_selection_column_with_ties(sample, tmp_path):
    """``rank btag`` on a line selecting by ``btag`` is the position in the selection (the former bare
    ``rank``) in every event, with and without ``order pt``, also when b tags and pT are tied: the ties
    are broken as in the selection (highest pT, then file order)."""
    src, _ = sample
    path = tmp_path / "ties.h5"
    path.write_bytes(src.read_bytes())
    with h5py.File(path, "r+") as f:
        pt, btag = f["INPUTS/Source/pt"][...], f["INPUTS/Source/btag"][...]
        # jets 0 and 1: same pT and b tag
        pt[40:200, 1], btag[40:200, 1] = (pt[40:200, 0], btag[40:200, 0])
        btag[200:300, :] = 1.0  # every jet tagged
        f["INPUTS/Source/pt"][...], f["INPUTS/Source/btag"][...] = pt, btag
    plain = H5Dataset(path, parse_config(cfg_of("jets btag 4")))
    present = plain.inputs["b"][:, -1] > 0
    for line in ("jets btag 4 rank btag", "jets btag 4 order pt rank btag"):
        ds = H5Dataset(path, parse_config(cfg_of(line)))
        pos = {  # position in the selection of every selected jet
            (i, j): s / 3
            for i, row in enumerate(plain.selected["b"].tolist())
            for s, j in enumerate(row)
        }
        expect = [
            [pos[i, j] if j >= 0 else -1.0 for j in row]
            for i, row in enumerate(ds.selected["b"].tolist())
        ]
        assert torch.equal(
            ds.inputs["b"][:, 4], torch.tensor(expect, dtype=torch.float32)
        ), line
    assert torch.equal(
        H5Dataset(path, parse_config(cfg_of("jets btag 4 rank btag"))).inputs["b"][
            :, 4
        ],
        torch.where(present, torch.arange(4) / 3.0, torch.tensor(-1.0)).float(),
    )


def test_validator_names_a_missing_rank_column(sample, tmp_path):
    from corenet import validate

    path, _ = sample
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(cfg_of("jets btag 4 rank qgl")))
    errors = validate.validate(cfg, path).errors
    assert any("INPUTS/Source/qgl" in e and "not found" in e for e in errors), errors


# ----------------------------------------------------------------------------------- the network
@pytest.mark.parametrize("symmetric_pairs", [None, True])
def test_rank_is_an_input_of_the_candidates_only(symmetric_pairs):
    """``rank btag`` adds one input to the b embedding only (not to the context objects or the other
    role): the same state-dict keys, d / 2 = 4 more weights (phase-symmetric layer)."""
    base, rank = (
        CoReNet(parse_config(cfg_of(b, symmetric_pairs)), device="cpu")
        for b in ("jets btag 4", "jets btag 4 rank btag")
    )
    assert base._extras("b") == [] and rank._extras("b") == ["rank"]
    assert rank._extras("other") == []
    assert base.leaf_embed["b"].embed.features == 4
    assert rank.leaf_embed["b"].embed.features == 5
    # the context objects carry no rank
    assert rank.context["HH"].embed.embed.features == 4
    sb, sr = base.state_dict(), rank.state_dict()
    assert list(sb) == list(sr)
    changed = [k for k in sb if sb[k].shape != sr[k].shape]
    assert changed and all(k.startswith("leaf_embed.b.embed.") for k in changed)
    n = [
        sum(p.numel() for p in m.parameters() if p.requires_grad) for m in (base, rank)
    ]
    assert n == [1444, 1448]


def test_rank_channel_is_used():
    """Changing the rank channel changes the output."""
    model, x = build(
        spec_of("pt-symmetric-rank", False),
        rank="pt-symmetric-rank" == "pt-symmetric-rank",
    )
    model.eval()
    y = {**x, "b": x["b"].clone()}
    y["b"][:, 4] = 1 - y["b"][:, 4]
    with torch.no_grad():
        assert not torch.allclose(model(x)["logits"], model(y)["logits"], atol=1e-3)


@pytest.mark.parametrize("run", ["pt-symmetric", "pt-symmetric-rank"])
def test_candidate_permutation_invariance(run):
    """``symmetric_pairs`` (both levels exchange symmetric), no eta reflection: the logits and the set of view
    scores are the same for all 24 orders of the four candidates, in train mode (ghost batches, batch
    statistics) and in eval mode."""
    model, x = build(spec_of(run, False), rank=run == "pt-symmetric-rank")
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(mode == "train")

            # a copy, so that every forward starts from the same GBN state
            def forward(inp):
                return copy.deepcopy(model)(inp)

            out = forward(x)
            for perm in PERMS[1:]:
                p = forward(permuted(x, perm))
                assert torch.allclose(p["logits"], out["logits"], atol=1e-5), (
                    mode,
                    perm,
                )
                assert torch.allclose(
                    p["views"]["HH"].sort(dim=1).values,
                    out["views"]["HH"].sort(dim=1).values,
                    atol=1e-5,
                ), (mode, perm)


@pytest.mark.parametrize("run", ["pt-symmetric", "pt-symmetric-rank"])
def test_reflect_eta_is_the_only_order_dependence(run):
    """With ``reflect_eta`` (the default, and the setting of the trainings) every eta is multiplied by the
    sign of eta of slot 0 of the b role. A permutation that keeps slot 0 changes nothing; one that brings
    another jet to slot 0 leaves exactly the events unchanged whose new slot-0 jet has the same eta sign,
    and mirrors the others, which changes their logits. (Eval mode: every event on its own.)"""
    model, x = build(spec_of(run, True), rank=run == "pt-symmetric-rank")
    model.eval()
    with torch.no_grad():
        out = model(x)["logits"]
        n_mirrored = 0
        for perm in PERMS[1:]:
            p = model(permuted(x, perm))["logits"]
            same_sign = (x["b"][:, 1, perm[0]] < 0) == (x["b"][:, 1, 0] < 0)
            assert torch.allclose(p[same_sign], out[same_sign], atol=1e-5), perm
            if perm[0] == 0:
                assert same_sign.all()
            else:
                diff = (p[~same_sign] - out[~same_sign]).abs().max(dim=1).values
                assert (~same_sign).sum() > 10 and (diff > 1e-4).float().mean() > 0.9, (
                    perm
                )
                n_mirrored += 1
        assert n_mirrored == 18
        # mirroring the event by hand reproduces the permuted output: nothing else depends on the order
        flipped = {k: v.clone() for k, v in x.items()}
        for k in ("b", "other"):
            flipped[k][:, 1] = -flipped[k][:, 1]
        perm = [1, 0, 2, 3]
        assert torch.allclose(
            model(permuted(flipped, perm))["logits"],
            model(permuted(x, perm))["logits"],
            atol=1e-5,
        )


def test_ordered_dijets_depend_on_the_candidate_order():
    """Sensitivity guard: pt-ordered (ordered dijet level) fails the same check."""
    model, x = build(
        spec_of("pt-ordered", False), rank="pt-ordered" == "pt-symmetric-rank"
    )
    with torch.no_grad():
        for mode in ("train", "eval"):
            model.train(mode == "train")
            out = copy.deepcopy(model)(x)
            for perm in PERMS[1:]:
                p = copy.deepcopy(model)(permuted(x, perm))
                assert not torch.allclose(p["logits"], out["logits"], atol=1e-3), (
                    mode,
                    perm,
                )


@pytest.mark.parametrize("reflect_eta", [False, True])
def test_pt_order_against_btag_order_through_the_loader(sample, reflect_eta):
    """The same network (``symmetric_pairs``) on the loader's tensors in b-tag order (btag-symmetric) and in pT order
    (pt-symmetric). Without ``reflect_eta`` the outputs agree for every event. With it they agree exactly for the events
    whose leading-pT candidate and first b-tag-ordered candidate have the same eta sign."""
    path, _ = sample
    bt = H5Dataset(path, spec_of("btag-symmetric", reflect_eta))
    a = H5Dataset(path, spec_of("pt-symmetric", reflect_eta))
    torch.manual_seed(0)
    model = CoReNet(spec_of("pt-symmetric", reflect_eta), device="cpu")
    model.updateMeanStd(a.inputs)
    model.initMeanStd()
    model.eval()
    with torch.no_grad():
        ya, yv = model(a.inputs)["logits"], model(bt.inputs)["logits"]
    same_sign = (a.inputs["b"][:, 1, 0] < 0) == (bt.inputs["b"][:, 1, 0] < 0)
    assert torch.allclose(ya[same_sign], yv[same_sign], atol=1e-5)
    if reflect_eta:
        assert (~same_sign).float().mean() > 0.1
        diff = (ya[~same_sign] - yv[~same_sign]).abs().max(dim=1).values
        assert (diff > 1e-4).float().mean() > 0.9
    else:
        assert torch.allclose(ya, yv, atol=1e-5)
