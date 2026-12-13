"""corenet.data.H5Dataset on the example files (examples/data/*_small.h5): tensor shapes, feature
order, presence flags and padding, the role selectors, the computed event scalars and the labels."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from corenet.data import H5Dataset
from corenet.models.config import load_config, parse_config

repo = Path(__file__).resolve().parent.parent
DATA = repo / "examples" / "data"
N_CHECK = 2000  # events checked one by one against a direct reading of the file


def _need(path):
    if not path.exists():
        pytest.skip(f"{path} not found")
    return path


def _check_flags(x):
    for k, v in x.items():
        if k == "event":
            continue
        assert set(np.unique(v[:, -1].numpy())) <= {-1.0, 1.0}, (
            f"{k}: presence flag is not +-1"
        )
        pad = v[:, -1] < 0
        assert (v.transpose(1, 2)[pad] == -1).all(), (
            f"{k}: padded slots are not -1 everywhere"
        )


def test_bbww_small():
    path = _need(DATA / "bbww_small.h5")
    spec = load_config(repo / "examples/bbww/bbww.yaml")
    ds = H5Dataset(path, spec)
    x, n = ds.inputs, len(ds)
    assert {k: tuple(v.shape) for k, v in x.items()} == {
        "b": (n, 5, 2),
        "q": (n, 5, 2),
        "lepton": (n, 7, 1),
        "met": (n, 3, 1),
        "event": (n, 2),
    }
    assert all(v.dtype == torch.float32 for v in x.values())
    _check_flags(x)
    assert (x["lepton"][:, -1] == 1).all() and (x["met"][:, -1] == 1).all(), (
        "max-1 collections are always present"
    )
    with h5py.File(path, "r") as f:
        mask = f["INPUTS/Jets/MASK"][...]
        jet = {
            k: f[f"INPUTS/Jets/{k}"][...] for k in ("pt", "eta", "phi", "mass", "btag")
        }
        lep = {
            k: f[f"INPUTS/Lepton/{k}"][...]
            for k in ("pt", "eta", "phi", "mass", "isE", "isM")
        }
        label, weight, fold = (
            f["EVENT/label"][...],
            f["EVENT/weight"][...],
            f["EVENT/fold"][...],
        )
    assert (x["event"][:, 0].numpy() == mask.sum(1)).all()  # nSelJets
    assert np.allclose(
        x["event"][:, 1].numpy(), (jet["pt"] * mask).sum(1), rtol=1e-5
    )  # HT
    for i, k in enumerate(("pt", "eta", "phi", "mass", "isE", "isM")):
        assert np.array_equal(
            x["lepton"][:, i, 0].numpy(), lep[k].astype(np.float32)
        ), k
    for i in range(N_CHECK):
        present = np.flatnonzero(mask[i])
        b_rank = sorted(present, key=lambda j: (-jet["btag"][i, j], -jet["pt"][i, j]))[
            :2
        ]
        rest = sorted(set(present) - set(b_rank), key=lambda j: -jet["pt"][i, j])[:2]
        assert np.array_equal(
            x["b"][i, 0, : len(b_rank)].numpy(), jet["pt"][i, b_rank]
        ), i  # btag-ranked, btag not a channel
        assert np.array_equal(
            x["b"][i, 3, : len(b_rank)].numpy(), jet["mass"][i, b_rank]
        ), i
        assert np.array_equal(x["q"][i, 0, : len(rest)].numpy(), jet["pt"][i, rest]), i
    assert (ds.labels.numpy() == label).all() and set(np.unique(label)) == {1, 2}
    assert np.array_equal(ds.weights.numpy(), weight) and np.array_equal(
        ds.folds.numpy(), fold
    )
    tr, va = ds.fold_indices(0)
    assert len(tr) + len(va) == n and (ds.folds.numpy()[va] == 0).all()


def test_hh4b_small():
    path = _need(DATA / "hh4b_small.h5")
    spec = load_config(repo / "examples/hh4b/hh4b.yaml")
    with h5py.File(path, "r") as f:
        mask = f["INPUTS/Source/MASK"][...]
        jet = {
            k: f[f"INPUTS/Source/{k}"][...]
            for k in ("pt", "eta", "phi", "mass", "btag")
        }
        label = f["CLASSIFICATIONS/EVENT/signal"][...]
    for rest_order in ("pt", "selector"):
        ds = H5Dataset(path, spec, rest_order=rest_order)
        x, n = ds.inputs, len(ds)
        assert (
            x["b"].shape == (n, 5, 4)
            and x["other"].shape == (n, 5, 8)
            and x["event"].shape == (n, 2)
        )
        _check_flags(x)
        for i in range(N_CHECK):
            present = np.flatnonzero(mask[i])
            order = sorted(
                present, key=lambda j: (-jet["btag"][i, j], -jet["pt"][i, j])
            )
            b = order[:4]
            rest = (
                order[4:]
                if rest_order == "selector"
                else sorted(order[4:], key=lambda j: -jet["pt"][i, j])
            )
            assert np.array_equal(x["b"][i, 0, : len(b)].numpy(), jet["pt"][i, b]), i
            assert np.array_equal(
                x["other"][i, 0, : len(rest)].numpy(), jet["pt"][i, rest[:8]]
            ), i
            assert int((x["other"][i, -1] > 0).sum()) == min(8, len(rest))
        assert np.array_equal(
            ds.labels.numpy(), label
        )  # no EVENT/label: CLASSIFICATIONS/EVENT/signal


def _hh4b_cfg(features):
    return {
        "objects": {
            "jets": {"features": features, "max": 12},
            "b": "jets btag 4",
            "other": "jets rest 8",
        },
        "event": ["nSelJets", "HT"],
        "hypotheses": {"HH": {"H1": ["b", "b"], "H2": ["b", "b"], "context": "other"}},
        "outputs": {"signal": "HH"},
        "combine": ["HH"],
    }


def test_selector_column_read_without_feature():
    """(a) `b: jets btag 4` with btag absent from features: the loader reads INPUTS/Source/btag on its own,
    the selection is the btag ranking, and the tensor holds the features only."""
    path = _need(DATA / "hh4b_small.h5")
    spec = parse_config(_hh4b_cfg(["pt", "eta", "phi", "mass"]))
    ds = H5Dataset(path, spec)
    x, n = ds.inputs, len(ds)
    assert x["b"].shape == (n, 5, 4) and x["other"].shape == (n, 5, 8)
    with h5py.File(path, "r") as f:
        mask = f["INPUTS/Source/MASK"][...]
        jet = {k: f[f"INPUTS/Source/{k}"][...] for k in ("pt", "btag")}
    for i in range(N_CHECK):
        present = np.flatnonzero(mask[i])
        b = sorted(present, key=lambda j: (-jet["btag"][i, j], -jet["pt"][i, j]))[:4]
        assert np.array_equal(x["b"][i, 0, : len(b)].numpy(), jet["pt"][i, b]), i
    # the same selection with btag as a pt-only selector would differ: the file is really read for btag
    cfg_pt = _hh4b_cfg(["pt", "eta", "phi", "mass"])
    cfg_pt["objects"]["b"] = "jets pt 4"
    assert not torch.equal(H5Dataset(path, parse_config(cfg_pt)).inputs["b"], x["b"])


def test_btag_feature_is_an_extra_channel():
    """(c) btag listed under features enters the tensor as an ordinary extra channel (and the network as an input)."""
    from corenet.models.network import CoReNet

    path = _need(DATA / "hh4b_small.h5")
    spec4, spec5 = (
        parse_config(_hh4b_cfg(["pt", "eta", "phi", "mass"])),
        parse_config(_hh4b_cfg(["pt", "eta", "phi", "mass", "btag"])),
    )
    x4, x5 = H5Dataset(path, spec4).inputs, H5Dataset(path, spec5).inputs
    n = len(x4["event"])
    assert x5["b"].shape == (n, 6, 4) and x5["other"].shape == (n, 6, 8)
    assert torch.equal(x5["b"][:, :4], x4["b"][:, :4]) and torch.equal(
        x5["b"][:, -1], x4["b"][:, -1]
    )  # same jets
    assert set(np.unique(x5["b"][:, 4][x5["b"][:, -1] > 0].numpy())) <= {
        0.0,
        1.0,
    }  # the btag column
    with h5py.File(path, "r") as f:
        mask, pt, btag = (f[f"INPUTS/Source/{k}"][...] for k in ("MASK", "pt", "btag"))
    for i in range(N_CHECK):
        present = np.flatnonzero(mask[i])
        b = sorted(present, key=lambda j: (-btag[i, j], -pt[i, j]))[:4]
        assert np.array_equal(x5["b"][i, 4, : len(b)].numpy(), btag[i, b]), i
    m4, m5 = CoReNet(spec4, device="cpu"), CoReNet(spec5, device="cpu")
    assert (
        m4._extras("b") == []
        and m5._extras("b") == ["btag"]
        and m5._extras("other") == ["btag"]
    )
    n4, n5 = (sum(p.numel() for p in m.parameters()) for m in (m4, m5))
    assert n4 == 1508 and n5 > n4, (n4, n5)
    batch = {k: v[:256] for k, v in x5.items()}
    m5.train()
    m5.updateMeanStd(batch)
    m5.initMeanStd()
    m5.eval()
    m5.setGhostBatches(0)
    with torch.no_grad():
        out = m5(batch)
    assert out["logits"].shape == (256, 2) and torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["views"]["HH"]).all()


def _brute_force(mask, cols, pt, column, n, ascending, taken=None):
    """Per-event python sort: available members by the column (lowest first when ascending), ties by highest pt."""
    out = []
    for i in range(len(mask)):
        avail = [
            j for j in np.flatnonzero(mask[i]) if taken is None or j not in taken[i]
        ]
        key = (
            (lambda j: (cols[i, j], -pt[i, j]))
            if ascending
            else (lambda j: (-cols[i, j], -pt[i, j]))
        )
        out.append(sorted(avail, key=key)[:n])
    return out


def test_generic_selectors_synthetic(tmp_path):
    """Selection by any column, highest or lowest first, against a brute-force per-event sort."""
    from synthetic import write_synthetic

    path = write_synthetic(tmp_path / "s.h5", "hh4b", n=600)
    with h5py.File(path, "r") as f:
        mask = f["INPUTS/Source/MASK"][...]
        jet = {
            k: f[f"INPUTS/Source/{k}"][...]
            for k in ("pt", "eta", "phi", "mass", "btag")
        }
    for line, column, n, asc in (
        ("jets mass 3", "mass", 3, False),
        ("jets mass 2 lowest", "mass", 2, True),
        ("jets btag 4", "btag", 4, False),
        ("jets pt 4 lowest", "pt", 4, True),
    ):
        cfg = _hh4b_cfg(["pt", "eta", "phi", "mass"])
        cfg["objects"] = {
            "jets": {"features": ["pt", "eta", "phi", "mass"], "max": 12},
            "b": line,
            "other": "jets rest 8",
        }
        ds = H5Dataset(path, parse_config(cfg))
        x = ds.inputs
        assert x["b"].shape == (600, 5, n) and x["other"].shape == (600, 5, 8)
        want = _brute_force(mask, jet[column], jet["pt"], column, n, asc)
        for i in range(600):
            b = want[i]
            assert np.array_equal(x["b"][i, 0, : len(b)].numpy(), jet["pt"][i, b]), (
                line,
                i,
            )
            assert np.array_equal(x["b"][i, 1, : len(b)].numpy(), jet["eta"][i, b]), (
                line,
                i,
            )
            assert (x["b"][i, -1, len(b) :] == -1).all()
            rest = sorted(
                set(np.flatnonzero(mask[i])) - set(b), key=lambda j: -jet["pt"][i, j]
            )[:8]
            assert np.array_equal(
                x["other"][i, 0, : len(rest)].numpy(), jet["pt"][i, rest]
            ), (line, i)
    # rest_order="selector" continues the previous line's order, lowest first included
    cfg = _hh4b_cfg(["pt", "eta", "phi", "mass"])
    cfg["objects"] = {
        "jets": {"features": ["pt", "eta", "phi", "mass"], "max": 12},
        "b": "jets mass 2 lowest",
        "other": "jets rest 8",
    }
    x = H5Dataset(path, parse_config(cfg), rest_order="selector").inputs
    for i in range(600):
        order = _brute_force(mask, jet["mass"], jet["pt"], "mass", 12, True)[i]
        rest = order[2:10]
        assert np.array_equal(
            x["other"][i, 0, : len(rest)].numpy(), jet["pt"][i, rest]
        ), i


@pytest.mark.parametrize(
    "name,group", [("hh4b_small.h5", "Source"), ("bbww_small.h5", "Jets")]
)
def test_lexicographic_order_matches_old_key(name, group):
    """The lexicographic (column, pt) sort gives the same btag selection as the former weighted key
    -(btag * 1e6 + pt) on every event of the example files."""
    path = _need(DATA / name)
    with h5py.File(path, "r") as f:
        mask = f[f"INPUTS/{group}/MASK"][...]
        pt, btag = (
            f[f"INPUTS/{group}/{k}"][...].astype(np.float32) for k in ("pt", "btag")
        )
    old = np.argsort(np.where(mask, -(btag * 1e6 + pt), np.inf), axis=1, kind="stable")
    from corenet.data.roles import _lexsort

    keys = [~mask, -btag, -pt]
    new = _lexsort(
        [
            torch.from_numpy(k).to(torch.int8)
            if k.dtype == bool
            else torch.from_numpy(k)
            for k in keys
        ]
    ).numpy()
    n_avail = mask.sum(1)
    for i in range(len(mask)):
        assert np.array_equal(old[i, : n_avail[i]], new[i, : n_avail[i]]), i


def test_missing_selector_column(tmp_path):
    """The selector column must exist in the file even when it is not a feature."""
    src = _need(DATA / "hh4b_small.h5")
    dst = tmp_path / "nobtag.h5"
    with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
        for key in (
            "INPUTS/Source/MASK",
            "INPUTS/Source/pt",
            "INPUTS/Source/eta",
            "INPUTS/Source/phi",
            "INPUTS/Source/mass",
            "CLASSIFICATIONS/EVENT/signal",
            "EVENT/weight",
            "EVENT/fold",
        ):
            g.create_dataset(key, data=f[key][:500])
    with pytest.raises(
        KeyError, match=r"missing columns \['btag'\].*selector columns \['btag'\]"
    ):
        H5Dataset(dst, parse_config(_hh4b_cfg(["pt", "eta", "phi", "mass"])))
    cfg = _hh4b_cfg(["pt", "eta", "phi", "mass"])
    cfg["objects"]["b"] = "jets pt 4"
    assert H5Dataset(dst, parse_config(cfg)).inputs["b"].shape == (
        500,
        5,
        4,
    )  # pt selector: no btag needed


def test_errors(tmp_path):
    path = _need(DATA / "bbww_small.h5")
    cfg = {
        "objects": {
            "jets": {"features": ["pt", "eta", "phi", "mass"], "max": 12},
            "b": "jets btag 2",
            "photon": {"features": ["pt", "eta", "phi"]},
        },
        "hypotheses": {"HH": {"H_bb": ["b", "b"], "X": ["b", "photon"]}},
        "outputs": {"signal": "HH"},
        "combine": ["HH"],
    }
    with pytest.raises(KeyError, match="photon"):
        H5Dataset(path, parse_config(cfg))
    cfg = {
        "objects": {
            "jets": {"features": ["pt", "eta", "phi", "mass"], "max": 12},
            "b": "jets btag 4",
        },
        "hypotheses": {"HH": {"H1": ["b", "b"], "H2": ["b", "b"]}},
        "outputs": {"signal": "HH"},
        "combine": ["HH"],
    }
    with pytest.raises(
        ValueError, match="labels"
    ):  # bbWW labels 1, 2 with a single output
        H5Dataset(path, parse_config(cfg))


def test_fold_rule():
    """fold_of = squares(event) % n_folds reproduces the EVENT/fold column of the example files
    (5 folds, seed 0); the default loader reads the column; another seed or n_folds gives other folds."""
    from corenet.data.folds import FOLD_SEED, fold_of, fold_rule
    from corenet.data.h5 import FOLD_RULE_COLUMN, FOLD_RULE_EVENT

    assert FOLD_SEED == 0 and fold_rule(5, 0) == "squares(event) % 5, seed 0"
    for name, config in [
        ("hh4b_small.h5", "examples/hh4b/hh4b.yaml"),
        ("bbww_small.h5", "examples/bbww/bbww.yaml"),
    ]:
        path = _need(DATA / name)
        spec = load_config(repo / config)
        with h5py.File(path, "r") as f:
            event, column = f["EVENT/event"][...], f["EVENT/fold"][...]
        assert (fold_of(event, 5, 0) == column).all(), name  # all events
        assert (fold_of(event, 5) == column).all()
        default = H5Dataset(path, spec)
        assert default.fold_rule == FOLD_RULE_COLUMN and default.n_folds == 5
        assert default.fold_seed == 0 and (default.folds.numpy() == column).all()
        ds5 = H5Dataset(path, spec, n_folds=5)
        assert ds5.fold_rule == FOLD_RULE_EVENT == "squares(event) % n_folds"
        assert ds5.n_folds == 5 and ds5.fold_seed == 0
        assert torch.equal(ds5.folds, default.folds)
        seeded = H5Dataset(path, spec, n_folds=5, fold_seed=1)
        assert (seeded.folds.numpy() != column).any() and seeded.fold_seed == 1
        assert (fold_of(event, 5, 1) != column).any()
        ds3 = H5Dataset(path, spec, n_folds=3)
        counts = np.bincount(ds3.folds.numpy(), minlength=3)
        assert ds3.n_folds == 3 and len(counts) == 3 and counts.min() > 0.3 * len(ds3)
        assert (ds3.folds.numpy() == fold_of(event, 3)).all()
        tr, te = ds3.fold_indices(0)
        assert len(tr) + len(te) == len(ds3) and (fold_of(event[te], 3) == 0).all()
        assert torch.equal(
            ds3.inputs["b"], default.inputs["b"]
        )  # only the folds change
    with pytest.raises(ValueError, match="negative"):
        fold_of(np.array([3, -1]), 5)
    with pytest.raises(ValueError, match="n_folds"):
        fold_of(event[:10], 0)
    with pytest.raises(ValueError, match="integers"):
        fold_of(event[:10].astype(np.float64), 5)


def test_missing_fold_column(tmp_path):
    """Without EVENT/fold (and without n_folds) the file loads without folds: every fold is -1 and selecting a
    fold asks for --n-folds; with n_folds the folds come from EVENT/event."""
    from corenet.data.folds import fold_of
    from corenet.data.h5 import FOLD_RULE_NONE, NO_FOLD

    src = _need(DATA / "hh4b_small.h5")
    spec = load_config(repo / "examples/hh4b/hh4b.yaml")
    dst = tmp_path / "nofold.h5"
    with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
        for key in (
            "INPUTS/Source/MASK",
            "INPUTS/Source/pt",
            "INPUTS/Source/eta",
            "INPUTS/Source/phi",
            "INPUTS/Source/mass",
            "INPUTS/Source/btag",
            "CLASSIFICATIONS/EVENT/signal",
            "EVENT/weight",
            "EVENT/event",
        ):
            g.create_dataset(key, data=f[key][:500])
        event = f["EVENT/event"][:500]
    ds0 = H5Dataset(dst, spec)
    assert not ds0.has_folds and ds0.n_folds == 0 and ds0.fold_rule == FOLD_RULE_NONE
    assert len(ds0) == 500 and (ds0.folds.numpy() == NO_FOLD).all()
    assert ds0[3]["fold"] == NO_FOLD and ds0.inputs["b"].shape == (500, 5, 4)
    with pytest.raises(
        KeyError,
        match=r"no EVENT/fold dataset; holding out fold 0 needs .* pass --n-folds K",
    ):
        ds0.fold_indices(0)
    with pytest.raises(KeyError, match="no EVENT/fold dataset; training needs"):
        ds0.require_folds("training")
    ds = H5Dataset(dst, spec, n_folds=5)
    assert ds.has_folds
    assert ds.n_folds == 5 and (ds.folds.numpy() == fold_of(event, 5)).all()
    with h5py.File(dst, "a") as g:
        del g["EVENT/event"]
    with pytest.raises(KeyError, match="no EVENT/event dataset"):
        H5Dataset(dst, spec, n_folds=5)


def test_fold_ids_must_be_0_to_k(tmp_path):
    """EVENT/fold ids must be exactly 0..K-1: with a gap K would be miscounted and `next` would pick the wrong
    fold, so the loader refuses the column (--n-folds K still ignores it); contiguous ids give K and
    `next` = (k + 1) % K."""
    from synthetic import write_synthetic

    from corenet.train import resolve_exclude_folds

    path = write_synthetic(tmp_path / "f.h5", "hh4b", n=300)
    spec = load_config(repo / "examples/hh4b/hh4b.yaml")
    with h5py.File(path, "a") as f:
        event = f["EVENT/event"][...]
        del f["EVENT/fold"]
        f.create_dataset("EVENT/fold", data=event % 3)
    ds = H5Dataset(path, spec)
    assert ds.n_folds == 3 and resolve_exclude_folds(["next"], 2, ds.n_folds) == [0]
    assert resolve_exclude_folds(["next"], 0, ds.n_folds) == [1]
    for bad in ([0, 1, 3], [1, 2, 3], [0, 2, 4]):
        with h5py.File(path, "a") as f:
            del f["EVENT/fold"]
            f.create_dataset(
                "EVENT/fold", data=np.array(bad, dtype=np.int64)[event % 3]
            )
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"EVENT/fold holds the fold ids {bad}; the ids of K folds must be exactly 0..K-1"
            ),
        ):
            H5Dataset(path, spec)
        assert H5Dataset(path, spec, n_folds=3).n_folds == 3  # the column is ignored


def test_selector_sorts_at_file_precision(tmp_path):
    """Selector columns are compared at the file's dtype: an int64 column with 16777216 and 16777217 (equal
    once cast to float32) selects the higher one; unsigned and bool columns sort by value too (no wrap-around
    on negation). The input tensors stay float32."""
    from synthetic import write_synthetic

    path = write_synthetic(tmp_path / "s.h5", "hh4b", n=300)
    with h5py.File(path, "a") as f:
        mask = f["INPUTS/Source/MASK"][...]
        pt = f["INPUTS/Source/pt"][...]
        n, slots = mask.shape
        assert mask[:, :2].all()  # jets 0 and 1 are present in every event (>= 4 jets)
        rank = np.zeros((n, slots), dtype=np.int64)
        rank[:, 0], rank[:, 1] = 16777216, 16777217
        f.create_dataset("INPUTS/Source/rank", data=rank)
        low = np.full((n, slots), 2**40, dtype=np.int64)
        low[:, 0], low[:, 1] = 16777216, 16777217
        f.create_dataset("INPUTS/Source/low", data=low)
        urank = np.zeros((n, slots), dtype=np.uint8)
        urank[:, 1] = (
            7  # jet 0 has 0: -0 wraps to 0 and would be preferred by a wrapped negation
        )
        f.create_dataset("INPUTS/Source/urank", data=urank)
        flag = np.zeros((n, slots), dtype=bool)
        flag[:, 1] = True
        f.create_dataset("INPUTS/Source/flag", data=flag)
    for column, kind in (("rank", "int64"), ("urank", "uint8"), ("flag", "bool")):
        cfg = _hh4b_cfg(["pt", "eta", "phi", "mass"])
        cfg["objects"]["b"] = f"jets {column} 4"
        x = H5Dataset(path, parse_config(cfg)).inputs
        assert x["b"].dtype == torch.float32 and x["b"].shape == (n, 5, 4)
        assert np.array_equal(x["b"][:, 0, 0].numpy(), pt[:, 1]), (
            f"{kind} column: jet 1 has the highest value"
        )
        if column == "rank":  # 16777216 > 0: jet 0 is second
            assert np.array_equal(x["b"][:, 0, 1].numpy(), pt[:, 0])
    cfg = _hh4b_cfg(["pt", "eta", "phi", "mass"])
    cfg["objects"]["b"] = "jets low 4 lowest"
    x = H5Dataset(path, parse_config(cfg)).inputs
    assert np.array_equal(
        x["b"][:, 0, 0].numpy(), pt[:, 0]
    )  # the lowest: 16777216 is jet 0
    assert np.array_equal(x["b"][:, 0, 1].numpy(), pt[:, 1])
    # the b-jet selection of the example files is unchanged (float32 in the file): test_hh4b_small / test_bbww_small


def test_context_role_extras_reach_the_network():
    """An extra feature (btag) of the jets also enters the context objects: the context embedder has 4 + 1
    input channels, the output depends on the btag of the `other` jets (which the network sees as context only),
    and without the extra the embedder has 4 channels and the parameter count is the reference 1,508."""
    from corenet.models.network import CoReNet

    path = _need(DATA / "hh4b_small.h5")
    spec4, spec5 = (
        parse_config(_hh4b_cfg(["pt", "eta", "phi", "mass"])),
        parse_config(_hh4b_cfg(["pt", "eta", "phi", "mass", "btag"])),
    )
    m4, m5 = CoReNet(spec4, device="cpu"), CoReNet(spec5, device="cpu")
    assert m4._extras("other") == [] and m5._extras("other") == ["btag"]
    assert m4.context["HH"].embed.embed.features == 4
    assert m5.context["HH"].embed.embed.features == 5
    n4, n5 = (sum(p.numel() for p in m.parameters()) for m in (m4, m5))
    assert n4 == 1508 and n5 > n4, (n4, n5)
    x5 = H5Dataset(path, spec5).inputs
    batch = {k: v[:512].clone() for k, v in x5.items()}
    m5.train()
    m5.updateMeanStd(batch)
    m5.initMeanStd()
    m5.eval()
    m5.setGhostBatches(0)
    with torch.no_grad():
        ref = m5(batch)
    flipped = {k: v.clone() for k, v in batch.items()}
    present = flipped["other"][:, -1] > 0
    assert present.any()
    flipped["other"][:, 4][present] = (
        1.0 - flipped["other"][:, 4][present]
    )  # btag of the other jets
    assert torch.equal(flipped["b"], batch["b"]) and torch.equal(
        flipped["event"], batch["event"]
    )
    with torch.no_grad():
        out = m5(flipped)
        again = m5(batch)
    assert torch.isfinite(out["logits"]).all()
    assert not torch.equal(out["logits"], ref["logits"]), (
        "the btag of the other jets is not used"
    )
    assert not torch.equal(out["views"]["HH"], ref["views"]["HH"])
    assert torch.equal(again["logits"], ref["logits"])
