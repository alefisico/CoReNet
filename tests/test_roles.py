"""``corenet.data.select_roles`` on torch tensors, against a per-event reference written with ``sorted``:

* selection with ties (0/1 b tag, repeated pT), ``lowest``, ``rest`` with both ``rest_order``s, members
  taken by one line not available to the next, ``order``, ``rank`` (direction and ties as the selection);
* a collection that is already selected (slots == n, in pT order) passes through unchanged;
* columns sort at their own precision (float64), a NaN sorts after every number;
* the output layout: features, rank, presence flag; -1 in padded slots; float32.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import hh4b_config

from corenet.data import select_roles
from corenet.models.config import parse_config

N, S = 400, 8


def _columns(seed=0):
    g = np.random.default_rng(seed)
    pt = np.round(30 + 100 * g.random((N, S)), 0)  # rounded: repeated pT within events
    cols = {
        "pt": pt,
        "eta": g.normal(size=(N, S)),
        "phi": g.uniform(-3, 3, (N, S)),
        "mass": np.round(5 + 10 * g.random((N, S)), 0),
        "btag": (g.random((N, S)) < 0.4).astype(
            np.float32
        ),  # 0/1: ties are the normal case
    }
    present = np.arange(S)[None, :] < g.integers(3, S + 1, N)[:, None]
    return cols, present


def _spec(b, other="jets rest 3", collection="jets", features=None):
    cfg = hh4b_config(b)
    cfg["objects"]["other"] = other
    if collection != "jets":
        cfg["objects"][collection] = cfg["objects"].pop("jets")
    if features is not None:
        cfg["objects"][collection]["features"] = features
    return parse_config(cfg)


def _reference(spec, cols, present, rest_order):
    """(inputs, selected) event by event with Python ``sorted`` (stable)."""
    inputs = {
        r: np.full((N, len(spec.features_of(r)) + 1, spec.roles[r].n), -1.0, np.float32)
        for r in spec.roles
    }
    selected = {r: np.full((N, spec.roles[r].n), -1, np.int64) for r in spec.roles}
    for i in range(N):
        taken, last = set(), None
        for role in spec.roles.values():

            def col(name, j, i=i):
                return float(cols[name][i, j])

            if role.selector == "rest":
                key = (
                    last
                    if (rest_order == "selector" and last)
                    else (lambda j: (-col("pt", j),))
                )
            else:
                sign = 1 if role.ascending else -1
                key = last = lambda j, s=role.selector, sign=sign: (
                    sign * col(s, j),
                    -col("pt", j),
                )
            avail = [j for j in range(S) if present[i, j] and j not in taken]
            chosen = sorted(avail, key=lambda j: (key(j), j))[: role.n]
            taken |= set(chosen)
            sign = 1 if role.ascending else -1
            rank = None
            if role.rank is not None:
                by = sorted(
                    chosen, key=lambda j: (sign * col(role.rank, j), -col("pt", j), j)
                )
                rank = {j: by.index(j) / max(role.n - 1, 1) for j in chosen}
            if role.order is not None:
                chosen = sorted(chosen, key=lambda j: -col(role.order, j))
            for s, j in enumerate(chosen):
                selected[role.name][i, s] = j
                feats = [col(k, j) for k in spec.collections[role.collection].features]
                if rank is not None:
                    feats.append(rank[j])
                inputs[role.name][i, :, s] = [*feats, 1.0]
    return inputs, selected


def _torch(cols, present, collection="jets"):
    return {collection: {k: torch.from_numpy(v) for k, v in cols.items()}}, {
        collection: torch.from_numpy(present)
    }


@pytest.mark.parametrize("rest_order", ["pt", "selector"])
@pytest.mark.parametrize(
    "b",
    [
        "jets btag 4",
        "jets btag 4 lowest",
        "jets btag 4 order pt rank btag",
        "jets btag 4 rank pt",
        "jets btag 4 lowest order mass rank pt",
        "jets pt 4 rank btag",
        "jets mass 3 lowest order pt",
    ],
)
def test_against_reference(b, rest_order):
    spec = _spec(b)
    cols, present = _columns()
    inputs, selected = select_roles(spec, *_torch(cols, present), rest_order=rest_order)
    ref_in, ref_sel = _reference(spec, cols, present, rest_order)
    for r in spec.roles:
        assert inputs[r].dtype == torch.float32 and selected[r].dtype == torch.int64
        assert np.array_equal(selected[r].numpy(), ref_sel[r]), r
        assert np.array_equal(inputs[r].numpy(), ref_in[r]), r


def test_already_selected_collection_passes_through():
    """Four candidate jets from another loader, in pT order (slots == n): ``canjets pt 4`` keeps them in
    place, ``order`` and ``rank`` act on them as on any selection."""
    feats = ["pt", "eta", "phi", "mass"]
    cols, _ = _columns(1)
    cols = {k: v[:, :4] for k, v in cols.items()}
    by_pt = np.argsort(-cols["pt"], axis=1, kind="stable")
    cols = {k: np.take_along_axis(v, by_pt, 1) for k, v in cols.items()}
    present = np.ones((N, 4), dtype=bool)
    spec = _spec(
        "canjets pt 4", other="canjets rest 4", collection="canjets", features=feats
    )
    inputs, selected = select_roles(spec, *_torch(cols, present, "canjets"))
    assert (selected["b"] == torch.arange(4)).all()
    stacked = np.stack([*(cols[k] for k in feats), np.ones((N, 4))], 1)
    assert np.array_equal(inputs["b"].numpy(), stacked.astype(np.float32))
    assert (inputs["other"] == -1).all()  # nothing left for the rest line
    spec = _spec(
        "canjets pt 4 rank btag",
        other="canjets rest 4",
        collection="canjets",
        features=feats,
    )
    inputs, selected = select_roles(spec, *_torch(cols, present, "canjets"))
    ref_in, ref_sel = _reference(
        spec,
        {k: np.pad(v, ((0, 0), (0, S - 4))) for k, v in cols.items()},
        np.pad(present, ((0, 0), (0, S - 4))),
        "pt",
    )
    assert np.array_equal(selected["b"].numpy(), ref_sel["b"])
    assert np.array_equal(inputs["b"].numpy(), ref_in["b"])


def test_precision_and_nan():
    spec = _spec("jets btag 2")
    cols, present = _columns(2)
    present[:] = True
    cols["btag"] = np.zeros((N, S))
    cols["btag"][:, 3] = 1e-12  # float64: above 0, equal to 0 in float32
    cols["btag"][:, 5] = np.nan  # a NaN sorts after every number
    cols["btag"][:, 6] = 2e-12
    inputs, selected = select_roles(spec, *_torch(cols, present))
    assert (selected["b"][:, 0] == 6).all() and (selected["b"][:, 1] == 3).all()
    cols["btag"][:, :] = np.nan
    cols["btag"][:, 2] = 0.0
    _, selected = select_roles(spec, *_torch(cols, present))
    assert (selected["b"][:, 0] == 2).all()


def test_errors():
    spec = _spec("jets btag 4")
    cols, present = _columns()
    with pytest.raises(ValueError, match="rest_order"):
        select_roles(spec, *_torch(cols, present), rest_order="eta")
