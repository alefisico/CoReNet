"""
The role lines of a configuration applied to torch tensors, for any data loader (docs/Dataset.md).

    inputs, selected = select_roles(spec, columns, present)

``columns[collection][column]`` holds (N, slots) tensors of every column the role lines of that
collection read: ``spec.columns_to_read(collection)``, i.e. its features, the selector, ``order`` and
``rank`` columns, and ``pt`` (the tie breaker). ``present[collection]`` is an optional (N, slots)
boolean mask (absent: every slot present). Every role needs slots >= n. Returns, per role,

    inputs[role]    (N, len(features) [+ 1 with rank] + 1, n) float32: the features in configuration
                    order, then ``rank``, then the presence flag (+1 / -1); padded slots -1 everywhere
    selected[role]  (N, n) int64: the slot of the collection each role slot was taken from, -1 if padded

The selection, ``order`` and ``rank`` work as described in ``corenet.data.h5``: members are sorted at the
precision of the given dtype (bool -> int8, unsigned -> int64, so that a column can be negated) and cast
to float32 only when the tensors are stacked. A NaN in a sorting column sorts after every number. All
operations are torch operations with fixed output shapes (stable argsorts, gathers, ``where``), on the
device of the inputs, so the function can run inside a CUDA-Graph-captured step.

``torch`` has no lexsort: ``_lexsort`` sorts by the least significant key first and then by each more
significant key with a stable argsort. After the last pass the members are ordered by the most significant
key; members equal in it keep the order of the previous pass, and so on down to the least significant key,
and members equal in every key keep their slot order. That is the order of ``numpy.lexsort``.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from ..models.config import REST, Collection, NetworkSpec

REST_ORDERS = ("pt", "selector")


def _sortable(t: torch.Tensor) -> torch.Tensor:
    """A column in a dtype that sorts exactly and can be negated: bool -> int8, unsigned -> int64."""
    if t.dtype == torch.bool:
        return t.to(torch.int8)
    if not t.is_floating_point() and not t.dtype.is_signed:
        return t.to(torch.int64)
    return t


def _lexsort(keys: list[torch.Tensor]) -> torch.Tensor:
    """(N, S) permutation sorting every row by ``keys`` (most significant first), ties in slot order."""
    n, s = keys[0].shape
    perm = torch.arange(s, device=keys[0].device).expand(n, s)
    for key in reversed(keys):
        order = torch.argsort(torch.gather(key, 1, perm), dim=1, stable=True)
        perm = torch.gather(perm, 1, order)
    return perm


def _stack(
    coll: Collection,
    columns: Mapping[str, torch.Tensor],
    idx: torch.Tensor,
    valid: torch.Tensor,
    extra: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """(N, len(features) + len(extra) + 1, n) float32: the features of the slots ``idx`` (N, n) in
    configuration order, then the ``extra`` channels ((N, n), already in slot order), presence flag last;
    -1 where not ``valid``."""
    chans = []
    for k in coll.features:
        col = torch.gather(columns[k], 1, idx)
        if (
            not col.is_floating_point()
        ):  # as numpy: an integer column goes through float64
            col = col.to(torch.float64)
        chans.append(torch.where(valid, col, -1.0).to(torch.float32))
    chans += [torch.where(valid, e, -1.0).to(torch.float32) for e in extra or []]
    chans.append(torch.where(valid, 1.0, -1.0).to(torch.float32))
    return torch.stack(chans, dim=1)


def select_roles(
    spec: NetworkSpec,
    columns: Mapping[str, Mapping[str, torch.Tensor]],
    present: Mapping[str, torch.Tensor] | None = None,
    rest_order: str = "pt",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(inputs, selected) of every role of ``spec``, see the module docstring. ``rest_order``: "pt" (a
    ``rest`` line takes the remaining members by decreasing pT) or "selector" (it continues the order of
    the preceding explicit line of the same collection)."""
    if rest_order not in REST_ORDERS:
        raise ValueError(f"rest_order must be 'pt' or 'selector', got {rest_order!r}")
    present = present or {}
    sortable = {
        c: {k: _sortable(v) for k, v in cols.items()} for c, cols in columns.items()
    }
    taken, last_keys = {}, {}
    inputs, selected = {}, {}
    for role in spec.roles.values():
        cols = sortable[role.collection]
        pt = cols["pt"]
        avail = present.get(role.collection)
        if avail is None:
            avail = torch.ones(pt.shape, dtype=torch.bool, device=pt.device)
        used = taken.get(role.collection, torch.zeros_like(avail))
        if role.selector == REST:
            keys = last_keys.get(role.collection) if rest_order == "selector" else None
            keys = [-pt] if keys is None else keys
        else:
            sel = cols[role.selector]
            keys = [sel if role.ascending else -sel, -pt]
            last_keys[role.collection] = keys
        free = avail & ~used
        idx = _lexsort([(~free).to(torch.int8), *keys])[:, : role.n]
        valid = torch.gather(free, 1, idx)
        taken[role.collection] = used | torch.zeros_like(used).scatter(1, idx, valid)
        extra = []
        if (
            role.rank is not None
        ):  # position by the rank column, ties as in the selection
            v = torch.gather(cols[role.rank], 1, idx)
            by = _lexsort(
                [
                    (~valid).to(torch.int8),
                    v if role.ascending else -v,
                    -torch.gather(pt, 1, idx),
                    idx,
                ]
            )
            pos = torch.empty_like(by).scatter_(
                1, by, torch.arange(role.n, device=by.device).expand_as(by)
            )
            extra.append(pos.to(torch.float32) / max(role.n - 1, 1))
        if role.order is not None:  # the same members, by decreasing ``order`` column
            o = torch.gather(cols[role.order], 1, idx)
            slot = _lexsort([(~valid).to(torch.int8), -o])
            idx, valid = torch.gather(idx, 1, slot), torch.gather(valid, 1, slot)
            extra = [torch.gather(e, 1, slot) for e in extra]
        selected[role.name] = torch.where(valid, idx, -1)
        inputs[role.name] = _stack(
            spec.collections[role.collection], cols, idx, valid, extra
        )
    return inputs, selected


__all__ = ["REST_ORDERS", "select_roles"]
