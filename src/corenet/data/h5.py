"""
CoReNet input tensors from an HDF5 file, driven by a ``NetworkSpec`` (docs/Dataset.md).

One loader serves every topology: it reads the collections named in the configuration from
``INPUTS/<Group>``, applies the role selectors and produces exactly the ``inputs`` dict that
``CoReNet.forward`` expects,

    inputs[role]      (N, len(collection.features) + 1, n)  features in the collection's order,
                                                            (then ``rank`` for a role declared with it,)
                                                            presence flag (+1 / -1) as the LAST channel,
                                                            padded slots = -1 everywhere
    inputs["event"]   (N, len(spec.event))                  event scalars in the configured order

plus ``labels`` (``EVENT/label``, or ``CLASSIFICATIONS/EVENT/signal`` when absent), ``weights``
(``EVENT/weight``), ``folds`` and ``events`` (``EVENT/event``), and ``selected`` (role -> (N, n) int64:
the slot of the file each role slot was taken from, -1 for a padded slot; ``corenet-report`` uses it to
compare the candidates with ``TARGETS``). The cross-validation fold of an event
is ``EVENT/fold`` by default, whose ids must be exactly 0..K-1 for K folds; with ``n_folds`` it is
``fold_of(event, n_folds, fold_seed)`` = ``squares(event) % n_folds`` (``corenet.data.folds``)
computed from the event numbers, and the file needs no ``EVENT/fold`` column. A file with neither
loads without folds (``has_folds`` False, every fold -1): evaluating or exporting on every event works,
selecting a fold (``fold_indices``: training, evaluating one fold) raises. No generator-level
information is read: the roles are chosen from reconstructed quantities only.

A collection's ``features`` are exactly the channels of its tensors. A selector reads the column it
needs (its column and ``pt``) from the file on its own, whether or not it is a feature; such a column
is used for the selection only (``columns_to_read``). A column listed under ``features`` is always a
network input, ``btag`` included. Columns are read at the file's dtype and sorted at that precision;
they are cast to float32 only when the input tensors are built. The role lines are applied by
``corenet.data.roles.select_roles``, which works on torch tensors from any loader.

    ds = H5Dataset("examples/data/bbww_small.h5", load_config("examples/bbww/bbww.yaml"))
    out = model(ds.inputs)

Selectors, applied to the collection's present members in configuration order:

    <column> n          the n members with the highest value of <column> (any dataset of the collection's
                        group: btag, pt, mass, ...), ties broken by the highest pT, then file order
    <column> n lowest   the n members with the lowest value of <column>, ties again by the highest pT
    rest n              up to n of the members no earlier role consumed; ``rest_order`` decides their order:
                        "pt" (default) or "selector", which continues the ordering of the preceding role on
                        the same collection.

An explicit selector line may end with ``order <column>`` and / or ``rank <column>`` (in this sequence).
Neither changes which members are selected:

    order <column>      the n selected members fill the slots by decreasing <column> (ties: in selection
                        order, absent slots last) instead of in selection order
    rank <column>       one more channel after the collection's features: the position of the member when the
                        n selected members are ranked by <column>, in the direction of the selection (highest
                        first; lowest first with ``lowest``; ties: highest pT, then file order), divided by n - 1, so
                        0 .. 1 (0 for n = 1); -1 in an absent slot. With ``order`` it moves with the member.
                        With the selection's own column it is the position in the selection.

``nSelJets`` and ``HT`` are always computed from the first collection with ``max > 1`` (number of
present members and scalar sum of their pT); every other event scalar is read from ``EVENT/<name>``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.config import Collection, NetworkSpec
from .folds import FOLD_SEED, fold_of, fold_rule
from .roles import REST_ORDERS, _stack, select_roles

# collection name (lower case) -> group names accepted in INPUTS, in order of preference
GROUP_ALIASES = {
    "jets": ("Jets", "Source"),
    "jet": ("Jets", "Source"),
    "lepton": ("Lepton", "Leptons"),
    "met": ("Met", "MET"),
}
COMPUTED_EVENT = ("nSelJets", "HT")
# first one present is used
LABEL_KEYS = ("EVENT/label", "CLASSIFICATIONS/EVENT/signal")
WEIGHT_KEY, FOLD_KEY, EVENT_KEY = "EVENT/weight", "EVENT/fold", "EVENT/event"
# H5Dataset.fold_rule; "none": the file has no EVENT/fold and no n_folds was given
FOLD_RULE_EVENT, FOLD_RULE_COLUMN, FOLD_RULE_NONE = (
    "squares(event) % n_folds",
    "EVENT/fold",
    "none",
)
NO_FOLD = -1  # the fold of every event of a file loaded without folds
FLAG_GROUP = "EVENT"  # flag columns of masked_classes: EVENT/<name>


# ------------------------------------------------------------------ what the loader reads (shared with corenet-validate)
def group_candidates(name: str) -> tuple[str, ...]:
    """INPUTS group names accepted for a collection, in order of preference (case-insensitive)."""
    return (name, *GROUP_ALIASES.get(name.lower(), ()))


def used_collections(spec: NetworkSpec) -> list[Collection]:
    """Collections the loader reads: those used by a role, and every max-1 collection (a leaf)."""
    return [
        c
        for c in spec.collections.values()
        if c.max == 1 or any(r.collection == c.name for r in spec.roles.values())
    ]


def columns_to_read(spec: NetworkSpec, coll: Collection) -> list[str]:
    """Datasets read from a collection's group: its features, then the selector columns that are not features."""
    return spec.columns_to_read(coll.name)


def event_source(spec: NetworkSpec, name: str) -> tuple[str, str]:
    """Where an event scalar comes from: ("computed", collection) for nSelJets / HT when a read
    collection has max > 1 (the first one), else ("dataset", "EVENT/<name>")."""
    seq = next((c.name for c in used_collections(spec) if c.max > 1), None)
    if name in COMPUTED_EVENT and seq is not None:
        return "computed", seq
    return "dataset", f"EVENT/{name}"


def resolve_group(f: h5py.File, name: str) -> str:
    """INPUTS group of a collection: its own name, then the aliases, case-insensitively."""
    available = {k.lower(): k for k in f["INPUTS"]} if "INPUTS" in f else {}
    for cand in group_candidates(name):
        if cand.lower() in available:
            return available[cand.lower()]
    raise KeyError(
        f"collection {name!r}: no INPUTS group named {name!r} "
        f"or {list(GROUP_ALIASES.get(name.lower(), ()))} in the file (has {sorted(available.values())})"
    )


def read_flag(f: h5py.File, name: str, n: int | None = None) -> np.ndarray:
    """The boolean event column ``EVENT/<name>`` (a flag of ``masked_classes``): boolean, or integer
    0/1 (cast). KeyError when missing, ValueError for another dtype, shape or length."""
    key = f"{FLAG_GROUP}/{name}"
    where = Path(f.filename).name
    if key not in f:
        raise KeyError(
            f"{where}: no {key} dataset (flag column named by masked_classes)"
        )
    a = f[key][...]
    if a.ndim != 1 or (n is not None and len(a) != n):
        raise ValueError(
            f"{where}: {key} has shape {a.shape}; a flag column must hold one value per event"
            + (f" ({n})" if n is not None else "")
        )
    if a.dtype.kind == "b":
        return a.astype(bool)
    if a.dtype.kind in "iu" and np.isin(a, (0, 1)).all():
        return a.astype(bool)
    raise ValueError(
        f"{where}: {key} has dtype {a.dtype}"
        + (" with values other than 0/1" if a.dtype.kind in "iu" else "")
        + "; a flag column must be boolean or integer 0/1"
    )


def masked_label_problems(
    flags: dict[str, np.ndarray],
    labels: np.ndarray,
    spec: NetworkSpec,
    masked_classes: dict,
) -> list[str]:
    """One message per (flag, excluded class) with flagged events of that class: such an event would
    have its own class removed from the softmax (a blinding or configuration error)."""
    problems = []
    for flag, classes in masked_classes.items():
        for c in classes:
            i = spec.classes.index(c)
            n_bad = int((flags[flag] & (labels == i)).sum())
            if n_bad:
                problems.append(
                    f"masked_classes: {n_bad:,} events with {FLAG_GROUP}/{flag} true carry the excluded "
                    f"class `{c}` (label {i}); events of an excluded class must not be flagged"
                )
    return problems


def masked_classes_file_problems(
    f: h5py.File, spec: NetworkSpec, masked_classes: dict
) -> list[str]:
    """Problems of a file for ``masked_classes`` (empty list: none): every flag column exists and is
    boolean or 0/1 (``read_flag``), and no flagged event carries one of its excluded classes."""
    key = next((k for k in LABEL_KEYS if k in f), None)
    labels = f[key][...].astype(np.int64) if key else None
    problems, flags = [], {}
    for flag in masked_classes:
        try:
            flags[flag] = read_flag(
                f, flag, len(labels) if labels is not None else None
            )
        except (KeyError, ValueError) as e:
            problems.append(str(e.args[0]))
    if problems:
        return problems
    if labels is None:  # the loader gives every event label 0
        n = len(next(iter(flags.values()))) if flags else 0
        labels = np.zeros(n, dtype=np.int64)
    return masked_label_problems(flags, labels, spec, masked_classes)


def _sortable(a: np.ndarray) -> np.ndarray:
    """A column as read from the file, in a dtype that sorts exactly and can be negated: floats and
    signed integers unchanged, bool -> int8, unsigned integers -> int64."""
    if a.dtype.kind == "b":
        return a.astype(np.int8)
    if a.dtype.kind == "u":
        return a.astype(np.int64)
    return a


def _read_collection(
    f: h5py.File, coll: Collection, columns: list[str]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(columns, present) of one collection, both shaped (N, slots in the file); ``columns`` are the
    features plus the selector columns (``columns_to_read``), at the file's dtype (``_sortable``) so that
    the selectors sort at full precision; ``_stack`` casts to float32."""
    group = f["INPUTS"][resolve_group(f, coll.name)]
    missing = [k for k in columns if k not in group]
    if missing:
        raise KeyError(
            f"collection {coll.name!r} (INPUTS/{group.name.split('/')[-1]}): missing columns {missing} "
            f"(features {coll.features}, selector columns {[c for c in columns if c not in coll.features]})"
        )
    feats = {k: np.atleast_2d(_sortable(group[k][...]).T).T for k in columns}
    n, slots = feats[columns[0]].shape
    if coll.max > 1 and slots < coll.max:
        raise ValueError(
            f"collection {coll.name!r} has {slots} slots in the file, configuration asks for max {coll.max}"
        )
    present = (
        group["MASK"][...].astype(bool)
        if "MASK" in group
        else np.ones((n, slots), dtype=bool)
    )
    return feats, present


class H5Dataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        spec: NetworkSpec,
        rest_order: str = "pt",
        n_folds: int | None = None,
        fold_seed: int = FOLD_SEED,
        flags: list[str] | None = None,
        masked_classes: dict | None = None,
    ):
        """``n_folds``: use fold = squares(event) % n_folds (``fold_of``, seed ``fold_seed``) instead of the
        ``EVENT/fold`` column. Without both, the file loads without folds (``has_folds`` is False).
        ``flags``: boolean event columns ``EVENT/<name>`` read into ``self.flags`` (default: the flags of
        ``masked_classes``); ``masked_classes`` (flag -> class names): a flagged event of an excluded class
        raises ValueError."""
        if rest_order not in REST_ORDERS:
            raise ValueError(
                f"rest_order must be 'pt' or 'selector', got {rest_order!r}"
            )
        self.spec, self.path, self.rest_order = spec, Path(path), rest_order
        # per role: (N, n) file slot of every role slot, -1 when padded
        self.selected: dict[str, np.ndarray] = {}

        with h5py.File(path, "r") as f:
            collections = {
                c.name: _read_collection(f, c, columns_to_read(spec, c))
                for c in used_collections(spec)
            }
            columns = {
                c: {k: torch.from_numpy(v) for k, v in feats.items()}
                for c, (feats, _) in collections.items()
            }
            present = {c: torch.from_numpy(p) for c, (_, p) in collections.items()}
            inputs, selected = select_roles(spec, columns, present, rest_order)
            self.selected = {k: v.numpy() for k, v in selected.items()}
            for c in spec.collections.values():
                if c.max == 1 and c.name not in inputs and c.name in collections:
                    slot = torch.zeros((len(present[c.name]), 1), dtype=torch.int64)
                    inputs[c.name] = _stack(c, columns[c.name], slot, present[c.name])
            inputs["event"] = self._event_tensor(f, collections)
            n = len(inputs["event"])

            self.labels = torch.from_numpy(self._labels(f, n))
            self.weights = (
                torch.from_numpy(f[WEIGHT_KEY][...].astype(np.float32))
                if WEIGHT_KEY in f
                else torch.ones(n, dtype=torch.float32)
            )
            self.events = (
                torch.from_numpy(f[EVENT_KEY][...].astype(np.int64))
                if EVENT_KEY in f
                else torch.arange(n, dtype=torch.int64)
            )
            self.fold_seed = int(fold_seed)
            self.folds, self.n_folds, self.fold_rule = self._folds(f, n_folds, n)
            masked_classes = masked_classes or {}
            names = list(dict.fromkeys([*(flags or []), *masked_classes]))
            self.flags: dict[str, torch.Tensor] = {
                k: torch.from_numpy(read_flag(f, k, n)) for k in names
            }
        problems = masked_label_problems(
            {k: v.numpy() for k, v in self.flags.items()},
            self.labels.numpy(),
            spec,
            masked_classes,
        )
        if problems:
            raise ValueError(f"{self.path.name}: " + "; ".join(problems))
        self.inputs = inputs

    @property
    def has_folds(self) -> bool:
        """False when the file has no ``EVENT/fold`` and no ``n_folds`` was given: every fold is NO_FOLD."""
        return self.fold_rule != FOLD_RULE_NONE

    def require_folds(self, what: str = "selecting a fold") -> None:
        """Raise KeyError with the remedy when the file was loaded without folds."""
        if not self.has_folds:
            raise KeyError(
                f"{self.path.name}: no {FOLD_KEY} dataset; {what} needs the fold of every event: pass --n-folds K "
                f"(H5Dataset(n_folds=K)) to use fold = squares(event) % K from {EVENT_KEY}"
            )

    def _folds(
        self, f: h5py.File, n_folds: int | None, n: int
    ) -> tuple[torch.Tensor, int, str]:
        """(fold of every event, number of folds K, rule): with ``n_folds``, ``fold_of(EVENT/event, n_folds,
        self.fold_seed)``; else ``EVENT/fold``, whose ids must be exactly 0..K-1; else (no column) every fold
        is NO_FOLD, K = 0 and the rule is FOLD_RULE_NONE."""
        if n_folds is not None:
            rule = fold_rule(n_folds, self.fold_seed)
            if EVENT_KEY not in f:
                raise KeyError(
                    f"{self.path.name}: no {EVENT_KEY} dataset; fold = {rule} needs the event numbers"
                )
            if FOLD_KEY in f:
                logging.info(
                    f"{self.path.name}: {FOLD_KEY} ignored, folds = {rule} from {EVENT_KEY}"
                )
            folds = fold_of(f[EVENT_KEY][...], n_folds, self.fold_seed)
            return torch.from_numpy(folds), n_folds, FOLD_RULE_EVENT
        if FOLD_KEY not in f:
            return torch.full((n,), NO_FOLD, dtype=torch.int64), 0, FOLD_RULE_NONE
        folds = f[FOLD_KEY][...].astype(np.int64)
        ids = np.unique(folds)
        if not np.array_equal(ids, np.arange(len(ids))):
            shown = ids[:12].tolist() + (["..."] if len(ids) > 12 else [])
            raise ValueError(
                f"{self.path.name}: {FOLD_KEY} holds the fold ids {shown}; the ids of K folds must be exactly "
                f"0..K-1 (--exclude-folds next = fold (k + 1) % K); renumber the column or pass --n-folds K"
            )
        return torch.from_numpy(folds), len(ids), FOLD_RULE_COLUMN

    # ---------------------------------------------------------------- construction
    def _event_tensor(self, f: h5py.File, collections: dict) -> torch.Tensor:
        seq = next((c.name for c in used_collections(self.spec) if c.max > 1), None)
        n = len(collections[seq][1]) if seq else len(f[WEIGHT_KEY])
        out = np.zeros((n, len(self.spec.event)), dtype=np.float32)
        for i, name in enumerate(self.spec.event):
            kind, where = event_source(self.spec, name)
            if kind == "computed":
                feats, present = collections[where]
                out[:, i] = (
                    present.sum(1)
                    if name == "nSelJets"
                    else (feats["pt"] * present).sum(1)
                )
            elif where in f:
                out[:, i] = f[where][...].astype(np.float32)
            else:
                raise KeyError(
                    f"event scalar {name!r}: no {where} in {self.path.name} and it is not computable"
                )
        return torch.from_numpy(out)

    def _labels(self, f: h5py.File, n: int) -> np.ndarray:
        key = LABEL_KEYS[0] if LABEL_KEYS[0] in f else LABEL_KEYS[1]
        if key not in f:
            return np.zeros(n, dtype=np.int64)
        lab = f[key][...].astype(np.int64)
        top = len(self.spec.classes) - 1
        bad = np.unique(lab[(lab < 0) | (lab > top)])
        if len(bad):
            raise ValueError(
                f"{self.path.name}: labels {bad.tolist()} outside 0..{top} "
                f"(classes {self.spec.classes})"
            )
        return lab

    # ---------------------------------------------------------------- Dataset API
    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        # slices (ds[:512]) cannot go through torch.as_tensor; expand them to explicit indices
        index = (
            torch.arange(*idx.indices(len(self)))
            if isinstance(idx, slice)
            else torch.as_tensor(idx)
        )
        return {
            "index": index,
            "inputs": {k: v[idx] for k, v in self.inputs.items()},
            "label": self.labels[idx],
            "weight": self.weights[idx],
            "fold": self.folds[idx],
            "flags": {k: v[idx] for k, v in self.flags.items()},
        }

    def fold_indices(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        """(train_idx, val_idx) holding out ``fold``; raises KeyError on a file loaded without folds."""
        self.require_folds(f"holding out fold {fold}")
        val = (self.folds == fold).numpy()
        return np.flatnonzero(~val), np.flatnonzero(val)


__all__ = [
    "COMPUTED_EVENT",
    "EVENT_KEY",
    "FOLD_KEY",
    "FOLD_RULE_COLUMN",
    "FOLD_RULE_EVENT",
    "FOLD_RULE_NONE",
    "GROUP_ALIASES",
    "LABEL_KEYS",
    "NO_FOLD",
    "WEIGHT_KEY",
    "H5Dataset",
    "columns_to_read",
    "event_source",
    "fold_of",
    "group_candidates",
    "masked_classes_file_problems",
    "masked_label_problems",
    "read_flag",
    "resolve_group",
    "used_collections",
]
