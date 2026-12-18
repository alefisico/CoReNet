"""
corenet-train: train CoReNet from a configuration file and an HDF5 file.

The network, the classes and the auxiliary heads all come from ``--config``; the tensors come from
``corenet.data.H5Dataset``. Training recipe (defaults; every item can be changed on the command line
or in the optional ``trainer:`` section of the configuration, see docs/Options.md):

  * Adam, learning rate ``lr`` (1e-2), MultiStepLR with ``lr_milestones`` (epochs 15..24) and
    ``lr_gamma`` (0.25): the learning rate is multiplied by 0.25 after each of those epochs;
  * ``epochs`` (20) epochs; batch size ``batch_size_init`` (1024) at epoch 0, doubled at epochs
    1, 3, 6 and 10, with (64, 16, 4, 1, 0) ghost batches (a batch is split into equal ghost batches,
    so their number must divide the batch size);
  * the input normalisation of every embedder is frozen from the training set before epoch 0;
  * at epoch ``freeze_epoch`` (15) the fine-tuning stage starts: every parameter whose name does not
    start with one of the ``finetune_layers`` prefixes (the output heads) is frozen; ``finetune_lr``
    and ``finetune_batch_size`` (unset: the schedule continues) set the learning rate, from which the
    milestones continue, and the batch size of that stage;
  * per-class weight normalisation (``class_norm``): the event weights of every class sum to 1 over
    the training set; weights are clamped at >= 0 inside the loss.

Loss = weighted cross entropy over ``spec.classes`` (0 = rest, 1 = first output, 2 = second, ...; or the
``labels:`` list of the configuration in label order) on the main logits, plus, for every further output ``o``, ``head_weights.get(o, 1.0)`` times a weighted
binary cross entropy of its head against ``label == class index of o``. The view (candidate
selection) scores are not supervised.

Folds: ``EVENT/fold`` of the file (ids exactly 0..K-1), or ``--n-folds K`` for fold = squares(event) % K
from the event numbers (``corenet.data.folds.fold_of``, seed ``--fold-seed``, 0 = the rule of the
example files); ``--exclude-folds next`` is the fold (k + 1) % K of held-out fold k. Training needs one
of the two. ``--early-stop-patience`` needs a validation set with events of the main class (``spec.main_class``,
class 1 without ``labels:``) and of another class; an empty validation set or a missing validation AUC stops the run with an error.

For each held-out fold k this writes, in ``--output-dir``:
    model_fold{k}.pkl          checkpoint: state dict, configuration, classes and metadata
    history_fold{k}.json       per-epoch training loss, and validation loss/AUC on --exclude-folds
    predictions_fold{k}.h5     predictions on the held-out fold (layout in docs/Dataset.md)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import save_checkpoint
from .data.folds import FOLD_SEED
from .data.h5 import FOLD_KEY, H5Dataset
from .evaluate import Batches, count_parameters, predict, write_predictions
from .models.config import ConfigError, NetworkSpec, parse_config, read_config_dict
from .models.network import CoReNet

HEAD_PREFIXES = (
    "head_main.",
    "head_era.",
    "head_reduce.",
    "aux_heads.",
)  # default finetune_layers: trainable after the freeze epoch
NO_FINETUNE_LAYERS = "none"  # --finetune-layers none: freeze nothing
MIN_GHOST_BATCH_SIZE = 8  # single-pixel GBNs go NaN with one-event ghost batches

# training-recipe options: name -> default. Settable in the `trainer:` section of the configuration;
# a command-line flag overrides the file.
RECIPE_DEFAULTS = {
    "epochs": 20,
    "freeze_epoch": 15,
    "lr": 1e-2,
    "lr_milestones": list(range(15, 25)),
    "lr_gamma": 0.25,
    "batch_size_init": 1024,
    "class_norm": True,
    "seed": 42,
    "rest_order": "pt",
    "early_stop_patience": 0,
    "finetune_layers": list(HEAD_PREFIXES),
    "finetune_lr": None,
    "finetune_batch_size": None,
    "finetune_reset_optimizer": False,
    "masked_classes": {},
    "precision": "",
    "cuda_graph_max_bs": 4096,
    "average": None,
    "average_start": None,
    "average_end": None,
    "ema_decay": 0.999,
}


class _WeightAverage:
    """Average of model weights over an epoch window, swapped into the model at the end.

    ``mode``: ``"swa"`` (uniform mean at the end of each epoch in ``[start, end]``) or
    ``"ema"`` (exponential moving average updated after every optimizer step).
    Epoch indices ``start`` and ``end`` are 0-based (matching ``freeze_epoch`` and ``lr_milestones``).
    Only parameters are averaged; buffers (such as frozen input statistics) are left untouched.
    """

    def __init__(self, mode: str, start: int, end: int, decay: float, params: list):
        self.mode, self.start, self.end, self.decay = mode, start, end, decay
        self.params = params
        self.avg: list[torch.Tensor] | None = None
        self.n = 0
        self.swapped = False

    @classmethod
    def from_args(cls, args, model: torch.nn.Module):
        mode = args.average
        if not mode:
            return None
        mode = str(mode).lower()
        start = 0 if args.average_start is None else int(args.average_start)
        end = (args.epochs - 1) if args.average_end is None else int(args.average_end)
        if end < start:
            raise ConfigError(
                f"trainer.average window [{start}, {end}] is empty (average_end < average_start)"
            )
        return cls(mode, start, end, float(args.ema_decay), list(model.parameters()))

    def __repr__(self) -> str:
        extra = f", decay {self.decay}" if self.mode == "ema" else ""
        return f"{self.mode} over epochs {self.start}-{self.end}{extra}"

    @torch.no_grad()
    def _take(self):
        self.avg = [p.detach().clone() for p in self.params]
        self.n = 1

    @torch.no_grad()
    def on_step(self, epoch: int):
        """After every optimizer step of ``epoch`` (EMA)."""
        if self.mode != "ema" or self.swapped or not (self.start <= epoch <= self.end):
            return
        if self.avg is None:
            self._take()
            return
        for a, p in zip(self.avg, self.params):
            a.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        self.n += 1

    @torch.no_grad()
    def on_epoch_end(self, epoch: int) -> bool:
        """After optimization of ``epoch``, before validation. Returns True when the average was
        just swapped into the model."""
        if self.swapped:
            return False
        if self.mode == "swa" and self.start <= epoch <= self.end:
            if self.avg is None:
                self._take()
            else:
                self.n += 1
                for a, p in zip(self.avg, self.params):
                    a.add_(p.detach() - a, alpha=1.0 / self.n)
        if epoch >= self.end and self.avg is not None:
            for a, p in zip(self.avg, self.params):
                p.copy_(a)
            self.swapped = True
            return True
        return False

    def state_dict(self) -> dict:
        return {
            "avg": None if self.avg is None else [a.detach().cpu() for a in self.avg],
            "n": self.n,
            "swapped": self.swapped,
        }

    def load_state_dict(self, state: dict | None):
        if not state:
            return
        avg = state.get("avg")
        self.avg = (
            None if avg is None else [a.to(p.device) for a, p in zip(avg, self.params)]
        )
        self.n = int(state.get("n", 0))
        self.swapped = bool(state.get("swapped", False))


def _normalize_precision(value: str | None) -> str:
    v = (value or "").strip().lower()
    if v in ("", "fp32", "none", "off"):
        return ""
    if v in ("fp16", "bf16"):
        return v
    raise ConfigError(
        f"trainer.precision must be '', 'fp32', 'bf16', or 'fp16', got {value!r}"
    )


def _find_latest_resume_checkpoint(out_dir: Path, fold: int) -> Path | None:
    pattern = re.compile(rf"^model_fold{fold}_epoch(\d+)\.pkl$")
    candidates = []
    if out_dir.is_dir():
        for p in out_dir.iterdir():
            m = pattern.match(p.name)
            if m:
                candidates.append((int(m.group(1)), p))
    if not candidates:
        return None
    return max(candidates, key=lambda t: t[0])[1]


def batch_schedule(epoch: int, bs_init: int) -> tuple[int, int]:
    """(batch size, ghost batches) of an epoch: the batch size doubles at epochs 1, 3, 6 and 10."""
    stage = (
        0
        if epoch == 0
        else 1
        if epoch < 3
        else 2
        if epoch < 6
        else 3
        if epoch < 10
        else 4
    )
    bs = bs_init << stage
    n_gb = (64, 16, 4, 1, 0)[stage]
    return bs, ghost_batches(
        bs, n_gb
    )  # equals the stage's count for any power-of-two batch size >= 512


def ghost_batches(bs: int, cap: int) -> int:
    """The largest number of ghost batches <= ``cap`` that divides the batch size ``bs`` into ghost batches of
    at least MIN_GHOST_BATCH_SIZE events (the GBN layers split a batch into equal parts); 1 when no such
    divisor exists, 0 when ``cap`` is 0 (running statistics)."""
    if cap <= 0:
        return 0
    for n in range(min(cap, bs // MIN_GHOST_BATCH_SIZE), 1, -1):
        if bs % n == 0:
            return n
    return 1


def finetune_batch(epoch: int, bs_init: int, finetune_batch_size: int | None):
    """(batch size, ghost batches) of the fine-tuning stage: ``finetune_batch_size`` when set, with the
    schedule's ghost batches reduced to the largest divisor of the batch size that keeps every ghost batch
    at >= MIN_GHOST_BATCH_SIZE events (``ghost_batches``; 0 stays 0), else the schedule."""
    bs, n_gb = batch_schedule(epoch, bs_init)
    if finetune_batch_size is None:
        return bs, n_gb
    bs = finetune_batch_size
    return bs, ghost_batches(bs, n_gb)


def check_finetune_layers(model: CoReNet, prefixes) -> None:
    """At least one ``finetune_layers`` prefix must match a trainable parameter name; otherwise the fine-tuning
    stage would freeze everything. Raises ConfigError naming the prefixes and the prefixes that exist. A single
    prefix that matches nothing is allowed: the default ``head_reduce.`` and ``aux_heads.`` exist only in
    networks with several combined pixels or auxiliary heads."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not any(n.startswith(p) for p in prefixes for n in names):
        valid = sorted({n.split(".")[0] + "." for n in names})
        raise ConfigError(
            f"finetune_layers: {list(prefixes)} match no trainable parameter (the fine-tuning stage would train "
            f"nothing); parameter names start with {valid}, e.g. {names[:3]}; '{NO_FINETUNE_LAYERS}' freezes nothing"
        )


def freeze_heads(model: CoReNet, prefixes=HEAD_PREFIXES) -> int:
    """Freeze every parameter whose name does not start with one of ``prefixes`` (default: the output heads
    head_main, head_reduce, aux_heads); parameters that are non-trainable by construction stay so.
    Returns the number of trainable parameters; raises ConfigError when none is left."""
    prefixes = tuple(prefixes)
    check_finetune_layers(model, prefixes)  # names the prefixes that match nothing
    for name, param in model.named_parameters():
        if not name.startswith(prefixes):
            param.requires_grad = False
    n = count_trainable(model)
    if n == 0:
        raise ConfigError(
            f"finetune_layers {list(prefixes)}: no trainable parameter is left for the fine-tuning stage"
        )
    return n


def _reset_optimizer(model: torch.nn.Module, lr: float, milestones, gamma: float):
    """(optimizer, scheduler) of a fresh fine-tuning stage: a new Adam over the trainable parameters at
    learning rate ``lr`` and a new MultiStepLR whose milestones count from the reset."""
    params = [p for p in model.parameters() if p.requires_grad]
    is_cuda = bool(params) and params[0].is_cuda
    optimizer = torch.optim.Adam(params, lr=lr, capturable=is_cuda, fused=is_cuda)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(milestones), gamma=gamma
    )  # milestones counted from the reset, as a fresh stage would
    return optimizer, scheduler


def count_trainable(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parse_finetune_layers(value) -> list[str]:
    """``finetune_layers`` as a list of prefixes: a list of strings, or ``none`` (alone) for an empty list."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(e, str) and e for e in value):
        raise ConfigError(
            f"trainer.finetune_layers must be a list of parameter-name prefixes or 'none', got {value!r}"
        )
    if NO_FINETUNE_LAYERS in value:
        if len(value) > 1:
            raise ConfigError(
                f"trainer.finetune_layers: 'none' cannot be combined with prefixes, got {value!r}"
            )
        return []
    return list(value)


def parse_masked_classes(entries: list[str]) -> dict[str, list[str]]:
    """``--masked-classes FLAG=CLASS[,CLASS...] ...`` as the ``masked_classes`` mapping."""
    out: dict[str, list[str]] = {}
    for entry in entries:
        flag, sep, classes = entry.partition("=")
        names = classes.split(",")
        if not sep or not flag or not all(names):
            raise ConfigError(
                f"--masked-classes: expected FLAG=CLASS[,CLASS...], got {entry!r}"
            )
        if flag in out:
            raise ConfigError(f"--masked-classes: flag {flag!r} given twice")
        out[flag] = names
    return out


def check_masked_classes_config(masked_classes: dict, spec: NetworkSpec) -> None:
    """Every masked class is one of ``spec.classes`` and at least one class stays unmasked per flag."""
    for flag, classes in masked_classes.items():
        unknown = [c for c in classes if c not in spec.classes]
        if unknown:
            raise ConfigError(
                f"trainer.masked_classes.{flag}: unknown classes {unknown} (classes {spec.classes})"
            )
        if len(classes) >= len(spec.classes):
            raise ConfigError(
                f"trainer.masked_classes.{flag}: masks every class {spec.classes}; at least one must stay"
            )


def masked_cross_entropy(
    logits: torch.Tensor, label: torch.Tensor, class_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Per-event cross entropy; ``class_mask`` (events, classes) True removes that class from the
    event's softmax (its logit is set to -inf: the softmax renormalises over the other classes and the
    removed logit gets zero gradient)."""
    if class_mask is not None:
        logits = logits.masked_fill(class_mask, float("-inf"))
    return F.cross_entropy(logits, label, reduction="none")


def normalize_class_weights(
    labels: np.ndarray, weights: torch.Tensor, idx: np.ndarray, n_classes: int
) -> torch.Tensor:
    """Per-event weights with every class summing to 1 over ``idx``."""
    w = weights.clone()
    for c in range(n_classes):
        sel = idx[labels[idx] == c]
        total = float(w[sel].sum())
        if total > 0:
            w[sel] /= total
    return w


def weighted_auc(
    label: np.ndarray, score: np.ndarray, weight: np.ndarray, positive: int
) -> float:
    """ROC AUC (trapezoidal, weighted) of class ``positive`` against everything else, without scikit-learn."""
    order = np.argsort(-score, kind="stable")
    y, w = label[order] == positive, np.clip(weight[order], 0, None)
    tps, fps = np.cumsum(w * y), np.cumsum(w * ~y)
    if tps[-1] <= 0 or fps[-1] <= 0:
        return float("nan")
    tpr = np.concatenate([[0.0], tps / tps[-1]])
    fpr = np.concatenate([[0.0], fps / fps[-1]])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(tpr, fpr))


def aux_targets(spec: NetworkSpec) -> dict[str, int]:
    """Auxiliary head name -> the class label it discriminates (its index in ``spec.classes``)."""
    return {o.name: spec.classes.index(o.name) for o in spec.outputs[1:]}


def validation_metrics(
    model: CoReNet,
    data: Batches,
    val_idx: np.ndarray,
    labels: np.ndarray,
    weights: torch.Tensor,
    class_mask: np.ndarray | None = None,
) -> dict:
    """Weighted cross entropy and main-class-vs-rest AUC on the validation fold(s).

    ``class_mask`` (len(val_idx), classes), True = class removed from the event's softmax
    (``masked_classes``): the loss uses the probabilities with those classes set to 0 and the row
    renormalised, as the training loss; the AUC uses the full probabilities.

    Side-effect free: the torch RNG state is saved and restored so the training stream is identical
    to a run without validation; the caller restores ghost batches.
    """
    rng_state = torch.get_rng_state()
    was_training = model.training
    probs, _, _ = predict(model, data, val_idx)
    torch.set_rng_state(rng_state)
    if was_training:
        model.train()
    label = labels[val_idx]
    w = np.clip(weights.numpy()[val_idx], 0, None)
    p_loss = probs
    if class_mask is not None:
        rows = class_mask.any(1)
        p_loss = probs.copy()
        kept = np.where(class_mask[rows], 0.0, probs[rows])
        p_loss[rows] = kept / kept.sum(1, keepdims=True)
    p = np.clip(p_loss[np.arange(len(label)), label], 1e-12, None)
    out = {
        "val_events": len(label),
        "val_loss": float(-(w * np.log(p)).sum() / max(w.sum(), 1e-12)),
    }
    main = model.spec.main_class
    if 0 < int((label == main).sum()) < len(label):
        out["val_auc"] = weighted_auc(label, probs[:, main], w, main)
    return out


def loss_of_batch(
    model: CoReNet,
    batch: dict,
    label: torch.Tensor,
    w: torch.Tensor,
    aux: dict[str, int],
    head_weights: dict[str, float],
    class_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted CE on the class logits + sum_o head_weight[o] * weighted BCE of the auxiliary heads.
    ``class_mask``: classes removed from the softmax per event (``masked_cross_entropy``)."""
    out = model(batch)
    w_sum = w.sum()
    safe_w_sum = w_sum.clamp(min=1e-12)
    logits = out["logits"]
    loss = (masked_cross_entropy(logits, label, class_mask) * w).sum() / safe_w_sum
    for name, cls in aux.items():
        target = (label == cls).to(out["heads"][name].dtype)
        bce = F.binary_cross_entropy_with_logits(
            out["heads"][name], target, reduction="none"
        )
        loss = loss + head_weights.get(name, 1.0) * (bce * w).sum() / safe_w_sum
    return torch.where(w_sum > 0, loss, torch.zeros_like(loss))


def train_fold(
    ds: H5Dataset, spec: NetworkSpec, config: dict, fold: int, args, device
) -> Path:
    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)
    n_classes = len(spec.classes)
    labels = ds.labels.numpy()
    train_idx, test_idx = ds.fold_indices(fold)
    val_idx = train_idx[:0]
    exclude_folds = resolve_exclude_folds(args.exclude_folds, fold, ds.n_folds)
    if exclude_folds:
        keep = ~np.isin(ds.folds.numpy()[train_idx], exclude_folds)
        val_idx, train_idx = train_idx[~keep], train_idx[keep]
    weights = (
        normalize_class_weights(labels, ds.weights, train_idx, n_classes)
        if args.class_norm
        else ds.weights
    )
    # validation weights are class-normalised over the validation events, so val_loss is on the same
    # (class-balanced) footing as the training loss; training itself uses `weights` only
    val_weights = (
        normalize_class_weights(labels, ds.weights, val_idx, n_classes)
        if (args.class_norm and len(val_idx))
        else ds.weights
    )
    logging.info(
        f"fold {fold}: {len(train_idx):,} training / {len(val_idx):,} validation / {len(test_idx):,} held-out events"
    )
    if args.early_stop_patience and not len(val_idx):
        raise SystemExit(
            f"fold {fold}: --early-stop-patience {args.early_stop_patience} needs validation events, but "
            f"--exclude-folds {exclude_folds} leaves none (held-out fold {fold}; folds 0..{ds.n_folds - 1}): "
            "exclude a fold other than the held-out one"
        )

    model = CoReNet(spec, device=str(device)).to(device)
    logging.info(
        f"{args.config}: classes {spec.classes}, {count_parameters(model):,} parameters"
    )
    if args.finetune_layers:
        check_finetune_layers(model, args.finetune_layers)
    data = Batches(ds, device)
    w_dev = weights.to(device)
    aux, head_weights = aux_targets(spec), dict(spec.training.head_weights or {})
    val_class_mask = data.class_mask(
        torch.as_tensor(val_idx, device=device), args.masked_classes, n_classes
    )
    if val_class_mask is not None:
        val_class_mask = val_class_mask.cpu().numpy()

    model.train()
    with torch.no_grad():
        for _, batch in data.iter(train_idx, 131072):
            model.updateMeanStd(batch)
    model.initMeanStd()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        capturable=(device.type == "cuda"),
        fused=(device.type == "cuda"),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(args.lr_milestones), gamma=args.lr_gamma
    )
    amp_dtype = (
        torch.bfloat16
        if args.precision == "bf16" and device.type == "cuda"
        else torch.float16
        if args.precision == "fp16" and device.type == "cuda"
        else None
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(args.precision == "fp16" and device.type == "cuda")
    )
    average = _WeightAverage.from_args(args, model)
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = {k: getattr(args, k) for k in RECIPE_DEFAULTS}
    # trainable parameters of the fine-tuning stage, set at the freeze epoch
    n_trainable = None

    def metadata(epoch: int) -> dict:
        return {
            "fold": fold,
            "epoch": epoch,
            "exclude_folds": exclude_folds,
            "input": str(args.input),
            "n_folds": ds.n_folds,
            "fold_rule": ds.fold_rule,
            "fold_seed": ds.fold_seed,
            **recipe,
            "finetune_trainable_parameters": n_trainable,
        }

    history, history_path = [], out_dir / f"history_fold{fold}.json"
    best_auc, best_epoch, best_state, bad, stopped = (
        None,
        None,
        None,
        0,
        False,
    )  # early stopping state
    start_epoch = 0
    resume_arg = getattr(args, "resume", None)
    if resume_arg:
        resume_path = (
            _find_latest_resume_checkpoint(out_dir, fold)
            if resume_arg == "auto"
            else Path(resume_arg)
        )
        if resume_path is not None and resume_path.exists():
            ckpt_data = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_data["model"], strict=True)
            ckpt_epoch = int(ckpt_data.get("metadata", {}).get("epoch", -1))
            start_epoch = ckpt_epoch + 1
            tstate = ckpt_data.get("training_state") or {}
            if start_epoch > args.freeze_epoch:
                if args.finetune_layers:
                    n_trainable = freeze_heads(model, args.finetune_layers)
                else:
                    n_trainable = count_trainable(model)
                if args.finetune_reset_optimizer:
                    lr_now = (
                        args.finetune_lr if args.finetune_lr is not None else args.lr
                    )
                    optimizer, scheduler = _reset_optimizer(
                        model, lr_now, args.lr_milestones, args.lr_gamma
                    )
            if "optimizer" in tstate:
                optimizer.load_state_dict(tstate["optimizer"])
            if "scheduler" in tstate:
                scheduler.load_state_dict(tstate["scheduler"])
            if "scaler" in tstate and scaler.is_enabled():
                scaler.load_state_dict(tstate["scaler"])
            if average is not None and "average" in tstate:
                average.load_state_dict(tstate["average"])
            if "history" in tstate:
                history = list(tstate["history"])
            best_auc = tstate.get("best_auc", best_auc)
            best_epoch = tstate.get("best_epoch", best_epoch)
            if tstate.get("best_state") is not None:
                best_state = {k: v.to(device) for k, v in tstate["best_state"].items()}
            bad = int(tstate.get("bad", 0))
            logging.info(
                f"fold {fold}: resumed from {resume_path} (epoch {ckpt_epoch} -> starting at epoch {start_epoch})"
            )
        elif resume_arg != "auto":
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")

    def _autocast():
        if amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return contextlib.nullcontext()

    epoch = max(start_epoch - 1, 0)
    for epoch in range(start_epoch, args.epochs):
        bs, n_gb = (
            finetune_batch(epoch, args.batch_size_init, args.finetune_batch_size)
            if epoch >= args.freeze_epoch
            else batch_schedule(epoch, args.batch_size_init)
        )
        model.setGhostBatches(n_gb)
        if epoch == args.freeze_epoch:
            if args.finetune_layers:
                n_trainable = freeze_heads(model, args.finetune_layers)
            else:
                n_trainable = count_trainable(model)
            if args.finetune_reset_optimizer:
                lr_now = (
                    args.finetune_lr
                    if args.finetune_lr is not None
                    else optimizer.param_groups[0]["lr"]
                )
                optimizer, scheduler = _reset_optimizer(
                    model, lr_now, args.lr_milestones, args.lr_gamma
                )
            if args.finetune_lr is not None:
                for group in optimizer.param_groups:
                    group["lr"] = args.finetune_lr
            logging.info(
                f"fold {fold}: fine-tuning from epoch {epoch}: trainable layers "
                + (
                    f"{args.finetune_layers}"
                    if args.finetune_layers
                    else "all (nothing frozen)"
                )
                + f", {n_trainable:,} trainable parameters, lr {optimizer.param_groups[0]['lr']:.2e}, "
                f"batch size {bs}, {n_gb} ghost batches"
                + (", optimizer reset" if args.finetune_reset_optimizer else "")
            )
        model.train()
        n_batches = len(train_idx) // bs
        use_cg = (
            device.type == "cuda"
            and args.cuda_graph_max_bs > 0
            and bs <= args.cuda_graph_max_bs
            and n_batches > 5
            and not scaler.is_enabled()
            and (average is None or average.mode != "ema")
        )
        cg_graph = None
        cg_stream = None
        static_batch = None
        static_label = None
        static_w = None
        static_mask = None
        static_loss = None
        cg_warmup = 3
        if use_cg:
            cg_stream = torch.cuda.Stream(device=device)
            cg_stream.wait_stream(torch.cuda.current_stream(device=device))

        loss_acc = torch.zeros((), device=device, dtype=torch.float64)
        w_acc = torch.zeros((), device=device, dtype=torch.float64)
        for i, (sel, batch) in enumerate(
            data.iter(train_idx, bs, shuffle=True, drop_last=True)
        ):
            w = w_dev[sel].clamp(min=0)
            label_b = data.labels[sel]
            class_mask = data.class_mask(sel, args.masked_classes, n_classes)

            if use_cg and i < cg_warmup:
                try:
                    with torch.cuda.stream(cg_stream):
                        optimizer.zero_grad(set_to_none=True)
                        with _autocast():
                            loss = loss_of_batch(
                                model, batch, label_b, w, aux, head_weights, class_mask
                            )
                        loss.backward()
                        optimizer.step()
                        ws = w.sum()
                        loss_acc += loss.detach().to(torch.float64) * ws.to(
                            torch.float64
                        )
                        w_acc += ws.to(torch.float64)
                    if i == cg_warmup - 1:
                        torch.cuda.current_stream(device=device).wait_stream(cg_stream)
                except Exception as e:
                    logging.warning(
                        f"CUDA Graph warmup failed ({e}); falling back to eager."
                    )
                    torch.cuda.current_stream(device=device).wait_stream(cg_stream)
                    use_cg = False
                continue

            if use_cg and i == cg_warmup:
                try:
                    static_batch = {k: v.clone() for k, v in batch.items()}
                    static_label = label_b.clone()
                    static_w = w.clone()
                    static_mask = None if class_mask is None else class_mask.clone()
                    cg_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg_graph):
                        optimizer.zero_grad(set_to_none=True)
                        with _autocast():
                            static_loss = loss_of_batch(
                                model,
                                static_batch,
                                static_label,
                                static_w,
                                aux,
                                head_weights,
                                static_mask,
                            )
                        static_loss.backward()
                        optimizer.step()
                    cg_graph.replay()
                    ws = static_w.sum()
                    loss_acc += static_loss.detach().to(torch.float64) * ws.to(
                        torch.float64
                    )
                    w_acc += ws.to(torch.float64)
                    logging.info(
                        f"fold {fold}: epoch {epoch:02d} using CUDA Graph (bs={bs})"
                    )
                    continue
                except Exception as e:
                    logging.warning(
                        f"CUDA Graph capture failed ({e}); falling back to eager."
                    )
                    use_cg = False
                    cg_graph = None
                    static_batch = None
                    static_label = None
                    static_w = None
                    static_mask = None
                    static_loss = None

            if use_cg and cg_graph is not None:
                for k, v in batch.items():
                    static_batch[k].copy_(v, non_blocking=True)
                static_label.copy_(label_b, non_blocking=True)
                static_w.copy_(w, non_blocking=True)
                if static_mask is not None and class_mask is not None:
                    static_mask.copy_(class_mask, non_blocking=True)
                cg_graph.replay()
                ws = static_w.sum()
                loss_acc += static_loss.detach().to(torch.float64) * ws.to(
                    torch.float64
                )
                w_acc += ws.to(torch.float64)
                continue

            optimizer.zero_grad(set_to_none=True)
            with _autocast():
                loss = loss_of_batch(
                    model, batch, label_b, w, aux, head_weights, class_mask
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            if average is not None:
                average.on_step(epoch)
            ws = w.sum()
            loss_acc += loss.detach().to(torch.float64) * ws.to(torch.float64)
            w_acc += ws.to(torch.float64)

        if cg_graph is not None:
            torch.cuda.synchronize(device=device)
            del (
                cg_graph,
                static_batch,
                static_label,
                static_w,
                static_mask,
                static_loss,
                cg_stream,
            )
        loss_sum = float(loss_acc.item())
        w_sum = float(w_acc.item())
        scheduler.step()
        if average is not None and average.on_epoch_end(epoch):
            logging.info(
                f"fold {fold}: epoch {epoch:02d}: averaged weights ({average}, {average.n} "
                f"{'snapshots' if average.mode == 'swa' else 'steps'}) swapped into the model"
            )
        entry = {
            "epoch": epoch,
            "batch_size": bs,
            "ghost_batches": n_gb,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": loss_sum / max(w_sum, 1e-12),
        }
        if len(val_idx):
            entry.update(
                validation_metrics(
                    model, data, val_idx, labels, val_weights, val_class_mask
                )
            )
            model.setGhostBatches(n_gb)  # predict() set them to 0
        history.append(entry)
        if args.save_every_epoch:
            tstate = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "average": average.state_dict() if average is not None else None,
                "history": history,
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "best_state": (
                    None
                    if best_state is None
                    else {k: v.detach().cpu() for k, v in best_state.items()}
                ),
                "bad": bad,
            }
            save_checkpoint(
                out_dir / f"model_fold{fold}_epoch{epoch:02d}.pkl",
                model,
                config,
                args.config,
                metadata(epoch),
                training_state=tstate,
            )
        history_path.write_text(
            json.dumps(
                {
                    "fold": fold,
                    "exclude_folds": exclude_folds,
                    "n_folds": ds.n_folds,
                    "fold_rule": ds.fold_rule,
                    "fold_seed": ds.fold_seed,
                    "config": str(args.config),
                    "classes": spec.classes,
                    "recipe": recipe,
                    "finetune_trainable_parameters": n_trainable,
                    "n_train": len(train_idx),
                    "n_val": len(val_idx),
                    "history": history,
                },
                indent=1,
            )
        )
        logging.info(
            f"fold {fold} | epoch {epoch:02d} | bs {bs:6d} | gbn {n_gb:2d} | lr {optimizer.param_groups[0]['lr']:.2e} | loss {entry['train_loss']:.5f}"
            + (
                f" | val loss {entry['val_loss']:.5f} | val auc {entry.get('val_auc', float('nan')):.5f}"
                if len(val_idx)
                else ""
            )
        )
        if args.early_stop_patience:
            auc = entry.get("val_auc")
            if auc is None or not np.isfinite(auc):
                val_label = labels[val_idx]
                counts = {
                    c: int((val_label == i).sum()) for i, c in enumerate(spec.classes)
                }
                raise SystemExit(
                    f"fold {fold}: epoch {epoch}: no validation AUC, so --early-stop-patience cannot be applied: "
                    f"the validation folds {exclude_folds} hold {counts} events (positive-weight events of "
                    f"class {spec.main_class} `{spec.classes[spec.main_class]}` and of another class are needed)"
                )
            if best_auc is None or auc > best_auc:
                best_auc, best_epoch, bad = auc, epoch, 0
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            else:
                bad += 1
            if bad >= args.early_stop_patience:
                stopped = True
                logging.info(
                    f"fold {fold}: early stopping after epoch {epoch}: the validation AUC did not improve for "
                    f"{bad} epochs (best {best_auc:.5f} at epoch {best_epoch})"
                )
                break

    final_epoch = args.epochs - 1 if not stopped else epoch
    if args.early_stop_patience and best_state is not None:
        model.load_state_dict(
            best_state
        )  # keep the weights of the best validation epoch
        final_epoch = best_epoch
        doc = json.loads(history_path.read_text())
        doc.update(
            {
                "best_epoch": best_epoch,
                "stopped_after_epoch": epoch if stopped else None,
                "early_stop_patience": args.early_stop_patience,
            }
        )
        history_path.write_text(json.dumps(doc, indent=1))
        logging.info(
            f"fold {fold}: keeping the weights of epoch {best_epoch} (validation AUC {best_auc:.5f})"
        )
    ckpt = out_dir / f"model_fold{fold}.pkl"
    save_checkpoint(ckpt, model, config, args.config, metadata(final_epoch))
    probs, views, heads = predict(model, data, test_idx)
    write_predictions(
        out_dir / f"predictions_fold{fold}.h5",
        ds,
        test_idx,
        probs,
        views,
        heads,
        spec,
        attrs={
            "checkpoint": str(ckpt),
            "config": str(Path(args.config).resolve()),
            "n_parameters": count_parameters(model),
            "fold": fold,
            "n_folds": ds.n_folds,
            "fold_rule": ds.fold_rule,
            "fold_seed": ds.fold_seed,
        },
    )
    logging.info(
        f"fold {fold}: saved {ckpt.name}, {history_path.name} and predictions ({time.time() - t0:.0f}s)"
    )
    return ckpt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="corenet-train",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config", required=True, help="network configuration (.yaml or .json)"
    )
    p.add_argument(
        "--input", required=True, help="HDF5 file with all folds (docs/Dataset.md)"
    )
    p.add_argument("--output-dir", default="runs/corenet")
    p.add_argument(
        "--fold",
        type=int,
        default=-1,
        help="held-out (test) fold, or -1 for every fold in turn",
    )
    p.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="use fold = squares(event) %% K computed from EVENT/event instead of the EVENT/fold column",
    )
    p.add_argument(
        "--fold-seed",
        type=int,
        default=FOLD_SEED,
        help=f"seed of the squares(event) %% K rule [{FOLD_SEED}, the seed of the example files]",
    )
    p.add_argument(
        "--exclude-folds",
        type=exclude_fold,
        nargs="*",
        default=[],
        help="folds left out of training and used for per-epoch validation; "
        "`next` = the fold (k + 1) %% n_folds of the held-out fold k",
    )
    g = p.add_argument_group(
        "training recipe (default: the `trainer:` section of --config, else the built-in value)"
    )
    g.add_argument(
        "--epochs", type=int, help=f"number of epochs [{RECIPE_DEFAULTS['epochs']}]"
    )
    g.add_argument(
        "--freeze-epoch",
        type=int,
        help="epoch at which the fine-tuning stage starts: all but --finetune-layers are frozen "
        f"[{RECIPE_DEFAULTS['freeze_epoch']}]",
    )
    g.add_argument(
        "--finetune-layers",
        nargs="+",
        metavar="PREFIX",
        help="parameter-name prefixes that stay trainable from --freeze-epoch on, or `none` to freeze "
        f"nothing [{' '.join(HEAD_PREFIXES)}]",
    )
    g.add_argument(
        "--finetune-lr",
        type=float,
        help="learning rate set at --freeze-epoch; the milestones continue from it [keep the schedule]",
    )
    g.add_argument(
        "--finetune-batch-size",
        type=int,
        help="batch size from --freeze-epoch on [keep the schedule]",
    )
    g.add_argument(
        "--finetune-reset-optimizer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="at --freeze-epoch, start a new optimizer and learning-rate schedule over the trainable "
        "parameters [off]",
    )
    g.add_argument(
        "--masked-classes",
        nargs="*",
        metavar="FLAG=CLASS[,CLASS...]",
        help="classes removed from the softmax for events with EVENT/FLAG true, e.g. SR=d4; "
        "overrides the trainer section",
    )
    g.add_argument(
        "--lr", type=float, help=f"Adam learning rate [{RECIPE_DEFAULTS['lr']}]"
    )
    g.add_argument(
        "--lr-milestones",
        type=int,
        nargs="*",
        help="epochs after which the learning rate is multiplied by --lr-gamma [15 .. 24]",
    )
    g.add_argument(
        "--lr-gamma",
        type=float,
        help=f"learning-rate decay factor [{RECIPE_DEFAULTS['lr_gamma']}]",
    )
    g.add_argument(
        "--batch-size-init",
        type=int,
        help=f"epoch-0 batch size; doubles at epochs 1, 3, 6, 10 [{RECIPE_DEFAULTS['batch_size_init']}]",
    )
    g.add_argument(
        "--class-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="normalise the weights of every class to 1 over the training set [on]",
    )
    g.add_argument(
        "--seed",
        type=int,
        help=f"random seed (the seed of fold k is seed + k) [{RECIPE_DEFAULTS['seed']}]",
    )
    g.add_argument(
        "--early-stop-patience",
        type=int,
        help="stop when the validation AUC has not improved for this many epochs "
        f"and keep the weights of the best epoch; 0 = train every epoch; needs --exclude-folds [{RECIPE_DEFAULTS['early_stop_patience']}]",
    )
    g.add_argument(
        "--rest-order",
        choices=["pt", "selector"],
        help="ordering of the 'rest' selector [pt]",
    )
    g.add_argument(
        "--precision",
        choices=["fp32", "bf16", "fp16"],
        help="mixed-precision mode on CUDA: fp32 (default, off), bf16, or fp16 (with GradScaler)",
    )
    g.add_argument(
        "--cuda-graph-max-bs",
        type=int,
        help=f"capture CUDA Graph for CUDA training epochs with batch_size <= this value; 0 disables [{RECIPE_DEFAULTS['cuda_graph_max_bs']}]",
    )
    g.add_argument(
        "--average",
        choices=["swa", "ema"],
        help="weight averaging over an epoch window: swa (epoch mean) or ema (per-step EMA) [off]",
    )
    g.add_argument(
        "--average-start",
        type=int,
        help="first 0-based epoch of the weight-averaging window [0]",
    )
    g.add_argument(
        "--average-end",
        type=int,
        help="last 0-based epoch of the weight-averaging window, after which averaged weights replace live weights [epochs - 1]",
    )
    g.add_argument(
        "--ema-decay",
        type=float,
        help=f"per-step decay factor for --average ema [{RECIPE_DEFAULTS['ema_decay']}]",
    )
    p.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="also save model_fold{k}_epoch{e}.pkl (with optimizer/scheduler state for --resume) after every epoch",
    )
    p.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="resume from a saved epoch checkpoint (path, or omit path to auto-pick latest model_fold{k}_epoch*.pkl in --output-dir)",
    )
    p.add_argument(
        "--device",
        default="cuda",
        help="torch device; falls back to cpu when CUDA is unavailable",
    )
    return p


def exclude_fold(text: str):
    """An --exclude-folds entry: a fold number or the word `next`."""
    if text == "next":
        return text
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a fold number or `next`, got {text!r}"
        ) from None


def resolve_exclude_folds(entries: list, fold: int, n_folds: int) -> list[int]:
    """The validation folds of held-out fold ``fold``: `next` becomes (fold + 1) % n_folds."""
    return [(fold + 1) % n_folds if e == "next" else int(e) for e in entries]


def _check_recipe(r: dict) -> None:
    """Types and ranges of the training-recipe options."""

    def is_int(x):
        return isinstance(x, int) and not isinstance(x, bool)

    def is_num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def is_masked_classes(x):
        if not isinstance(x, dict):
            return False
        return all(
            isinstance(k, str)
            and k
            and isinstance(v, list)
            and v
            and all(isinstance(c, str) for c in v)
            and len(set(v)) == len(v)
            for k, v in x.items()
        )

    rules = {
        "epochs": (lambda x: is_int(x) and x >= 1, "an integer >= 1"),
        "freeze_epoch": (lambda x: is_int(x) and x >= 0, "an integer >= 0"),
        "lr": (lambda x: is_num(x) and x > 0, "a number > 0"),
        "lr_milestones": (
            lambda x: isinstance(x, list) and all(is_int(e) and e >= 0 for e in x),
            "a list of integers >= 0",
        ),
        "lr_gamma": (lambda x: is_num(x) and x > 0, "a number > 0"),
        "batch_size_init": (lambda x: is_int(x) and x >= 1, "an integer >= 1"),
        "class_norm": (lambda x: isinstance(x, bool), "true or false"),
        "seed": (lambda x: is_int(x), "an integer"),
        "rest_order": (lambda x: x in ("pt", "selector"), "'pt' or 'selector'"),
        "early_stop_patience": (lambda x: is_int(x) and x >= 0, "an integer >= 0"),
        "finetune_layers": (
            lambda x: isinstance(x, list) and all(isinstance(e, str) and e for e in x),
            "a list of parameter-name prefixes (or 'none')",
        ),
        "finetune_lr": (lambda x: x is None or (is_num(x) and x > 0), "a number > 0"),
        "finetune_batch_size": (
            lambda x: x is None or (is_int(x) and x >= 1),
            "an integer >= 1",
        ),
        "finetune_reset_optimizer": (lambda x: isinstance(x, bool), "true or false"),
        "masked_classes": (
            is_masked_classes,
            "a mapping flag name -> non-empty list of distinct class names",
        ),
        "precision": (
            lambda x: x in ("", "bf16", "fp16"),
            "'', 'fp32', 'bf16', or 'fp16'",
        ),
        "cuda_graph_max_bs": (
            lambda x: is_int(x) and x >= 0,
            "an integer >= 0",
        ),
        "average": (
            lambda x: x is None or (isinstance(x, str) and x.lower() in ("swa", "ema")),
            "None, 'swa', or 'ema'",
        ),
        "average_start": (
            lambda x: x is None or (is_int(x) and x >= 0),
            "an integer >= 0",
        ),
        "average_end": (
            lambda x: x is None or (is_int(x) and x >= 0),
            "an integer >= 0",
        ),
        "ema_decay": (
            lambda x: is_num(x) and 0 < x < 1,
            "a number in (0, 1)",
        ),
    }
    for key, (ok, what) in rules.items():
        if key in r and not ok(r[key]):
            raise ConfigError(f"trainer.{key} must be {what}, got {r[key]!r}")


def resolve_recipe(args, config: dict, spec: NetworkSpec | None = None):
    """Fill the recipe options of ``args``: command line > ``trainer:`` section > built-in default.
    With ``spec``, the class names of ``masked_classes`` are checked against ``spec.classes``."""
    section = config.get("trainer", {}) or {}
    if not isinstance(section, dict):
        raise ConfigError("trainer must be a mapping")
    unknown = set(section) - set(RECIPE_DEFAULTS)
    if unknown:
        raise ConfigError(
            f"trainer: unknown keys {sorted(unknown)} (known: {', '.join(RECIPE_DEFAULTS)})"
        )
    if args.masked_classes is not None:  # command line: FLAG=CLASS[,CLASS...]
        args.masked_classes = parse_masked_classes(args.masked_classes)
    for key, default in RECIPE_DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, section.get(key, default))
    args.finetune_layers = parse_finetune_layers(args.finetune_layers)
    args.precision = _normalize_precision(args.precision)
    if args.average is not None:
        args.average = str(args.average).lower()
    _check_recipe({k: getattr(args, k) for k in RECIPE_DEFAULTS})
    if spec is not None:
        check_masked_classes_config(args.masked_classes, spec)
    return args


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    config = read_config_dict(args.config)
    spec = parse_config(config)
    resolve_recipe(args, config, spec)
    if args.early_stop_patience and not args.exclude_folds:
        build_parser().error(
            "--early-stop-patience needs a validation fold: pass --exclude-folds"
        )
    if args.n_folds is not None and args.n_folds < 1:
        build_parser().error(f"--n-folds must be >= 1, got {args.n_folds}")
    device = torch.device(
        args.device
        if torch.cuda.is_available() and args.device.startswith("cuda")
        else "cpu"
    )
    ds = H5Dataset(
        args.input,
        spec,
        rest_order=args.rest_order,
        n_folds=args.n_folds,
        fold_seed=args.fold_seed,
        masked_classes=args.masked_classes,
    )
    if not ds.has_folds:
        raise SystemExit(
            f"{args.input}: no {FOLD_KEY} dataset; training needs the fold of every event: pass --n-folds K "
            "to use fold = squares(event) % K from EVENT/event"
        )
    logging.info(
        f"{args.input}: {len(ds):,} events, {ds.n_folds} folds ({ds.fold_rule}), device={device}, recipe "
        + ", ".join(f"{k}={getattr(args, k)}" for k in RECIPE_DEFAULTS)
    )
    folds = sorted(set(ds.folds.tolist())) if args.fold < 0 else [args.fold]
    for fold in folds:
        train_fold(ds, spec, config, fold, args, device)


if __name__ == "__main__":
    main()
