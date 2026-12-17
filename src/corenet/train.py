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
import json
import logging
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
}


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
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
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
    logits = out["logits"]
    loss = (masked_cross_entropy(logits, label, class_mask) * w).sum() / w_sum
    for name, cls in aux.items():
        target = (label == cls).to(out["heads"][name].dtype)
        bce = F.binary_cross_entropy_with_logits(
            out["heads"][name], target, reduction="none"
        )
        loss = loss + head_weights.get(name, 1.0) * (bce * w).sum() / w_sum
    return loss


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

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(args.lr_milestones), gamma=args.lr_gamma
    )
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
    for epoch in range(args.epochs):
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
        loss_sum, w_sum = 0.0, 0.0
        for chunk, batch in data.iter(train_idx, bs, shuffle=True, drop_last=True):
            sel = torch.as_tensor(chunk, device=device)
            w = w_dev[sel].clamp(min=0)
            if w.sum() <= 0:
                continue
            class_mask = data.class_mask(sel, args.masked_classes, n_classes)
            loss = loss_of_batch(
                model, batch, data.labels[sel], w, aux, head_weights, class_mask
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * w.sum().item()
            w_sum += w.sum().item()
        scheduler.step()
        if args.save_every_epoch:
            save_checkpoint(
                out_dir / f"model_fold{fold}_epoch{epoch:02d}.pkl",
                model,
                config,
                args.config,
                metadata(epoch),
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
    p.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="also save model_fold{k}_epoch{e}.pkl after every epoch",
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
