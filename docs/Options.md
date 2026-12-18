# CoReNet Options

The settings live in the event description file, in two sections: `training:` for the network and
`trainer:` for the training. Every `trainer:` setting can also be given on the `corenet-train` command
line; a command-line flag wins over the file, which wins over the default. The settings used are
stored in the checkpoint and in the history file of every training.
[`examples/hh4b/hh4b_hyperparameters.yaml`](../examples/hh4b/hh4b_hyperparameters.yaml) and
[`examples/bbww/bbww_hyperparameters.yaml`](../examples/bbww/bbww_hyperparameters.yaml) are the two
examples with every setting written out; copy one and edit it.

## Network settings: `training:`

Changing one of these gives a different network: validate the file with `corenet-validate` and retrain.

| key | default | meaning |
|---|---|---|
| `features` | 8 | the width of the network, its main size knob; must be divisible by `attention_heads`; must be an even number when `phase_symmetric` is on; must be at least twice `attention_heads` when `kv_projection` is on |
| `attention_heads` | 2 | number of heads used when candidates are compared |
| `attention_gate` | true | gated comparison of candidates |
| `kv_projection` | true | reduced-size projections when candidates are compared |
| `phase_symmetric` | true | phase-symmetric layers |
| `reflect_eta` | true | use the forward–backward symmetry of the detector |
| `symmetric_pairs` | false | acts on every node made of two interchangeable objects taken directly from a collection, e.g. the two b jets of a Higgs candidate (`H1: [b, b]`) or the two jets of a W (`W_had: [q, q]`). `true`: the node gives the same result whichever of the two objects comes first (its layers run for both orders with the same weights and the results are averaged; no parameters are added). `false`: the two objects are read in the order of their candidate line. A node made of two composite objects (HH from its two Higgs candidates) is already symmetric in the default network; the switch does not act on it, and it has no option of its own |
| `head_weights` | 1.0 each | weight in the loss of the extra score of every output after the first, e.g. `{ttbar: 1.0}` |

## Training settings: `trainer:` or `corenet-train` flags

| key | flag | default | meaning |
|---|---|---|---|
| `epochs` | `--epochs` | 20 | number of epochs; the model after the last epoch is kept unless `early_stop_patience` is set |
| `lr` | `--lr` | 0.01 | learning rate |
| `lr_milestones` | `--lr-milestones` | 15, 16, ..., 24 | epochs after which the learning rate is multiplied by `lr_gamma` |
| `lr_gamma` | `--lr-gamma` | 0.25 | learning-rate decay factor |
| `batch_size_init` | `--batch-size-init` | 1024 | batch size of the first epoch; it is doubled at epochs 1, 3, 6 and 10 |
| `freeze_epoch` | `--freeze-epoch` | 15 | start of the fine-tuning stage: from this epoch on only the layers named by `finetune_layers` are trained (a value ≥ `epochs` disables this) |
| `finetune_layers` | `--finetune-layers PREFIX [PREFIX ...]` | `head_main.`, `head_reduce.`, `aux_heads.` (the output layers) | parameter-name prefixes that stay trainable from `freeze_epoch` on; `none` (the word, alone; `[]` in the file) freezes nothing |
| `finetune_lr` | `--finetune-lr` | unset | learning rate set at `freeze_epoch`; the `lr_milestones` after it multiply this value by `lr_gamma`; unset keeps the schedule |
| `finetune_batch_size` | `--finetune-batch-size` | unset | batch size from `freeze_epoch` on; the ghost batches of the stage are kept when they divide it, else the largest smaller number that does, so that every ghost batch has at least 8 events; unset keeps the schedule |
| `finetune_reset_optimizer` | `--finetune-reset-optimizer` / `--no-finetune-reset-optimizer` | off | at freeze_epoch, start a new optimizer and learning-rate schedule over the trainable parameters (a fresh fine-tuning stage) instead of continuing the main stage's optimizer |
| `masked_classes` | `--masked-classes FLAG=CLASS[,CLASS]` | none | classes removed from the softmax for the events flagged by `EVENT/FLAG`; the flagged events still train the other classes; the file must hold no flagged event of an excluded class |
| `class_norm` | `--class-norm` / `--no-class-norm` | true | give every class the same total weight in training |
| `seed` | `--seed` | 42 | random seed; fold `k` uses `seed + k` |
| `early_stop_patience` | `--early-stop-patience` | 0 | stop when the validation AUC (on the `--exclude-folds` fold) has not improved for this many epochs, and keep the weights of the best epoch; 0 trains every epoch. The validation fold must differ from the held-out fold and hold events of the main class (the class of the first output; class 1 without `labels:`) and of another class, otherwise the run stops with an error |
| `rest_order` | `--rest-order` | `pt` | order of the jets taken by a `rest` line: `pt`, or `selector` to keep the order of the previous candidate line on the same collection (e.g. `b: jets btag 4`) |
| `precision` | `--precision` | `fp32` (off) | mixed-precision mode on CUDA: `fp32` (exact fp32), `bf16`, or `fp16` (with `GradScaler`); `updateMeanStd`/`initMeanStd` always stay in fp32 |
| `cuda_graph_max_bs` | `--cuda-graph-max-bs` | 4096 | capture forward + backward + optimizer step into a CUDA Graph for CUDA training epochs with `batch_size <= cuda_graph_max_bs` (0 disables; falls back to eager automatically if unsupported) |
| `average` | `--average` | off | weight averaging over an epoch window: `swa` (uniform epoch-end mean) or `ema` (per-step exponential moving average); only parameters are averaged |
| `average_start` | `--average-start` | 0 | first 0-based epoch of the weight-averaging window |
| `average_end` | `--average-end` | `epochs - 1` | last 0-based epoch of the weight-averaging window, after which averaged weights replace the live weights |
| `ema_decay` | `--ema-decay` | 0.999 | per-step decay factor for `average: ema` |

`masked_classes` serves a training with a blinded region. Example: a classifier of the classes
`d3`, `d4` and `ttbar` is trained with the 4-tag data of the signal region left out of the file. The
3-tag data and the tt̄ events of the signal region are kept and flagged by `EVENT/SR`; with

```yaml
trainer:
  masked_classes:
    SR: [d4]        # for events with EVENT/SR true, the d4 class is removed from the softmax
```

these events train the network to tell `d3` from `ttbar` only, and no event of the signal region
pulls the `d4` score. `corenet-evaluate` and the prediction files always use all classes.

Write floating-point numbers with a decimal point (`0.005` or `5.0e-3`): YAML reads `5e-3` as a string,
which the validation rejects.

Other flags of `corenet-train`: `--config`, `--input`, `--output-dir`, `--fold` (held-out fold, `-1`
for every fold in turn), `--exclude-folds` (validation folds; `next` = the fold `(k + 1) % n_folds` of
the held-out fold `k`), `--n-folds K` (fold = `squares(event) % K` from `EVENT/event` instead of the
`EVENT/fold` column, [Dataset.md](./Dataset.md)), `--fold-seed` (seed of that rule, default 0, the seed
of the example files), `--save-every-epoch` (also save `model_fold{k}_epoch{e}.pkl` with optimizer/scheduler state after every epoch), `--resume [PATH]` (resume from a saved epoch checkpoint, or auto-pick the latest `model_fold{k}_epoch*.pkl` in `--output-dir` when no path is given) and `--device`.

## Fixed in code

These choices are part of the training procedure and the network and have no setting:

* the optimizer is Adam, and the learning rate is multiplied by `lr_gamma` after each epoch listed in `lr_milestones`;
* the batch size doubles at epochs 1, 3, 6 and 10, and the batches are split into 64, 16, 4, 1 and 0 ghost batches over those stages;
* from `freeze_epoch` on, only the layers named by `finetune_layers` (by default the output layers) keep training;
* the input file needs no standardization of its values;
* the event-level quantities `nSelJets` and `HT` are computed from the jets in the file; `nSelJets` enters as `log(nSelJets - (min_jets - 1))` ([EventInfo.md](./EventInfo.md)).

## Choosing the jets

Which jets are the b jets is written in the event description rather than in a setting, but it is
the thing most often changed ([EventInfo.md](./EventInfo.md)):

| to change | example |
|---|---|
| how the b jets are chosen | `b: jets pt 4` (the four leading jets, b tag ignored) instead of `b: jets btag 4` |
| how many other jets the Higgs candidates see | `other: jets rest 4` instead of `other: jets rest 8` |
| the order in which the b jets are given, the b-tag index as an input | `b: jets btag 4 order pt rank btag` (`order <column>`, `rank <column>`) |

Any change in `objects` or `training:` is a new network: run `corenet-validate` and retrain.
