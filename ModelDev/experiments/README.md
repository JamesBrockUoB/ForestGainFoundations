# experiments

Reproducible experiment suites for Forest Gain. Run everything from `ModelDev`:

```bash
python -m experiments SUITE [options]             # plan only: writes a manifest and prints the train.py commands
python -m experiments SUITE [options] --execute   # run the commands here, one after another
python -m experiments SUITE [options] --submit    # run them as a SLURM array, plus a report job
python -m experiments SUITE --help                # the options of one suite
```

Every run is a `train.py` command. A plan never trains anything; review the manifest before using `--execute` or
`--submit`. The benchmark search is the exception: with `--execute` it trains as it searches.

## The workflow

1. **benchmark**: Optuna search over architecture, learning rate, weight decay and batch size for each model
   (S1 + S2 inputs). The best trial of each model is retrained over several seeds with holdout evaluation (the
   confirmation), and the winners are written to `experiment_manifests/confirmed_configs.json`.
2. **Comparison suites** (`data-sources`, `losses`, `hardness`, `temporal`, `augmentation`, `maskclean`): change one
   thing at a time and keep everything else fixed, using the confirmed configuration of the model.
3. **Confirmation of a sweep:** suites that pick a best value from a sweep (`data-sources`, `losses`, `hardness`,
   `maskclean`) retrain the winners with holdout evaluation.

**Holdout rule.** Sweeps select on validation AP and never touch the holdout tiles. Only confirmation runs, or runs
started with `--eval-holdout`, are scored on the holdout. Choose configurations on validation AP; report holdout
numbers next to it and do not choose with them.

## Running on SLURM

Link the launcher once into the folder you submit from (it needs a `logs/` directory there):

```bash
cd /projects/b6be/jamesbrock.b6be
mkdir -p logs
ln -s ForestGainFoundations/ModelDev/experiments/run_fg.sh run_fg.sh
```

`sbatch run_fg.sh <arguments>` takes the same arguments as `python -m experiments` and adds `--submit` for you:

```bash
sbatch run_fg.sh benchmark --trials 25 --seeds 0 1 2 --then-confirm
sbatch run_fg.sh data-sources --model tsvit --from-confirmed --seeds 0 1 2 --then-confirm
sbatch run_fg.sh losses --seeds 0 1 2 --then-confirm
sbatch run_fg.sh evaluate --group <group> --after-queue
```

The job it creates is a small CPU launcher; its log lists the jobs it submitted. If the cluster refuses `sbatch` from
a compute node, use `bash run_fg.sh ...` on the login node instead.

| Flag | Effect |
|---|---|
| `--dry-run` | with `--submit`: print the `sbatch` commands, submit nothing |
| `--then-confirm` | with `--submit`: after the sweep, rank it, retrain the winners with holdout evaluation, and report |
| `--no-report` | no report job after the sweep |
| `--time`, `--mem`, `--max-parallel` | override resources (defaults: 24 h, 20 tasks at once; data-sources 4 h; memory 32G, or 96G for sits_scd, unet_convlstm and any run using AlphaEarth or Tessera) |
| `--after JOBID ...`, `--after-queue` | start after those jobs, or after all your queued and running jobs |
| `--index N` | only the N-th planned run |
| `--max-runs N` | cap the number of runs (smoke tests) |

Seeds are the outer loop (`--seeds 0 1 2` repeats every configuration per seed), so `--max-runs` still covers every
configuration. Task id = seed position × number of configurations + configuration index. The plan of a submission is
frozen in `experiment_manifests/<group>/manifest.json`.

`--then-confirm` submits a CPU planner job that runs after the sweep ends. It calls `sbatch` itself, so it needs the
cluster to allow submission from compute nodes; otherwise submit the sweep without it and confirm by hand when it has
finished.

## The suites

All suites accept the training options `--epochs`, `--patience`, `--batch-size`, `--data-dir`, `--holdout-dir`,
`--split-seed`, `--seed`/`--seeds`, `--loss-type hard|soft`, `--pos-weight W|auto` (BCE positive weight; the hardness suite and the `bce` grid of the losses suite use their own values) and `--eval-holdout`, and the tracking options `--group`,
`--wandb-project`, `--output-dir`. Keep `--split-seed` fixed so seeds are the only variation within a configuration.

## Pretrained model adapters

The existing `benchmark` Optuna search remains limited to the three from-scratch architectures. Pretrained models use
the same gain dataset, Lightning task, loss, validation metrics, and checkpoint evaluation, but their inputs and
encoder setup are model-specific.

TerraMind, Prithvi-EO-2, AnySat, SkySense++, and TiMo are available as foundation-model adapters. Follow
`foundation_models/README.md` for the official libraries and weights. Each adapter declares
the channels it requires and selects them by name from the full dataset stack. AnySat can additionally consume S1
when it is present; the other adapters use S2. `--foundation_train_mode` chooses `frozen`, `last_stage`, or `full`
encoder training. Foundation adapters are available to non-Optuna suites, but are intentionally excluded from the
architecture-search benchmark.

Checkpoint paths are ordinary command-line arguments and are copied into each generated manifest/run configuration;
there are no checkpoint environment variables and ModelDev does not need to be installed from or pointed at an
upstream model checkout. A confirmed model configuration also retains
`pretrained_checkpoint`, so later suites can reuse the same path. For example:

```bash
python train.py --model_type skysensepp --sources s2 \
  --checkpoint foundation_models/checkpoints/skysensepp_release_s2.pth

python -m experiments data-sources --model skysensepp --sources s2 \
  --checkpoint foundation_models/checkpoints/skysensepp_release_s2.pth --max-runs 1
```

### benchmark

Optuna TPE (multivariate, constant liar) per architecture on S1 + S2 with the `bce_focal_tversky` loss. The objective
is the **mean validation AP over `--search-seeds`** (default `0 1 2`); every trial is trained once per seed, and a trial
is scored only if every seed finishes. `--trials` is the total budget **per model**, shared by all parallel workers
(default 25, so 25 × 3 seeds × 3 models = 225 training runs).

| Option | Meaning |
|---|---|
| `--models` | models to search (default: all three) |
| `--trials`, `--search-seeds`, `--startup-trials` | budget, seeds per trial, random trials before TPE (default a third of the budget, 5 to 24) |
| `--workers` | with `--submit`: parallel workers per model (default 6) |
| `--tag MODEL=TAG` | with `--submit`: resume the study `forestgain_MODEL_TAG`; it adds trials until the study holds `--trials` |
| `--study-name`, `--storage-path`, `--worker-id` | by hand: a shared study and Optuna journal file, one model per study |

Search spaces: learning rate `3e-5`–`1e-3` and weight decay `1e-5`–`5e-2` (log scale), dropout `0`–`0.4`, batch size
`{2, 4, 8}`, plus per model

- **tsvit:** `embed_dim` {96, 128, 160, 192}, `num_heads` {2, 4, 8}, `depth_temporal` 1–4, `depth_spatial` {2, 4, 6},
  `patch_size` {8, 16, 32}, `skip_channels` {16, 24, 32, 48}
- **sits_scd:** `base_features` {24, 32, 48, 64}, attention channels {32, 64, 128}, `convs_per_block` 1–2
- **unet_convlstm:** `base_features` {24, 32, 48, 64}, `depth_temporal` 1–3, `lstm_kernel` {3, 5}, `convs_per_block` 1–2

Categorical lists must stay static per parameter name (an Optuna requirement), and every width must be divisible by
every head count offered.

Each worker writes `benchmark_<model>_worker<NN>.json` to the study folder
`experiment_manifests/benchmark_<model>_<tag>/`; the authoritative record is the Optuna journal in the same folder:

```python
import optuna
from experiments import _make_storage

study = optuna.load_study(
    study_name="forestgain_tsvit_<tag>",
    storage=_make_storage("experiment_manifests/benchmark_tsvit_<tag>/optuna_journal.log"),
)
print(study.best_trial.number + 1, study.best_value, study.best_params)
```

Notes: past about 6 workers per study TPE gains little, so raise `--trials` instead. The journal needs a filesystem with
working file locks. Failed trials (for example out-of-memory) are ignored by TPE but still use up budget, so check the
failure rate. A task that hits the time limit mid-trial leaves that trial "running" forever: it counts toward the
budget and is never selected. Set `--time` to about `ceil(trials / workers) × seeds × per-run time` plus a buffer.

**Confirmation.** The completed trials of all studies are pooled and the top `--top-k` trials per stratum
(`--stratify-by`, default `model`, `--top-k 1`) are retrained over `--seeds` with holdout evaluation. Runs are
strata × top-k × seeds (3 models × 1 × 3 seeds = 9). `--stratify-by` takes `none` (one global top-k), `model`, or a
config key such as `loss_name`.

```bash
python -m experiments benchmark --confirm --studies tsvit,forestgain_tsvit_<id>,<journal> sits_scd,... \
  --seeds 0 1 2 --submit
```

The studies are `MODEL,STUDY_NAME,JOURNAL_PATH`, separated by spaces. Without `--submit` or `--execute` the command
only prints the selected trials and the planned runs. `benchmark --submit --then-confirm` runs the whole chain and
prints the study names.

### data-sources

All 15 input combinations (every non-empty subset of S1, S2, AlphaEarth and Tessera, `SOURCE_SETS` in `defaults.py`)
with one fixed configuration, so that only the input changes. Use `--from-confirmed` to take learning rate, weight
decay, loss, model options and batch size from `confirmed_configs.json`; otherwise pass `--learning-rate`,
`--weight-decay`, `--loss`, `--model-opt` and `--batch-size`.

```bash
python -m experiments data-sources --model tsvit --from-confirmed --seeds 0 1 2 --submit --then-confirm
```

`--source-index N` runs a single combination (0–14); `--top-sources-from GROUP --top-k K` retrains the K best
combinations of a finished sweep (mean validation AP over seeds) with holdout evaluation. The sweep is 15 sets × seeds
runs, one per array task.

The benchmark tunes on S1 + S2, so the configuration may under-serve the embedding sources. Compare against the S1 + S2
baseline over the same seeds and treat differences smaller than the seed spread as ties; repeating the sweep with a
second architecture shows whether the ranking depends on one model's hyperparameters.

### losses

Each of six loss recipes over its own parameter grid, with the model's confirmed configuration (`LOSS_GRIDS` in
`suites/losses.py`): `bce` (pos_weight unset/auto/2/5), `dice`, `focal` and `bce_focal` (gamma × alpha), `focal_tversky`
and `bce_focal_tversky` (tversky alpha × gamma, beta = 1 − alpha). That is 53 configurations; with 3 seeds, 159 runs.
Runs are labelled `grid-<loss>-<parameters>`.

```bash
python -m experiments losses --model tsvit --seeds 0 1 2 --submit --then-confirm
python -m experiments losses --model tsvit --confirm-from <sweep group> --confirm-min-seeds 3 --seeds 0 1 2 --submit
```

The confirmation retrains the best configuration of every recipe with holdout evaluation (6 × 3 = 18 runs). Use
`--confirm-top-k 2` if two points of a recipe are within one seed std.

### hardness

TSViT only. BCE with `pos_weight` 5 under: no re-weighting (control); OHEM with threshold {0.5, 0.7, 0.9} × minimum
kept pixels {1024, 4096, 16384}; and learned pixel hardness (`hardness.c` {0.01, 0.1} × `hardness.alpha` {0.01, 0.05}
× head layer `decoder` or `decoder.final_head`; override the layer with `--hl-layer`). That is 18 configurations.
`--learning-rate`, `--weight-decay` and `--model-opt` apply; it does not read `confirmed_configs.json`.
Confirm with `--confirm-from GROUP`.

### confirmed

Each model's entry in `confirmed_configs.json` (else `train.py` defaults), trained over the seeds on a chosen tile set
and always scored on that set's holdout. It is how to repeat the confirmed models on other data, for example leaf-on
imagery:

```bash
sbatch run_fg.sh confirmed --label leaf_on --models tsvit sits_scd unet_convlstm --seeds 0 1 2 \
  --data-dir ../DataCollection/data/forest_gain_tiles_leaf_on \
  --holdout-dir ../DataCollection/data/holdout_tiles_leaf_on
```

Runs are named `<label>-<model>-s<seed>` (9 runs here) in the W&B group `confirmed_<timestamp>`; the report job runs
`aggregate` for validation and holdout results per model. It does not change `confirmed_configs.json`. Run the same
command without the directory options (and with `--label full_year`) for the full-year baseline. Different tiles
mean different holdouts, so compare the two as a rough indication.

### temporal

Frame subsets 2017+2024, 2017+2021+2024, 2017+2020+2022+2024 and the whole sequence (`--year-sets 2017,2024
2017,2021,2024` overrides), for one or several models (`--models`), each with its confirmed configuration. The
valid-pixel mask is taken over all years, so the scored pixels are the same for every subset. A pure comparison: add
`--eval-holdout` to log the holdout for every run.

```bash
python -m experiments temporal --models tsvit sits_scd unet_convlstm --seeds 0 1 2 --submit
```

### augmentation

Model, sources, loss, learning rate and weight decay fixed (`--learning-rate`, `--weight-decay`, `--model-opt`). The
baseline is `train.py`'s default: random 90° rotation and flip, S2 brightness jitter (`gain_sigma` 0.03, `frame_sigma`
0.01), no frame dropout, full tile, one repeat. Runs: all augmentation off, geometric only, spectral only; spectral
strength 0.1/0.03 and 0.2/0.05; interior-frame dropout 0.1 and 0.25; repeats 2, 4, 8 plus a no-augmentation control at 4;
random crops 128 and 192 px with 4 repeats (the crop must be a multiple of the patch size); and with `--loss-type soft`,
label jitter 0, 0.05, 0.1, 0.2. That is 14 configurations, 18 with the soft loss.

`repeats` multiplies the steps per epoch, so by default epochs and patience are divided by `repeats`
(`--match-steps`, off with `--no-match-steps`): every setting gets the same number of optimiser steps and only the
diversity of samples differs. A pure comparison; add `--eval-holdout` for holdout numbers.

### maskclean

Training on cleaned labels (`mask_cleaning.py`) with the model's confirmed configuration. Cleaning is applied to the
training labels only, in this order: confidence step, small-component removal, hole filling. Filtering ignores gain
pixels whose confidence is below the threshold, and hardening also sets the retained gain weights to 1. Removal drops
8-connected patches smaller than N px; filling fills 4-connected holes smaller than N px that do not touch the tile
border.

| Experiment | `train.py` flag | Values |
|---|---|---|
| Baseline | none | original masks |
| Small-component removal | `--min_gain_px N` | `--mask-sizes` (default 2, 5, 10, 25; size 1 is a no-op, `--mask-keep-noop` runs it) |
| Hole filling | `--fill_holes_px N` | same sizes |
| Confidence filtering | `--conf_filter T` | `--mask-confs` (default 0.50–0.90, step 0.05) |
| Confidence hardening | `--conf_harden T` | same thresholds (soft loss only) |
| Combinations (`--mask-stage combos`) | several | `--combo-morph` (default 5,5 and 10,10) alone and with filter / harden at `--combo-confs` (0.6, 0.7, 0.8) |

`--mask-stage singles|combos|all` (default all). With `--loss-type soft` the defaults give 41 configurations; with the
hard loss the harden runs are skipped, because the hard loss only uses the binary mask. Early stopping and `val_ap` use
the raw validation masks for every variant (`--mask-clean-val` cleans them too). After training, `train.py` also scores
the best checkpoint on the validation tiles with raw labels (`val_eval_*`) and with the variant's cleaned labels
(`val_eval_clean_*`), and the same for the holdout when it is evaluated (`test_*` / `test_clean_*`). Raw metrics are
the comparable ones; cleaned metrics are scored on a different target per variant.

## Confirmation and `confirmed_configs.json`

| Suite | Confirmation | How |
|---|---|---|
| benchmark | best trial per model | `benchmark --confirm --studies ...`, or `benchmark --submit --then-confirm` |
| losses, hardness, maskclean | best configuration of each family (losses and hardness by loss and re-weighting, maskclean by cleaning method) | `SUITE --confirm-from GROUP [--confirm-top-k K] [--confirm-min-seeds N]` |
| data-sources | the K best source sets | `--top-sources-from GROUP --top-k K` |
| temporal, augmentation | none: pure comparisons | `--eval-holdout` logs the holdout for every run |

`--confirm-min-seeds N` ignores configurations with fewer than N finished seeds, so nothing can win on a partial set
of seeds (with `--then-confirm` it defaults to the number of seeds). Use a fresh `--group` for every confirmation:
re-using one mixes old and new runs, and they would be counted as extra seeds. With `--then-confirm` the confirmation
group is `<sweep group>_confirm`. `--index N` runs a single planned confirmation run.

`experiment_manifests/confirmed_configs.json` holds the best configuration per model (learning rate, weight decay,
loss, model options, batch size), chosen by mean **validation** AP over the confirmation seeds. The benchmark
confirmation writes it: its report job runs `aggregate --update-confirmed-config`. The file is merged, so confirming
one model leaves the others in place, and only benchmark confirmations update it. `temporal`, `losses`, `maskclean` and
`data-sources --from-confirmed` read it, and fall back to `train.py` defaults with a warning when a model has no entry.

## Results

**Experiment tracking.** Every command carries labels so runs are named, grouped and reportable:

| Label | Meaning |
|---|---|
| `--wandb_group` | one launch: `<suite>_<timestamp>` (`--group` overrides); benchmark trials use the Optuna study name |
| `--variant` | seed-independent label of a configuration, e.g. `repeats4`, `trial07`, `confirm-tsvit-trial07` |
| `--suite`, `--wandb_tags` | suite and model |
| run name | `<variant>-s<seed>` |

`train.py` logs the full configuration to W&B and writes the run id and checkpoint directory to
`checkpoints/<run>/args.json`. The best-epoch validation AP is the summary key **`val_ap.max`** (not `val_ap`); the
reports read it. If a report shows empty validation columns, check this first. In the W&B UI, group by `variant` to
collapse seeds into mean and min/max curves.

**Reports.**

```bash
python report.py --group <sweep group> --baseline baseline          # validation AP over seeds per variant
python -m experiments aggregate --group <confirmation group>        # + holdout (test_*) metrics, best per architecture
```

`report.py` writes `<out>.runs.csv`, `<out>.csv`, `<out>.md` and `<out>.png`. `aggregate` writes `reports/<group>.md`,
`.json` and `.runs.csv`, ranking variants by mean validation AP with the holdout columns next to it and a second table
with the best configuration of every architecture. A sweep gets `report.py` and a confirmation gets `aggregate`
automatically as the report job of a submission.

**Holdout without retraining (`evaluate`).** Scores each run's best checkpoint on the holdout and writes
`reports/holdout_<name>.md`, `.runs.csv` and `.json`: the checkpoint `val_ap`, the validation metrics `val_eval_*` from
W&B, and the holdout `test_*` metrics.

```bash
python -m experiments evaluate --group data-sources_tsvit_20261129_130000
python -m experiments evaluate --model tsvit --filter lr0.000347795_wd0.00578682 --sets s1+s2 tessera
```

Select runs by W&B group (reads `checkpoints/<run>/args.json`) or by checkpoint directory name; the command refuses to
mix runs with different settings. `--submit` runs it as a GPU job; `--after-queue` waits for your queued jobs.

### Evaluating against manual ground truth

    python eval.py CKPT --test_dir /path/validation_tiles --labels weak|gt|both   # or EVAL_LABELS=...

`weak` scores against `labels/gain_confidence.tif`, `gt` against `labels/gain_manual.tif`, `both` runs both.
Training-time evaluations always use weak labels. Keep the cleaning options (`--min_gain_px` etc.) the same
across weak and gt runs so the numbers are comparable.

## Failed or cancelled tasks

Resubmit chosen tasks of a frozen plan; the configurations and the W&B group are identical:

```bash
python -m experiments resubmit experiment_manifests/<group>/manifest.json --array 12-14,24
```

Only resubmit tasks that have no finished W&B run, since duplicates count as extra seeds. A resubmission does not queue
a report or a confirmation. If a chained confirmation already ran on an incomplete sweep, confirm again by hand with a
new `--group`. Crashed and cancelled runs are ignored by the rankings, which read finished runs only; W&B, not the
existence of a manifest folder, shows what completed.

## Notes on the data

Tessera tiles can contain corrupt values that the export checks missed: finite but absurd values (up to 1.7e35) and
pixels that are bad in only some of their 128 channels. `read_physical` in `datasets.py` treats every embedding value
that is NaN, infinite or above `EMBEDDING_ABS_MAX` (50.0 in `config.py`) as missing, makes a pixel missing in **all**
channels if it is missing in any, and `normalize()` zero-fills it. The valid-pixel mask is not changed, so every source
combination is scored on identical pixels.

## Layout

| File | Contents |
|---|---|
| `cli.py` | shared options and modes |
| `suites/<name>.py` | what each experiment runs |
| `suites/__init__.py` | the registry: options, confirmation rule, resources |
| `runs.py` | run rows, confirmed configs, commands, manifests |
| `selection.py`, `confirm.py` | ranking W&B sweeps and confirming winners |
| `aggregate.py` | confirmation reports from W&B; writes `confirmed_configs.json` |
| `evaluate.py` | holdout and validation results from checkpoints |
| `slurm.py` | all SLURM submission |
| `run_fg.sh` | the one `sbatch` script (launcher and worker) |
| `defaults.py` | constants shared by several modules |

**New suite:** add `suites/foo.py` with `build(args) -> list[dict]` (use `_base` or `single_run`), then one `Suite(...)`
entry in the registry. Planning, seeds, manifests, submission and reports then work. For confirmation also set
`is_confirm`, `confirm_rows` and `follow_up`, or use `_family_suite` and add a family to `confirm.py`.
