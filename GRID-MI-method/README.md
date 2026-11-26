# GRID-MI

Source code for global-label-guided active fine-tuning on motor imagery (MI)
EEG data. The package includes public-data preprocessing, frozen-feature
extraction, GRID-MI, nine comparison methods, and downstream fine-tuning of
MIRepNet and CBraMod. Only the labeled candidate pool `D_train` enters selection;
the held-out test set `D_test` is reserved for final-epoch evaluation.

**Release status:** this is a reviewed source candidate, not a certified
reproduction of the manuscript tables. The protocol discrepancies and remaining
release requirements below must be resolved before making that claim.
No datasets, weights, extracted features, selected indices, results, logs,
manuscript files, or previous Git history are included.

## Installation and pretrained models

The source uses Python 3.9+ syntax. Choose a Python version supported by the
versions of MOABB, MNE and PyTorch you install. Install the appropriate
CUDA-enabled PyTorch build, then install the direct dependencies:

```sh
python -m pip install -r requirements.txt
```

`requirements.txt` is **not an experiment lockfile**. The original full training
environment has not been recovered. Record the actual Python, CUDA, driver and
package versions used for reproduction; do not treat an arbitrary fresh package
installation as the original experiment environment.

Download the original checkpoint from its upstream model page and save it under
the local name below. Converted checkpoints may use different parameter names.

| Backbone | Upstream source | Original checkpoint | Local destination |
| --- | --- | --- | --- |
| CBraMod | [Code](https://github.com/wjq-learning/CBraMod) | [pretrained_weights.pth](https://huggingface.co/weighting666/CBraMod/blob/main/pretrained_weights.pth) | `checkpoints/cbramod.pth` |
| MIRepNet | [Code](https://github.com/staraink/MIRepNet) | [MIRepNet.pth](https://huggingface.co/starself/MIRepNet/blob/main/MIRepNet.pth) | `checkpoints/mirepnet.pth` |

The reference file fingerprints were checked against both the upstream file
pages and the working-project checkpoints:

```text
cbramod  0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178
mirepnet 432288958007e344a5a84a9ffe9d0e5e5c0cb616aef86c85522375a3f4da9aaf
```

Check selection dependencies on CPU, or check the extraction environment and
checkpoint before starting a GPU run:

```sh
python check_environment.py --stage select --device cpu
python check_environment.py --stage features --model cbramod --device cuda:0 --check-checkpoint
python check_environment.py --stage features --model mirepnet --device cuda:0 --check-checkpoint
```

The check imports stage dependencies, reports their versions, tests PyTorch/NumPy
conversion and device allocation, and optionally verifies the checkpoint hash. It does not download
data, train models, or validate dataset ordering. It returns a nonzero exit code
when a requested check fails. GPU extraction and fine-tuning require CUDA.

## Running the pipeline

Run commands from this directory. Preview the complete command chain first:

```sh
python run_pipeline.py --model cbramod --mode both --methods all --dry-run
```

Retrieve public recordings once, then run the remaining stages separately:

```sh
python run_pipeline.py --stage prepare
python run_pipeline.py --stage features --model cbramod --mode both
python run_pipeline.py --stage select --model cbramod --mode both --methods all
python run_pipeline.py --stage train --model cbramod --mode both --methods all
```

The full sequence is also available for either backbone:

```sh
python run_pipeline.py --model mirepnet --mode both --methods all --device 0 --num-exp 10
```

For a smaller first run, add `--datasets BNCI2014_004 --num-exp 1`. This still
evaluates all nine subjects of that dataset. Seeds start at 666; use the same
`--num-exp`, model, datasets and modes across stages. Selection can run on CPU
with `--selection-device cpu`. An explicit CUDA request must be available;
`auto` permits a CPU fallback. Re-running extraction/selection overwrites the
same runtime files, so use a separate runtime root for a changed experiment.

### Paths

Default paths are rooted at this source directory. Environment variables can
point to existing external data and checkpoints without editing the source:

| Variable | Default |
| --- | --- |
| `GRID_MI_RUNTIME_ROOT` | `./work` |
| `GRID_MI_DATA_ROOT` | `<runtime>/datasets` |
| `GRID_MI_CBRAMOD_WEIGHTS` | `./checkpoints/cbramod.pth` |
| `GRID_MI_MIREPNET_WEIGHTS` | `./checkpoints/mirepnet.pth` |

Raw prepared data use `<data_root>/<dataset>/X.npy`, `labels.npy`, and the
retrieval metadata `meta.csv`. Features use
`<runtime>/features/<backbone>/<mode>/<dataset>/`; indices use
`<runtime>/indices/<backbone>/<method>/<mode>/<dataset>/`. Generated training
results and logs stay under `<runtime>/results/` and `<runtime>/logs/`.
MOABB may maintain an additional raw-data cache outside these directories.

Each feature array is `(N, d + 1)`: the first `d` columns are frozen features,
and the last column contains integer class labels. All values must be finite.
Rows must retain the candidate-trial order used by fine-tuning. Index readers
validate budget, uniqueness and row bounds; they cannot detect an arbitrary
reordering of otherwise valid feature rows.

## Evaluation protocol and methods

- Supported tasks: `BNCI2014_001`, `BNCI2014_001-4`, `BNCI2014_004`,
  `BNCI2015_001`. The first two share the same four-class source recordings.
- Within-subject: circular chronological 80/20 split; Euclidean alignment (EA)
  is fitted on the complete training split and reused for both partitions.
- Cross-subject: leave-one-subject-out evaluation. MIRepNet fine-tuning fits
  source EA on the selected subset `S`, preserving the original implementation;
  frozen-feature extraction fits source EA on the complete candidate pool.
  The held-out target subject uses a separate unlabeled EA fit.
- Budgets: 5%, 10%, 30% within-subject; 1%, 2%, 5%, 10%, 30% cross-subject.
  Random also runs the 100% full-data reference.
- GRID-MI uses all training-pool labels, a global-label reference model,
  a dynamic model, representativeness, informativeness, diversity, and
  class-proportional quotas. Its internal selection seed is fixed at zero;
  experiment seeds identify the split/run. Requested budgets are nested prefixes.
- Fine-tuning runs 50 epochs by default and evaluates the final model. Test
  labels do not select the subset or training epoch.

| Paper name | `--methods` identifier | Implementation |
| --- | --- | --- |
| GRID-MI | `grid_mi` | `select_grid_mi.py` |
| Random | `random` | Uniform sampling inside fine-tuning |
| Margin | `margin` | `baselines/feature_baselines.py` |
| Core-Set | `core_set` | `baselines/feature_baselines.py` |
| Learning Loss | `learning_loss` | `baselines/feature_baselines.py` |
| BADGE | `badge` | `baselines/feature_baselines.py` |
| TA-VAAL | `ta_vaal` | `baselines/feature_baselines.py` |
| ALFA-Mix | `alfa_mix` | `baselines/feature_baselines.py` |
| ActiveFT | `activeft` | `baselines/activeft.py` |
| BiLAF | `bilaf` | Feature-level code plus ActiveFT core selection |

Use `--methods baselines` for the nine comparisons, `--methods all` for all ten,
or a list such as `--methods grid_mi margin activeft`. These are the working
project's frozen-EEG-feature adaptations, not official implementations of all
comparison papers. Class-wise initial anchors use known training-pool labels.
Feature-level baselines standardize the candidate pool; ActiveFT uses
L2-normalized features. Baseline budgets are selected separately and need not
be nested. The downstream protocol is shared across methods.

## Source organization

```text
prepare_data.py             public-data retrieval entry point
run_pipeline.py             shared stages, tasks, seeds and methods
check_environment.py       dependency, device and checkpoint preflight
paths.py                   portable runtime paths
feature_io.py              common feature-array validation
selection_io.py            canonical index names and index validation
select_grid_mi.py           GRID-MI selector
select_baselines.py         baseline batch runner
random_utils.py            random-state helper
data/                      retrieval, task construction, splits, EA, channel template
models/                    mirepnet.py, cbramod.py, cbramod_classifier.py
features/                  frozen-feature extraction for both backbones
training/                  fine-tuning entry points and mirepnet_trainer.py
baselines/                 feature-level selectors and distance helpers
licenses/                  preserved upstream license texts
```

Source modules use one directory level per responsibility; there is no nested
package wrapper. `cbramod_classifier.py` shares the same head implementation
across all four tasks and sets its input size from the recorded channel count.
The root entry points orchestrate stages; `features/` and `training/` contain
the backbone-specific implementations. Small root helpers define shared paths,
feature/index contracts and random state, without an extra utilities package.
`data/mirepnet_preprocessing.py` holds EA and channel interpolation shared by
extraction and training, so feature extraction does not import the trainer.
`training/finetune_mirepnet.py` schedules runs; `training/mirepnet_trainer.py`
implements subset loading, training and evaluation. Similar EA and seed helpers
with different original numerical or device behavior remain separate.

For a code walkthrough, start with `run_pipeline.py`, then read
`data/mi_dataset.py` and `data/evaluation_protocols.py`, the chosen extractor,
`select_grid_mi.py`, and the corresponding fine-tuning module. GRID-MI comments
link representativeness, informativeness, diversity and class-proportional
selection to the manuscript equations. Model docstrings specify tensor shapes;
extraction and training comments document row order, EA fitting scopes and metrics.

Modules/functions use snake_case; classes use PascalCase. CLI method IDs,
module imports, script paths, feature roots and index filenames use the same
canonical names. Model layer attribute names are retained for checkpoint
compatibility. Indices from an older naming scheme must be regenerated.

## Corrections and outstanding replication questions

**Original source EA retained:** cross-subject MIRepNet fine-tuning selects `S`
before fitting source EA on that subset. This preserves the original experiment
code, including its different EA fitting populations for frozen-feature
extraction and fine-tuning. Within-subject EA still uses the complete training
split and is reused for the held-out test partition.

**Trial-count discrepancy:** the inherited BNCI2014004 preprocessing takes the
first 120 trials per subject, totaling **1,080**, while manuscript Table I lists
**1,400**. Within-subject partitions therefore contain 96/24 trials. The source
indexing was preserved; no additional trials were guessed. MOABB version and
row/session-order assumptions still require real-data validation.

**Metric discrepancy:** MIRepNet reports ordinary accuracy on a 0–100 scale;
CBraMod's `Acc` columns contain balanced accuracy on a 0–1 scale. Multiplying
by 100 does not make these metrics equivalent when test class counts differ.
The manuscript describes accuracy; reconcile the metric used in its tables.

Additional fixes cover singleton evaluation batches, disabled schedulers,
optional classifier dimensions and attention masks, incomplete encoder weights,
feature validation, index filename formatting, and explicit missing metadata.
Unused training branches, options and wildcard imports were removed.

## What has been verified

- Static source/import checks, renamed references, README commands, and full
  command-chain argument matching for both backbones and evaluation modes.
- Synthetic two-/four-class selection equivalence before/after cleanup for
  GRID-MI and all eight index-producing baselines, with reduced baseline
  optimization iterations. Index writer/reader contracts and invalid-input
  rejection were checked separately.
- Direct comparisons against the original working-project source also produced
  identical ordered selections, pretrained CPU model outputs, and synthetic
  preprocessing/split outputs in the tested cases. Two-epoch tests with a small
  substitute classifier matched both training loops when given identical inputs.
  Synthetic within-/cross-subject MIRepNet protocol tests also matched the
  original aligned training inputs after restoring the original source EA.
  These checks do not establish end-to-end equivalence; CLI defaults and
  error-handling behavior changed.
- Actual official checkpoint loading and finite CPU forward outputs for
  MIRepNet with two/four classes, and CBraMod with 3/13/22 channels and all four
  classifier heads. Both local checkpoint hashes match upstream releases.
- Consolidating the three CBraMod task-head modules preserved parameter names,
  loaded tensors and CPU outputs for all four MI tasks and all four head types.
  Documentation edits in the other modules preserved their executable syntax trees.
- Separating MIRepNet preprocessing from its trainer preserved the moved function
  bodies and the original EA and seed behavior. Direct original-source comparisons
  passed again after the move, including both synthetic training loops.
- Temporal split coverage/order, original EA fitting scopes, no-scheduler training and
  singleton evaluation were checked with synthetic data. The EA protocol test
  uses a small substitute classifier; it is not an accuracy experiment.

Validation used Python 3.9, PyTorch 1.12.1, NumPy 1.26.4 and an isolated einops
0.8.1 installation. This is a partial validation environment, not a tested full
reproduction environment. MOABB retrieval, real-data preprocessing, full CUDA
fine-tuning and manuscript-table reproduction remain unverified. Review tests
and their generated files are outside this source-only publication directory.

## Attribution, licensing and anonymous submission

See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) and `licenses/` for
CBraMod, MIRepNet and ActiveFT sources, licenses and local modifications.
Third-party attribution must remain intact. Model weights and datasets have
their own terms and are not redistributed here.

Before final public release, resolve the protocol questions above, capture a
validated complete environment, review provenance of inherited baseline helpers,
and choose a license for the original GRID-MI code. No repository-wide license
has been invented on the rights holder's behalf. Source privacy checks do not
anonymize a GitHub account, commit author, issue history or external artifact.
