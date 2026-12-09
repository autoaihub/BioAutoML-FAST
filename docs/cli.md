# Command-line guide

Start with the [protein classification example](../README.md#train-a-model-from-the-command-line) for a complete training run. Run commands from the repository root.

## Install the environment

Clone the repository and download MathFeature automatically:

```sh
git clone --recurse-submodules https://github.com/autoaihub/BioAutoML-FAST.git
cd BioAutoML-FAST
```

`--recurse-submodules` initializes and downloads MathFeature; no separate
`git submodule` commands are needed for a fresh clone.

### Locked environment with Pixi (Linux)

Install **Pixi 0.81–0.83**, as allowed by `pixi.toml`, following the
[official installation instructions](https://pixi.prefix.dev/latest/installation/).
The Docker build remains pinned to Pixi 0.81.0.

This installs the locked native tools, including MMseqs2, and Python dependencies:

```sh
pixi install --locked
pixi run sync
pixi run uv run --locked --no-dev python engineering.py --help
```

Prefix the CLI commands below with `pixi run uv run --locked --no-dev` to use
this environment. The current Pixi lock targets Linux x86-64.

### Python environment with uv

If native tools are already installed, [install uv](https://docs.astral.sh/uv/getting-started/installation/)
and use it directly:

```sh
uv sync --locked
source .venv/bin/activate
python engineering.py --help
```

On Windows, activate with `.venv\Scripts\activate`. The uv environment does not
install native tools; homology-aware CV requires MMseqs2 on `PATH`.
Use `deactivate` to leave the environment.

## Sequence and tabular workflows

For FASTA files, `engineering.py` extracts and selects descriptors, then calls `generation.py` to fit the learner. Descriptor selection uses five-fold cross-validation with MCC for classification or RMSE for regression. For tabular data, run `generation.py` directly with a numeric feature matrix and the companion label and identifier CSVs. Run either script with `--help` for its arguments.

![Manuscript Figure 1. Descriptor selection and learner tuning for the Dataset 2 anticancer peptide benchmark.](../manuscript/figures/fig1.png)

The curves show the best five-fold training MCC reached at each trial. The scores below them report ten-fold post-selection cross-validation and performance on the supplied test set. [Reproduce Figure 1 from its trial records](benchmarks.md#reproduce-the-experiments).

### Nucleotide classification example

Dataset 56 contains *E. coli* K12 RNA sequences from three classes: rRNA, sRNA,
and tRNA. Use the included training and test FASTAs:

```sh
python engineering.py \
  -fasta_train App/datasets/dataset56_bonidia_dnarna_0/train/rRNA.fasta App/datasets/dataset56_bonidia_dnarna_0/train/sRNA.fasta App/datasets/dataset56_bonidia_dnarna_0/train/tRNA.fasta \
  -fasta_label_train rRNA sRNA tRNA \
  -fasta_test App/datasets/dataset56_bonidia_dnarna_0/test/rRNA.fasta App/datasets/dataset56_bonidia_dnarna_0/test/sRNA.fasta App/datasets/dataset56_bonidia_dnarna_0/test/tRNA.fasta \
  -fasta_label_test rRNA sRNA tRNA \
  -dtype DNA/RNA \
  -task 0 \
  -n_cpu 4 \
  -output results/dataset56
```

## Training and evaluation

### CPU use

Set `--n_cpu` to limit descriptor workers and learner threads; `-1` uses the
available CPU allocation. Test-set extraction uses only the selected descriptors.

### Training controls

Both training scripts accept these options:

| Option | Description | Default |
|---|---|---|
| `--seed` | Seed for learners and shuffled CV folds. | `63` |
| `--search_seed` | Optuna sampler seed. | Same as `--seed` |
| `--search_jobs` | Concurrent Optuna trials; keep at `1` for repeatable trial ordering. | `1` |
| `--pruning` / `--no-pruning` | Enable or disable fold-score pruning in descriptor selection and hyperparameter tuning. | On |
| `--homology_aware` | Automatic MMseqs2 sequence grouping for CV and train–test similarity auditing. Start from FASTA inputs with `engineering.py`; `generation.py` reuses its assignments. | Off |
| `--homology_identity` | Minimum identity in percent (1–100); requires `--homology_aware`. | 90 |
| `--homology_coverage` | Minimum alignment coverage of **each** sequence in percent (1–100); requires `--homology_aware`. | 80 |
| `--filter_test_overlap` | Also evaluate test sequences without detected training matches; requires homology-aware training and a labelled FASTA test set. | Off |

The web training form provides the same **Trial pruning** checkbox, checked by
default. Turning it off can increase training time. Search patience, trial caps,
time limits, and rejection of invalid configurations remain unchanged. With
tuning disabled, pruning still applies to descriptor selection; it does not
affect prediction with a saved model. The choice is recorded in run settings and
optimization reports.

### Regression reporting

Regression reports include MAE, MSE, RMSE, predictive R², and Pearson r.
Both search stages optimize RMSE. Pearson measures association, not absolute
accuracy; correlation squared is not predictive R². Undefined correlations are
reported as missing rather than replaced with a score.

Classification probabilities are model estimates, not guaranteed confidence levels.

### Optional homology-aware cross-validation and overlap audit

For an additional similarity-filtered test evaluation, add `--filter_test_overlap`
to the `engineering.py --homology_aware` command with a labelled test set. The web
app exposes the same option when homology-aware CV and **Test set** are selected.
It uses the selected identity/coverage thresholds, excluding exact duplicates and
detected similar training matches from the additional evaluation only. Training,
original test files, full predictions and full-test metrics are unchanged.
Prediction-only inputs and loaded models do not support this training option.

Additional outputs are `results/metrics/filtered_test_metrics.csv`,
`results/predictions/filtered_test_predictions.csv`, and
`reports/homology/test_filter_membership.csv`. The Jobs page shows retained counts
and filtered metrics. Both the CLI and web app write one retained FASTA per input to
`results/filtered_test_fastas/`, preserving original headers and record order. A file is empty if every sequence from that input was excluded. The **Current Configuration** box previews tuning, pruning, the CV strategy, and applicable overlap settings before submission.

In **Jobs**, **Download results (.zip)** bundles saved metrics, predictions, reports, figures, timing, and filtered FASTAs. The trained model and extracted feature matrices have separate downloads.

Undefined metrics are marked unavailable rather than replaced
with full-test scores. No detected matches does not establish absence of homology.

Add these options to an `engineering.py` training command:

```sh
--homology_aware --homology_identity 90 --homology_coverage 80
```

MMseqs2 groups training sequences before CV. The defaults are **90% identity and
80% coverage of each sequence**, for both proteins and nucleotides. Supply
percentages from 1 to 100 (`90`, not `0.9`); threshold options require
`--homology_aware`. Choose thresholds before inspecting test performance.

Both search stages and the ten-fold report respect the training groups.
Classification uses stratified grouped folds. If valid grouped folds cannot be
formed, training stops instead of silently reverting to ordinary CV.
`generation.py` reuses assignments prepared by `engineering.py`; this option
requires sequence inputs, not an arbitrary feature matrix.

With test FASTAs, an exact train–test overlap audit runs even when homology-aware
CV is off. Enabling it adds a similarity audit. Reports and matches are saved in
`reports/homology/`. Auditing does not remove sequences or change the test set.

These thresholds detect close-sequence redundancy, not all homology. Grouped CV
does not eliminate model-selection optimism or overlap in the preserved test set.
Ten-fold results remain **post-selection optimization CV**, not nested evaluation.

### Repeatability

Keep inputs, row order, dependencies, CPU allocation, seeds and budgets fixed.
Use `--search_jobs 1` for repeatable trial ordering. Different search seeds measure
search variability, not same-seed repeatability; identical results across hardware
or package versions are not guaranteed. Preserve the MathFeature revision and
Docker image used for a run: rebuilding can retrieve newer upstream code.

## Output files

Use a fresh `--output` directory for each CLI execution. The main files are:

| Path | Contents |
|---|---|
| `model/trained_model.sav` | Saved model |
| `results/metrics/` | Optimization-CV and test metrics |
| `results/predictions/` | Predictions with original sequence names |
| `results/descriptors/` | Selected descriptors, feature matrices and importance |
| `reports/optimization/` | Trial histories, settings and stopping reasons |
| `reports/homology/` | Sequence grouping and overlap audits |
| `reports/sequence_names/` | Original headers and unique internal-ID mappings |
| `reports/performance_summary.csv` | Extraction, optimization and total time; peak memory |
| `run.json`, `timings.csv` | Run status, inputs, settings, versions and phase timings |
| `work/features/` | Intermediate extracted features |

CLI summaries show minutes; CSV timings use seconds and memory uses bytes.
Peak memory is sampled process-tree RSS, so shared pages may be counted more
than once. Optimization time excludes final fitting and reporting CV. Failed or
interrupted runs are not completed results.

Duplicate FASTA names are allowed: unique internal IDs preserve row alignment,
while prediction exports retain original names. Regression targets encoded after
`|` in FASTA headers are preserved.

## Repository overlap reports

For each FASTA submission, **Jobs → Performance Metrics → Sequence overlap** reports how many submitted sequences exactly match the selected model’s training sequences. Matching uses the entire forward sequence, ignores letter case, and treats U and T as equivalent for nucleotide inputs. All sequences receive predictions. The results ZIP includes the matching record IDs in `reports/homology/overlap_matches.csv`. If the training FASTAs are unavailable, the app reports that the check could not be performed.

## Predict with a saved model

CLI training saves an unsigned model in `model/trained_model.sav`. To use your own
model with `generation.py`, supply `--path_model` and `--trust_unsigned_model`,
along with the test feature inputs. Saved-model prediction does not rerun tuning.

After running the [Dataset 2 example](../README.md#train-a-model-from-the-command-line), reuse its model and extracted
test features without retraining:

```sh
python generation.py \
  --path_model results/dataset2/model/trained_model.sav --trust_unsigned_model \
  --task 0 \
  --test results/dataset2/results/descriptors/best_test.csv \
  --test_nameseq results/dataset2/work/features/fnameseqtest.csv \
  --test_label results/dataset2/work/features/flabeltest.csv \
  --n_cpu 4 --output predictions/dataset2
```

Predictions are saved to `predictions/dataset2/results/predictions/test_predictions.csv`.
The saved-model command accepts feature CSVs, not raw FASTA files; their columns
must match the trained model.

For Python integrations:

```python
from bioautoml.model_artifacts import load_model

model = load_model("results/dataset2/model/trained_model.sav", trust_unsigned=True)
```

**Load unsigned models only if you trust their source: deserialization can execute
code.** Use the provided loader rather than `joblib.load()`. Current-format bundles
and compatible dependency versions are required. The web platform accepts only
models signed by an approved deployment; CLI-created models cannot be uploaded
as trusted web models.
