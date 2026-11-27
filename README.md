![Python](https://img.shields.io/badge/python-v3.11-blue)
![Dependencies](https://img.shields.io/badge/dependencies-up%20to%20date-brightgreen.svg)
![Contributions welcome](https://img.shields.io/badge/contributions-welcome-orange.svg)
![Status](https://img.shields.io/badge/status-up-brightgreen)

<h1 align="center">
  <img src="https://raw.githubusercontent.com/autoaihub/BioAutoML-FAST/refs/heads/main/App/imgs/logo.png" alt="BioAutoML-FAST" width="400">
</h1>

<h4 align="center">BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models</h4>

<p align="center">
  <a href="https://github.com/autoaihub/BioAutoML-FAST/">Home</a> •
  <a href="https://bioautoml.icmc.usp.br/">Web Platform</a> •
  <a href="#installing-dependencies-and-package">Installing</a> •
  <a href="#how-to-use">CLI Usage</a> •
  <a href="#manuscript-resources">Manuscript resources</a> •
  <a href="#trained-models">Trained Models</a> •
  <a href="#web-application">Local Web App</a> •
  <a href="#citation">Citation</a>
</p>

Use this repository to train models, make predictions, or deploy the web app.
For browser-based use, visit the [hosted platform](https://bioautoml.icmc.usp.br/)
without installing anything locally.

## Awards

⭐ 2025 Google PhD Fellowship in Health Research awarded to support outstanding and innovative research in computer science and related fields, providing total funding of USD 30.000 over two years — [[Link](https://research.google/programs-and-events/phd-fellowship/recipients/?filtertab=2025)]

⭐ ISME Scholar Mobility Fund awarded with funding of € 2.300 for a research period in July 2026 at the Helmholtz Centre for Environmental Research (UFZ) in Leipzig, Germany

⭐ IRCAI Global Top 100 — Outstanding (2025 edition). Team recognition for BioAutoML from the International Research Centre on Artificial Intelligence (IRCAI), under the auspices of UNESCO. Recognises accessible machine learning for life sciences supporting UN Sustainable Development Goals 3 (health) and 10 (reduced inequalities). [Official recognition](https://ircai.org/top100/entry/bioautoml-democratizing-machine-learning-in-life-sciences/).

⭐ BioAutoML was selected by Prototypes for Humanity as one of the top 100 projects from nearly 3,000 applications submitted by graduates from over 100 countries. The project received funding for participation and was presented at the international festival in Dubai. More information is available at: [BioAutoML on the event website](https://www.prototypesforhumanity.com/prototypes/bioautoml).

## Abstract

BioAutoML-FAST automates classification and regression from nucleotide sequences, amino acid sequences, and tabular data. Researchers can train a predictor through the web app or CLI, or reuse one of 64 trained models from 57 classification and seven regression benchmarks.

On the 38 datasets with comparable published test scores, we compared five-run means using Matthews correlation coefficient (MCC) for classification and predictive R² for regression. BioAutoML-FAST scored higher on 11 datasets and lower on 27, with no ties. Twelve of the 27 lower scores were within 0.05 of the published value. Overall, 23 of 38 scores (61%) were higher or at most 0.05 lower. Against UniDL4BioPep, a predictor using ESM-2 embeddings, test MCC was higher on four of 14 peptide datasets and at most 0.05 lower on six more. Exact or high-similarity training matches occurred in 41 of the 49 supplied test sets, limiting what these comparisons establish about prediction on dissimilar sequences.

In a 15-dataset ablation, descriptor selection reduced the number of features by 43.2% on average. With learner tuning in both cases, selected descriptors yielded higher mean test scores than the full descriptor set on 11 datasets. Across all 64 datasets, fold-level pruning reduced the combined time for descriptor selection and learner tuning by 41.4% on average.

<h1 align="center">
  <img src="https://raw.githubusercontent.com/autoaihub/BioAutoML-FAST/refs/heads/main/App/imgs/overview.png" alt="Overview" width="600">
</h1>

## Key Features

- **Alignment-free** machine learning for nucleotide and amino acid sequences
- **Automated feature engineering** — Optuna evaluates combinations of 20 nucleotide or 23 amino acid descriptors using a fixed LightGBM learner
- **Automated model training and hyperparameter optimization** — Optuna tunes Random Forest, XGBoost, or LightGBM for classification and LightGBM configurations for regression
- **Classification and regression** — binary, multiclass, and quantitative prediction tasks
- **Structured data support** — `generation.py` can be used directly with pre-computed feature matrices (CSV), without FASTA input
- **Pre-trained model repository** — 64 models spanning genomics, transcriptomics, and proteomics, browsable on the web platform
- **Reusable models** — trained models can be saved and re-applied to new sequences for prediction
- **Web platform** — hosted at [bioautoml.icmc.usp.br](https://bioautoml.icmc.usp.br/), no login required; can also be self-hosted

## Authors

* Breno L. S. de Almeida, Robson P. Bonidia, Martin Bole, Anderson P. Avila-Santos, Peter F. Stadler, Ulisses Rocha, André C. P. L. F. de Carvalho

* **Correspondence:** brenoslivio@usp.br, bonidia@utfpr.edu.br or ulisses.rocha@ufz.de

## Publication

Silva de Almeida, B. L., Bonidia, R., Bole, M., Avila-Santos, A., Stadler, P. F., Nunes da Rocha, U., & de Carvalho, A. C. L. F. (2026). BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models. bioRxiv, 2026-04. [DOI](https://doi.org/10.64898/2026.04.18.719383)

## Installing dependencies and package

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

## How to use

BioAutoML-FAST uses a two-stage pipeline. For sequence inputs, `engineering.py` extracts and selects descriptors in Stage 1, then invokes `generation.py` for model training and tuning in Stage 2.

Run commands from the repository root in the installed environment.
Use `python engineering.py --help` or `python generation.py --help` for all options.

<h1 align="center">
  <img src="https://raw.githubusercontent.com/autoaihub/BioAutoML-FAST/refs/heads/main/App/imgs/modules.png" alt="Modules" width="600">
</h1>

### `engineering.py` 

Stage 1 evaluates descriptor combinations from the input FASTA files by five-fold cross-validation, maximizing MCC for classification or minimizing root mean squared error (RMSE) for regression.

| Option | Description | Default |
|---|---|---|
| `-fasta_train`, `--fasta_train` | One or more training FASTA files. | Required |
| `-fasta_label_train`, `--fasta_label_train` | Labels associated with each training FASTA file. The order must match `-fasta_train`. | Required |
| `-fasta_test`, `--fasta_test` | One or more testing FASTA files. | Optional |
| `-fasta_label_test`, `--fasta_label_test` | Labels associated with each testing FASTA file. The order must match `-fasta_test`. | Optional |
| `-dtype`, `--dtype` | Type of input data. Supported values: `DNA/RNA` or `Protein`. | `DNA/RNA` |
| `-task`, `--task` | Machine learning task. Use `0` for classification and `1` for regression. | `0` |
| `-estimations`, `--estimations` | Number of estimations used during automated feature engineering. | `200` |
| `-patience`, `--patience` | Number of trials without improvement before early stopping. | `80` |
| `-tuning`, `--tuning` | Number of trials used for hyperparameter optimization in `generation.py`. | `150` |
| `-difference`, `--difference` | Minimum improvement required before early stopping. | `0.001` |
| `-n_cpu`, `--n_cpu` | Number of CPU cores to use. Use `-1` to use all available cores. | `-1` |
| `-output`, `--output` | Output directory where results will be saved. | Required |

#### Example: DNA/RNA (nucleotide) classification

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

#### Example: Protein (amino acid) classification

Dataset 2 contains anticancer peptides (positive) and negative examples:

```sh
python engineering.py \
  -fasta_train App/datasets/dataset2_yu_protein_0/train/negative.fasta App/datasets/dataset2_yu_protein_0/train/positive.fasta \
  -fasta_label_train negative positive \
  -fasta_test App/datasets/dataset2_yu_protein_0/test/negative.fasta App/datasets/dataset2_yu_protein_0/test/positive.fasta \
  -fasta_label_test negative positive \
  -dtype Protein \
  -task 0 \
  -n_cpu 4 \
  -output results/dataset2
```

### `generation.py`

Stage 2 trains and tunes the learner using the selected descriptors. The final model configuration is evaluated by ten-fold post-selection cross-validation and, when supplied, on a labeled test set.

> **Structured data:** `generation.py` can also be used as a standalone script with any pre-computed feature matrix in CSV format — no FASTA input or feature extraction required. This makes it suitable for general tabular ML tasks beyond biological sequences.

| Option | Description | Default |
|---|---|---|
| `-path_model`, `--path_model` | Path to a previously trained model to be reused for prediction or evaluation. | `''` |
| `-task`, `--task` | Machine learning task. Use `0` for classification and `1` for regression. | `0` |
| `-tuning`, `--tuning` | Number of hyperparameter optimization trials. | `150` |
| `-train`, `--train` | Training feature matrix in CSV format. | Required |
| `-train_label`, `--train_label` | Training labels in CSV format. | Required |
| `-train_nameseq`, `--train_nameseq` | CSV file containing sequence names/identifiers for the training set. | Required |
| `-test`, `--test` | Test feature matrix in CSV format. | Optional |
| `-test_label`, `--test_label` | Test labels in CSV format. | Optional |
| `-test_nameseq`, `--test_nameseq` | CSV file containing sequence names/identifiers for the test set. | Optional |
| `-n_cpu`, `--n_cpu` | Number of CPU cores to use. Use `-1` to use all available cores. | `-1` |
| `-output`, `--output` | Output directory where models and results will be saved. | Required |

### Repeatable training

#### CPU use

Set `--n_cpu` to limit descriptor workers and learner threads; `-1` uses the
available CPU allocation. Test-set extraction uses only the selected descriptors.

#### Training controls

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

#### Regression reporting

Regression reports include MAE, MSE, RMSE, predictive R², and Pearson r.
Both search stages optimize RMSE. Pearson measures association, not absolute
accuracy; correlation squared is not predictive R². Undefined correlations are
reported as missing rather than replaced with a score.

Classification probabilities are model estimates, not guaranteed confidence levels.

#### Optional homology-aware cross-validation and overlap audit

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

#### Repeatability

Keep inputs, row order, dependencies, CPU allocation, seeds and budgets fixed.
Use `--search_jobs 1` for repeatable trial ordering. Different search seeds measure
search variability, not same-seed repeatability; identical results across hardware
or package versions are not guaranteed. Preserve the MathFeature revision and
Docker image used for a run: rebuilding can retrieve newer upstream code.

### Manuscript resources

To inspect the five completed benchmark runs, download the [benchmark archives on Zenodo](https://zenodo.org/records/24122683). Run 1 includes the files used to build the model repository. Runs 2–5 can be downloaded separately.

To regenerate Figure 1 from its trial records, run this command from the **current checkout** after installing the dependencies.

```sh
pixi run uv run --locked --no-dev python manuscript/figures/generate_figure1.py --output fig1.pdf
```

To rerun the experiments, use a separate checkout of the revision that contains the benchmark scripts and Pixi tasks. Run the following commands from the current repository root.

```sh
git clone --no-checkout https://github.com/autoaihub/BioAutoML-FAST.git ../BioAutoML-FAST-benchmarks
cd ../BioAutoML-FAST-benchmarks
git checkout --detach e3fef7aa57faf3e11d6143a7ced3ef640d3ef1c6
git submodule update --init --recursive
pixi install --locked
pixi run sync
```

Run the following Pixi tasks from the benchmark checkout.

- `pixi run benchmark` runs all 64 datasets with pruning enabled. The reported scores are means over five search seeds (6301–6305), with the fold and learner seed fixed at 63.
- `pixi run ablation --n_cpu 32` compares six configurations on 15 datasets across three paired seeds (Supplementary Table S10).
- `pixi run benchmark-pruning-off` runs all 64 datasets with pruning disabled for seed 6301. Pair these timings with Run 1 from `benchmark` for Supplementary Table S12. The reported 41.4% is the mean per-dataset reduction in combined Stage 1 and Stage 2 wall time. The separate `pixi run pruning` task covers three datasets and three seeds.

The pinned [benchmark instructions](https://github.com/autoaihub/BioAutoML-FAST/tree/e3fef7aa57faf3e11d6143a7ced3ef640d3ef1c6#reproducing-the-manuscript-experiments) also cover learner selection, trial budgets, and sequence overlap.

### Output files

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

## Trained Models

Browse the model repository at [bioautoml.icmc.usp.br](https://bioautoml.icmc.usp.br/).
For each FASTA submission, **Jobs → Performance Metrics → Sequence overlap** reports how many submitted sequences exactly match the selected model’s training sequences. Matching uses the entire forward sequence, ignores letter case, and treats U and T as equivalent for nucleotide inputs. All sequences receive predictions. The results ZIP includes the matching record IDs in `reports/homology/overlap_matches.csv`. If the training FASTAs are unavailable, the app reports that the check could not be performed.

Models are also available for offline use on
[Zenodo](https://doi.org/10.5281/zenodo.20349210) using the all-versions DOI.

CLI training saves an unsigned model in `model/trained_model.sav`. To use your own
model with `generation.py`, supply `--path_model` and `--trust_unsigned_model`,
along with the test feature inputs. Saved-model prediction does not rerun tuning.

### Predict with a saved model

After running the dataset 2 example above, reuse its model and extracted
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

## Web Application

Use the hosted application at **[bioautoml.icmc.usp.br](https://bioautoml.icmc.usp.br/)**
for browser-based training, prediction and model exploration. No local installation
or login is required.

### Optional local Docker deployment

On Linux (amd64), with Docker running, Docker access without `sudo`, and `curl`
installed, deploy without cloning the repository:

```sh
curl -fsSLO https://raw.githubusercontent.com/autoaihub/BioAutoML-FAST/main/run-docker.sh &&
bash run-docker.sh
```

On first interactive setup the launcher prompts for optional API keys. Press Enter to skip either service.
When the previous deployment’s web container still exists, the launcher asks `Reuse credentials and settings from the previous deployment? [y/n] (default y):`. Press Enter to reuse its API credentials, mounts, signing configuration, published address and port, and sample-limit setting. This skips the dataset download. Explicit path, address, port, and API-key environment settings take precedence on reuse, including an empty API key to disable a service. Enter `n` to go through setup again. After `--delete`, enter any API keys again on the next setup.
The launcher creates persistent directories under `App/` beside the script.
Datasets and pretrained models are optional; the Model Repository displays a warning
until its data is supplied. You can inspect `run-docker.sh` before executing it.
Later, run `bash run-docker.sh` again from this directory to pull and deploy updates.

From a repository checkout, start a local instance with:

```sh
./run-docker.sh
```

Interactive yes/no prompts accept lowercase `y`, lowercase `n`, or Enter for the displayed default. During setup the launcher asks:

```text
Download and configure model repository now? [y/n] (default n):
```

Enter `y` to download and install the model-repository data automatically,
or press Enter to skip. No flag is needed. Non-interactive launches skip this step.
Choosing `y` downloads `datasets_run1_complete.tar.zst` from Zenodo, verifies
its SHA-256 checksum, and extracts it into `App/datasets` (or `DATASETS_DIR`).
It uses the reviewed version linked from the [all-versions DOI](https://doi.org/10.5281/zenodo.20349210),
with the record and checksum pinned in `deployment/install_datasets.py`.
Allow about **113 GiB free**: the download is 9.44 GiB and extraction is about
100 GiB. The archive is cached under `${XDG_CACHE_HOME:-$HOME/.cache}/bioautoml-fast/datasets`;
set `DATASETS_CACHE_DIR` to change that location. Interrupted downloads resume on
the next launch when you enter `y` again. Installation preserves identical existing files and stops on
conflicting files; use a separate `DATASETS_DIR` in that case. Completed installations
are reused when you enter `y` again.
Download, installation, or signing failure stops deployment before existing containers are stopped.
The installer runs inside the image, so host Python and Zstandard are not required.
Use an image built after this option was added, or use `--build` from this checkout.
After installation, the launcher automatically signs the 64 Run 1 models with your deployment key before starting the app. An offline container checks each model against the release manifest and verifies its contents without loading the estimator. On repeat setup it verifies existing trusted signatures and signs any remaining unsigned release models. The cached Zenodo archive stays unchanged.

The next prompt is `Keep the 5,000-sample limit per set? [y/n] (default y):`. Press Enter on a fresh deployment to keep the limit, or answer **n** to disable it. Training and test/prediction sets each have their own allowance of 5,000 FASTA sequences or CSV data rows across all files. Repository predictions use the same limit. This choice affects only the web sample count. Upload size limits, input validation, and job timeouts still apply.

The launcher saves the choice in `STATE_DIR/sample-limit`. On later deployments Enter keeps the saved choice, and an interactive answer can change it. Non-interactive launches use the saved choice or enable the limit on first setup.

Open `http://localhost:8501`. The script pulls `ghcr.io/autoaihub/bioautoml-fast:latest`
and replaces both containers; running jobs are interrupted. Jobs and database
files remain in local bind-mounted directories. A failed download leaves the
existing containers running. Local source code does not override the published image.
See `./run-docker.sh --help` for options.

Use `IMAGE_NAME=ghcr.io/autoaihub/bioautoml-fast:sha-<full-commit> ./run-docker.sh`
to select a particular build, or specify an image digest for an exact deployment.
With a full repository checkout, build locally using `./run-docker.sh --build`. For local UI development
with source mounts and live reload, use `./run-docker.sh --dev`.

To stop and remove both application containers and the image without rebuilding:

```sh
./run-docker.sh --delete
```

Running container jobs are interrupted. Local jobs, database files, datasets,
and signing keys are preserved. If you used custom `CONTAINER_NAME` or
`IMAGE_NAME` values, supply the same values when deleting the deployment.
For the default local-build image, use `./run-docker.sh --build --delete`.

During fresh interactive setup, the launcher prompts for the Blablador and Mailgun API
keys with hidden input. Press Enter or enter only whitespace to skip a service.
Your answers replace any inherited API-key values, so a blank answer always
means no key. Entered values are not written to a configuration file or shell
history.

For automated launches without a terminal on standard input, no prompts are
shown; export `BLABLADOR_API_KEY` and `MAILGUN_API_KEY` beforehand if needed.

The launcher asks for an optional Ed25519 private-key file. Press Enter to reuse
or create `./.bioautoml/signing.pem` under your **current working directory**.
This is the only file stored in `.bioautoml/` and the only secret to back up.
Existing deployments keep their mounted key directory unless you explicitly
select another key or `MODEL_KEYS_DIR`. Supplied keys are copied into the protected
key directory; existing private keys are never overwritten. Incomplete or
mismatched key sets stop startup before any running containers are replaced.
Key setup runs through Docker. The offline setup container and the training
worker receive the signing key through read-only mounts. The web container
receives the public verification keys.

To use a different directory or restore keys from another machine:

```sh
MODEL_KEYS_DIR=/absolute/private/location/bioautoml-keys ./run-docker.sh
# Non-interactive import into a new directory:
MODEL_SIGNING_KEY=/private/signing.pem MODEL_KEYS_DIR=/private/new-keys ./run-docker.sh
```

To create keys manually from a clone with the project environment installed:

```sh
pixi run keys-create
pixi run keys-delete
```

`keys-create` creates `.bioautoml/signing.pem`, asking for confirmation before
replacing an existing private key. It automatically adds the matching public key
to `deployment/official_public_keys.json`, retaining previous public keys so
previously signed models remain verifiable. Explicit revocations are preserved.
Commit the public-key file and rebuild/publish the
image to distribute the updated trust; restart deployments to use the new key.
Never commit the private key. `keys-delete` confirms before deleting
only `signing.pem`; public keys and existing model trust are unchanged.
Revoke a compromised key explicitly using the public-key file's `revoked` list.
Back up the private key first:
replacement and deletion cannot be undone without a backup.

Normal launcher runs never replace existing keys or edit the bundled public keys. Pass
`MODEL_TRUSTED_KEYS=/path/to/previous/trusted_keys.json` on the first launch to retain
the previous public keys for existing models. Additional trust is persisted in the
automatically managed public verification configuration under
`${XDG_CONFIG_HOME:-$HOME/.config}/bioautoml-fast/verification/<container>/`.
It contains no private key and is mounted read-only. The public key and signer ID
are derived from `signing.pem`; they need no separate files. Custom trust/revocation
settings should also be backed up if you configure them.
The bundled `deployment/official_public_keys.json` and local public keys are merged
for verification on each launch; revocations take precedence. Local keys are **not**
automatically trusted by other deployments or the official server unless their
public keys are distributed there. Creating keys does not sign existing unsigned models.

Back up `signing.pem` securely. `.bioautoml/` is excluded from Git and Docker
builds; private files use owner-only permissions. Never publish private keys.
CLI training does not require signing keys. `App/datasets/references.bib` is included in the repository;
trained model files must be supplied separately for the model repository.
The launcher resolves `App/datasets` and mounts the whole directory read-only
at `/app/App/datasets`. Set `DATASETS_DIR` to use a different repository directory.
Unsigned CLI benchmark artifacts still require trusted signing before web
loading; linking them does not bypass model verification.

## Continuous integration

GitHub Actions checks pull requests and pushes to the default branch by running
`run-docker.sh --build` with isolated containers and temporary data. It checks
Streamlit, Redis, both workers, CLI startup, and the interface in Chromium, then
trains a small example through the normal job queue with tuning enabled.

Before publishing, add the private PEM file as the repository Actions secret
`EXAMPLE_MODEL_SIGNING_KEY` (Settings → Secrets and variables → Actions). It must
match a trusted public key in `deployment/official_public_keys.json`. Only
default-branch pushes receive this secret; pull requests use disposable keys.
CI mounts the private key for signing. The published image contains only public
verification material and the signed example.

The published image includes the signed example results. On startup they are
installed into the persistent jobs directory and registered for the **Example**
button in Jobs. **Home → Use example** loads the same signed Model 22 and its
labeled test FASTAs, including on installations without Zenodo datasets. With the
model repository installed, **Model Repository → Use example** offers matching
prediction FASTAs for Models 2, 55, and 60. The bundled job is exempt from
automatic expiry. CI tests installation on empty storage, prediction, and restart
without a private key.

Successful default-branch pushes publish the same tested image to GitHub Container
Registry as `ghcr.io/autoaihub/bioautoml-fast:latest` and `:sha-<full-commit>`.
Pull requests only build and test; they never publish. Publication uses GitHub's
automatic `GITHUB_TOKEN`, not a personal token. After the first publication, set
the package visibility to **Public** in GitHub Packages to allow downloads without
logging in. Until an image is published, use `./run-docker.sh --build`.
Images are built for Linux amd64; other architectures require a local build with
compatible dependencies. Publishing does not restart deployed applications:
run the launcher on the deployment machine when you are ready to update.

## Citation

If you use this code in a scientific publication, we would appreciate citations to the following paper:

Silva de Almeida, B. L., Bonidia, R., Bole, M., Avila-Santos, A., Stadler, P. F., Nunes da Rocha, U., & de Carvalho, A. C. L. F. (2026). BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models. bioRxiv, 2026-04. [DOI](https://doi.org/10.64898/2026.04.18.719383)

```bibtex
@article{silva2026bioautoml,
  title={BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models},
  author={Silva de Almeida, Breno Livio and Bonidia, Robson and Bole, Martin and Avila-Santos, Anderson and Stadler, Peter F and Nunes da Rocha, Ulisses and de Carvalho, Andre CP L F},
  journal={bioRxiv},
  pages={2026--04},
  year={2026},
  publisher={Cold Spring Harbor Laboratory}
}
```
