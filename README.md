![Python](https://img.shields.io/badge/python-v3.11-blue)
![Contributions welcome](https://img.shields.io/badge/contributions-welcome-orange.svg)

<h1 align="center">
  <img src="App/imgs/logo-animated.svg" alt="BioAutoML-FAST logo showing a DNA double helix unfolding into a six-node neural network" width="400">
</h1>

<h4 align="center">BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models</h4>

<p align="center"><em>Empowering Breakthroughs in Life Sciences with End-to-End Machine Learning</em></p>

<p align="center">
  <a href="https://bioautoml.icmc.usp.br/">Web interface</a> |
  <a href="#train-a-model-from-the-command-line">CLI quick start</a> |
  <a href="#optional-local-docker-deployment">Local web app</a> |
  <a href="#benchmarking-and-reproducibility">Benchmarks</a> |
  <a href="#citation">Citation</a>
</p>

## Awards

<p align="center">
  ⭐ <strong><a href="https://research.google/programs-and-events/phd-fellowship/recipients/?filtertab=2025">2025 Google PhD Fellowship in Health Research</a></strong><br>
  Google recognizes outstanding doctoral researchers whose work brings new ideas to computing and related fields. This fellowship provided US$30,000 over two years for health research. <a href="https://research.google/programs-and-events/phd-fellowship/">About the fellowship</a>
</p>

<p align="center">
  ⭐ <strong><a href="https://isme-microbes.org/public/scholar-fund/">ISME Scholar Mobility Fund</a></strong><br>
  A €2,300 mobility grant supported a 2026 research stay at the Helmholtz Centre for Environmental Research (UFZ) in Leipzig, Germany. The fund helps early-career microbial ecologists learn methods and collaborate with labs abroad.
</p>

<p align="center">
  ⭐ <strong><a href="https://ircai.org/top100/entry/bioautoml-democratizing-machine-learning-in-life-sciences/">2025 IRCAI Global Top 100 (Outstanding)</a></strong><br>
  The International Research Centre on Artificial Intelligence rated BioAutoML <em>Outstanding</em> in its Health category. Its listing describes how biologists can analyze sequences without specialist machine learning training and links the work to two UN Sustainable Development Goals: Good Health and Well-being (3) and Reduced Inequalities (10).
</p>

<p align="center">
  ⭐ <strong><a href="https://www.prototypesforhumanity.com/wp-content/uploads/2024/11/Prototypes-for-Humanity_Global-Media-Release-Announcement.pdf">2024 Prototypes for Humanity Top 100</a></strong><br>
  The BioAutoML team presented its work in Dubai as one of 100 projects selected from over 2,700 applications. The organizers considered the strength of the research, how the team used technology, and the project's potential to benefit people or the environment. <a href="https://www.prototypesforhumanity.com/wp-content/uploads/2024/02/Entry-Guide-2024.pdf">Selection criteria</a>
</p>

## Overview

BioAutoML-FAST is an automated machine learning framework for classification and regression using
nucleotide or amino acid sequences. It extracts numerical descriptors, selects a subset for each
dataset and trains predictive models. The framework also supports precomputed feature matrices
and optional hyperparameter optimisation.

Homology-aware cross-validation groups similar sequences in the same fold. When enabled, it also
checks for similarity between training and test sequences.

The web interface supports analysis of feature distributions, correlations and feature importance,
as well as principal component analysis (PCA). An AI assistant provides guidance on these analyses.
The model repository contains 64 pretrained models from 57 classification and seven regression datasets.

<p align="center">
  <img src="docs/media/overview.gif" alt="The web interface shows FASTA input on Home, PCA and feature importance in Jobs, model selection in Model Repository and an exchange with the AI assistant." width="820">
</p>
<p align="center">
  <a href="docs/media/overview.mp4">Web demo in Full HD (MP4)</a> · 16 seconds
</p>

<a id="try-the-web-app"></a>

## Web interface

The [hosted web interface](https://bioautoml.icmc.usp.br/) requires no installation or login.

### Inspect a completed analysis

1. Open **Jobs** and click **Example** to fill in the bundled Job ID. Click **Submit**.
2. Open **Performance Metrics** to compare training and labelled test results, or **Predictions** to see the output for each sample.
3. Click **Download results (.zip)** for reports and predictions. To save the reusable model, open **Model Information**, click **Prepare model download**, then **Download model**.

To submit an example yourself, go to **Home**, turn on **Use example**, and click **Submit**.
This runs the bundled Model 22 on its labelled test FASTAs. Copy the Job ID from the dialog and use it in **Jobs**.

### Train on your own data

On **Home**, choose **Training set**, your task, and your data type.
For sequence classification, upload one training FASTA per class. For sequence regression,
upload one FASTA and put the numeric target after the final pipe in each identifier, for example
`>sample_1|2.4`. For structured data, upload a numeric feature CSV with a `label` column.

Choose **Test set** to evaluate the trained model on samples with known outcomes.
Choose **Prediction set** to predict on unlabelled samples. The training score uses cross-validation
after model selection. A separate labelled test set measures performance on held-out data.

If closely related sequences may be split across training folds, enable **Homology-aware cross-validation**
to keep detected relatives in the same fold. The [validation guide](docs/cli.md#optional-homology-aware-cross-validation-and-overlap-audit)
explains how to check for overlap between training and test sequences.

## Train a model from the command line

This example trains a binary classifier for anticancer peptide prediction using Dataset 2.
The supplied FASTA files contain 500 training sequences and 164 test sequences, with equal numbers
of positive and negative examples in each set. The workflow selects sequence descriptors, tunes the
classifier and evaluates it on the supplied test set.

<p align="center">
  <img src="docs/media/cli.gif" alt="The Dataset 2 command runs feature selection and classifier tuning, then saves 164 test predictions, evaluation metrics and a reusable model." width="820">
</p>
<p align="center">
  <a href="docs/media/cli.mp4">CLI demo in Full HD (MP4)</a> · 12 seconds
</p>

The demo uses `--estimations 10 --tuning 3` to shorten the search. The command below uses the default search settings.

On Linux x86-64, install [Pixi](https://pixi.prefix.dev/latest/installation/) (version 0.81–0.83), then run the following commands.

```sh
git clone --recurse-submodules https://github.com/autoaihub/BioAutoML-FAST.git
cd BioAutoML-FAST
pixi install --locked
pixi run sync
```

From the repository root, train a classifier and evaluate it on the supplied test set.
Use a fresh output directory for each run.

```sh
dataset=App/datasets/dataset2_yu_protein_0
pixi run uv run --locked --no-dev python engineering.py \
  --fasta_train "$dataset/train/negative.fasta" "$dataset/train/positive.fasta" \
  --fasta_label_train negative positive \
  --fasta_test "$dataset/test/negative.fasta" "$dataset/test/positive.fasta" \
  --fasta_label_test negative positive \
  --dtype Protein --task 0 --n_cpu 4 --output results/dataset2
```

The command writes the following files under `results/dataset2/`.

| Output | Location |
|---|---|
| Per-sample test predictions | `results/predictions/test_predictions.csv` |
| Training and test metrics | `results/metrics/` |
| Reusable model | `model/trained_model.sav` |

For all options, use `pixi run uv run --locked --no-dev python engineering.py --help` or
`pixi run uv run --locked --no-dev python generation.py --help`. The latter script also
accepts precomputed feature matrices. See the [CLI guide](docs/cli.md) for a nucleotide
example, alternative installation instructions, and the full output layout.

## Reuse a trained model

- **From the web repository**, open **Model Repository**, select a model that matches your sequence type, and upload an unlabelled FASTA. After submission, use the Job ID to retrieve your predictions.
- **From a previous web job**, choose **Home → Load model**, upload the signed `trained_model.sav`, and select **Prediction set** for new samples.
- **From the CLI example above**, reuse the saved model with the extracted test feature CSVs. The [saved-model walkthrough](docs/cli.md#predict-with-a-saved-model) uses the Dataset 2 outputs. For offline use, the pretrained models are also available on [Zenodo](https://doi.org/10.5281/zenodo.20349210).

## Benchmarking and reproducibility

Each of the 64 datasets was analysed with five search seeds (6301–6305). The seed for fold
assignment and model fitting remained fixed at 63 to isolate variation in the optimisation process.

The reported cross-validation scores reflect performance after model selection. Separate test
scores were calculated for the 49 datasets with supplied test sets. In 41 of those test sets,
at least one sequence [matched a training sequence](manuscript/tables/sequence_redundancy/sequence_overlap.csv)
at ≥90% identity over ≥80% of each sequence. This overlap limits what the test scores establish
about generalisation to more distant sequences.

The [benchmark guide](docs/benchmarks.md) describes the evaluation metrics, comparisons and steps
to reproduce the analyses. The [five benchmark runs](https://zenodo.org/records/24122683) and
[pretrained models](https://doi.org/10.5281/zenodo.20349210) are available on Zenodo.

## Optional local Docker deployment

On Linux amd64 with Docker running and accessible to your user, start the web app from the repository root.

```sh
./run-docker.sh
```

Open [localhost:8501](http://localhost:8501). You can skip the optional model repository download
and still try the bundled example. Installing the full model repository requires about **113 GiB of free disk space**.
For installation without cloning, service credentials, updates, or backups, see the [deployment guide](docs/deployment.md).

## Detailed guides

- [CLI training and evaluation](docs/cli.md) covers installation, homology checks, repeatable runs, and output files.
- [Deployment and releases](docs/deployment.md) covers the Docker launcher, model signing, and CI.
- [Benchmarks and manuscript resources](docs/benchmarks.md) includes the reported comparisons, the five benchmark runs on Zenodo, and instructions to reproduce the experiments and Figure 1.

## Citation

Silva de Almeida, B. L., Bonidia, R., Bole, M., Avila-Santos, A., Stadler, P. F., Nunes da Rocha, U.,
& de Carvalho, A. C. L. F. (2026). BioAutoML-FAST: an automated machine-learning platform for reusable
and benchmarked biological sequence models. *bioRxiv*. [DOI](https://doi.org/10.64898/2026.04.18.719383)

<details>
<summary>BibTeX</summary>

```bibtex
@article{silva2026bioautoml,
  title={BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models},
  author={Silva de Almeida, Breno Livio and Bonidia, Robson and Bole, Martin and Avila-Santos, Anderson and Stadler, Peter F and Nunes da Rocha, Ulisses and de Carvalho, Andre CP L F},
  journal={bioRxiv},
  pages={2026--04},
  year={2026},
  publisher={Cold Spring Harbor Laboratory},
  doi={10.64898/2026.04.18.719383}
}
```

</details>

**Correspondence:** brenoslivio@usp.br, bonidia@utfpr.edu.br, or ulisses.rocha@ufz.de.
