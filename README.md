![Python](https://img.shields.io/badge/python-v3.11-blue)
![Contributions welcome](https://img.shields.io/badge/contributions-welcome-orange.svg)

<h1 align="center">
  <img src="App/imgs/logo.png" alt="BioAutoML-FAST" width="400">
</h1>

<h4 align="center">BioAutoML-FAST: an automated machine-learning platform for reusable and benchmarked biological sequence models</h4>

<p align="center"><em>Empowering Breakthroughs in Life Sciences with End-to-End Machine Learning</em></p>

<p align="center">
  <a href="https://bioautoml.icmc.usp.br/">Open the web platform</a> |
  <a href="#train-a-model-from-the-command-line">CLI quick start</a> |
  <a href="#optional-local-docker-deployment">Local web app</a> |
  <a href="#citation">Citation</a>
</p>

Use the hosted platform to train a model, predict on new samples, or explore a completed job.
Browser access requires no installation or login.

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

BioAutoML-FAST automates classification and regression from nucleotide sequences, amino acid sequences,
and tabular data. For sequence inputs, it extracts descriptors, selects features, and trains a predictor.
You can also reuse one of 64 models from 57 classification and seven regression benchmarks.

<p align="center">
  <img src="App/imgs/overview.webp" alt="BioAutoML-FAST workflows for training, prediction, model reuse, and sharing" width="600">
</p>

## Try the web app

Explore a completed job on the [BioAutoML-FAST web platform](https://bioautoml.icmc.usp.br/).

1. Open **Jobs** and click **Example** to fill in the bundled Job ID. Click **Submit**.
2. Open **Performance Metrics** to compare training and labeled test results, or **Predictions** to see the output for each sample.
3. Click **Download results (.zip)** for reports and predictions. To save the reusable model, open **Model Information**, click **Prepare model download**, then **Download model**.

To submit an example yourself, go to **Home**, turn on **Use example**, and click **Submit**.
This runs the bundled Model 22 on its labeled test FASTAs. Copy the Job ID from the dialog and use it in **Jobs**.

### Train on your own data

On **Home**, choose **Training set**, your task, and your data type.
For sequence classification, upload one training FASTA per class. For sequence regression,
upload one FASTA and put the numeric target after the final pipe in each identifier, for example
`>sample_1|2.4`. For structured data, upload a numeric feature CSV with a `label` column.

Choose **Test set** to evaluate the trained model on samples with known outcomes.
Choose **Prediction set** to predict on unlabeled samples. The training score uses cross-validation
after model selection. A separate labeled test set measures performance on held-out data.

If closely related sequences may be split across training folds, enable **Homology-aware cross-validation**
to keep detected relatives in the same fold. The [validation guide](docs/cli.md#optional-homology-aware-cross-validation-and-overlap-audit)
explains how to check for overlap between training and test sequences.

## Train a model from the command line

This example uses Dataset 2, the positive and negative peptide FASTAs included in the repository.
Figure 1 from the manuscript shows descriptor selection and learner tuning for this dataset with search seed 6301.

![Manuscript Figure 1. Stage 1 selects 11 peptide descriptors. Stage 2 tunes the learner using those descriptors. The final model scores 0.7065 MCC in ten-fold post-selection cross-validation and 0.7075 on the test set.](manuscript/figures/fig1.png)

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

- **From the web repository**, open **Model Repository**, select a model that matches your sequence type, and upload an unlabeled FASTA. After submission, use the Job ID to retrieve your predictions.
- **From a previous web job**, choose **Home → Load model**, upload the signed `trained_model.sav`, and select **Prediction set** for new samples.
- **From the CLI example above**, reuse the saved model with the extracted test feature CSVs. The [saved-model walkthrough](docs/cli.md#predict-with-a-saved-model) uses the Dataset 2 outputs. For offline use, the pretrained models are also available on [Zenodo](https://doi.org/10.5281/zenodo.20349210).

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
