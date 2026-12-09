# Benchmarks and manuscript resources

On the 38 datasets with comparable published test scores, we compared five-run means using Matthews correlation coefficient (MCC) for classification and predictive R² for regression. BioAutoML-FAST scored higher on 11 datasets and lower on 27, with no ties. Twelve of the 27 lower scores were within 0.05 of the published value. Overall, 23 of 38 scores (61%) were higher or at most 0.05 lower. Against UniDL4BioPep, a predictor using ESM-2 embeddings, test MCC was higher on four of 14 peptide datasets and at most 0.05 lower on six more. Exact or high-similarity training matches occurred in 41 of the 49 supplied test sets, limiting what these comparisons establish about prediction on dissimilar sequences.

In a 15-dataset ablation, descriptor selection reduced the number of features by 43.2% on average. With learner tuning in both cases, selected descriptors yielded higher mean test scores than the full descriptor set on 11 datasets. Across all 64 datasets, fold-level pruning reduced the combined time for descriptor selection and learner tuning by 41.4% on average.

## Reproduce the experiments

To inspect the five completed benchmark runs, download the [benchmark archives on Zenodo](https://zenodo.org/records/24122683). Run 1 includes the files used to build the model repository. Runs 2–5 can be downloaded separately.

To regenerate Figure 1 from its trial records, run this command from the **current checkout** after [installing the dependencies](cli.md#install-the-environment).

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
