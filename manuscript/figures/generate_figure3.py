"""Generate Figure 3 from the selected descriptors in all five archived benchmark runs.

After extracting all five runs into App/datasets, run:
    python manuscript/figures/generate_figure3.py
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def read_selections(root):
    groups = {"dnarna": {}, "protein": {}}
    descriptors = {}
    for folder in root.glob("dataset*"):
        match = re.fullmatch(r"dataset(\d+)_.+_(dnarna|protein)_\d+", folder.name)
        if not match:
            continue
        model, kind = int(match[1]), match[2]
        assert model not in groups[kind]
        counts = Counter()
        for run in range(1, 6):
            file = folder / f"runs/run_{run}/results/descriptors/selected_descriptors.csv"
            with file.open(newline="") as stream:
                row, = csv.DictReader(stream)
            assert set(row) == descriptors.setdefault(kind, set(row)), file
            assert set(row.values()) <= {"0", "1"}, file
            counts.update({name: int(value) for name, value in row.items()})
        groups[kind][model] = counts
    assert set(groups["protein"]).isdisjoint(groups["dnarna"])
    assert set(groups["protein"]) | set(groups["dnarna"]) == set(range(1, 65))
    assert len(groups["dnarna"]) == 24 and len(groups["protein"]) == 40
    assert len(descriptors["dnarna"]) == 20 and len(descriptors["protein"]) == 23
    return groups


def model_labels(table):
    labels = {}
    for line in table.read_text().splitlines():
        match = re.match(r"Model (\d+): (.*?)\s*&", line)
        if match:
            number = int(match[1])
            name = re.sub(r"\\textit\{([^}]+)\}", r"\1", match[2])
            name = name.replace(" - training set with ", ", ").replace("lncRNAs subcellular", "lncRNA subcellular")
            labels[number] = name
    assert set(labels) == set(range(1, 65))
    return labels


# Compact task labels retain their model number from Supplementary Table S1.
SHORT_NAMES = {
    22: "Blood–brain barrier",
    44: "miRNA precursors",
    48: "Toehold switches",
    60: "Toehold switches",
    63: "Protein melting temp.",
    7: "Anti-CoV vs non-secretory",
    15: "Anti-MRSA peptides",
    19: "Antiviral vs non-secretory",
    25: "DNase I hypersensitivity",
    38: "Non-classical secretion",
    42: "Lysine crotonylation",
    45: "Ribosome binding sites",
    47: "Small ncRNA vs shuffled",
    51: "lncRNA location (4-class)",
    52: "lncRNA location (5-class)",
    53: "mRNA localization",
    54: "ncRNA (4 classes)",
    55: "ncRNA (8 classes)",
    56: "ncRNA (E. coli K12)",
    57: "ncRNA (multiple phyla)",
    59: "Ribosome binding sites",
    62: "Optimal catalytic temp.",
}


def task_name(model, labels):
    name = SHORT_NAMES.get(model, labels[model])
    name = re.sub(r'\(([A-Z])[a-z]+ ([a-z]+)\)', r'(\1. \2)', name)
    if name.startswith(("lncRNA", "ncRNA", "miRNA", "mRNA", "m5C")):
        return name
    return name[0].upper() + name[1:]


WIDTH, HEIGHT = 680, 544
INK = "#122d40"
MUTED = "#395367"
BLUE = "#144b70"
LIGHT = "#eef3f6"


def axes_pt(fig, left, top, width, height):
    return fig.add_axes([left / WIDTH, 1 - (top + height) / HEIGHT,
                         width / WIDTH, height / HEIGHT])


def text_pt(fig, x, y, txt, **kw):
    fig.text(x / WIDTH, 1 - y / HEIGHT, txt, va="center", **kw)


def heading(fig, x, y, letter, title):
    text_pt(fig, x, y, letter, fontsize=12.5, weight="bold", color=BLUE)
    text_pt(fig, x + 13, y, title, fontsize=11.5, weight="bold")


def draw_column(fig, runs, labels, group, letter, bar_letter, left, matrix_left, right):
    models = sorted(runs)
    names = list(runs[models[0]])
    mask = np.array([[runs[n][k] >= 3 for k in names] for n in models])
    heading(fig, left, 7, letter, f"{group} datasets ({len(models)})")
    matrix_top = 29
    matrix_height = 281
    ax = axes_pt(fig, matrix_left, matrix_top, right - matrix_left, matrix_height)
    ax.pcolormesh(mask, cmap=ListedColormap([LIGHT, BLUE]), vmin=0, vmax=1,
                  edgecolors="white", linewidth=.33)
    ax.set(ylim=(len(models), 0), xlim=(0, len(names)))
    ax.set_yticks(np.arange(len(models)) + .5, [task_name(n, labels) for n in models],
                  fontsize=6.8, fontfamily="Liberation Sans Narrow")
    for i, n in enumerate(models):
        text_pt(fig, left, matrix_top + (i + .5) * matrix_height / len(models),
                str(n), fontsize=6.75, color=MUTED)
    text_pt(fig, left, matrix_top - 5.5, "Model", fontsize=7, color=MUTED, weight="bold")
    text_pt(fig, matrix_left - 9, matrix_top - 5.5, "Task", ha="right",
            fontsize=7, color=MUTED, weight="bold")
    ax.set_xticks(np.arange(len(names)) + .5, names, rotation=65,
                  rotation_mode="anchor", ha="right", va="center", fontsize=9.5)
    ax.tick_params(axis="x", bottom=True, labelbottom=True, top=False, labeltop=False,
                   length=2, width=.5, color=MUTED, pad=2.5)
    ax.tick_params(axis="y", length=0, pad=2.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    heading(fig, left, 401, bar_letter, f"{group} descriptor frequency")
    bars = axes_pt(fig, left + 8, 414, right - left - 9, 63)
    totals = mask.sum(axis=0)
    order = np.argsort(-totals, kind="stable")
    ranked = totals[order]
    x = np.arange(len(names))
    shade = .41 + .52 * (ranked - ranked.min()) / np.ptp(ranked)
    bars.bar(x, ranked, width=.76, color=plt.cm.Blues(shade))
    bars.bar_label(bars.containers[0], padding=2, fontsize=8.6, fontweight="bold")
    bars.set(xlim=(-.6, len(names) - .4), ylim=(0, ranked[0] * 1.16))
    bars.set_xticks(x, [names[j] for j in order], rotation=64, ha="right",
                    rotation_mode="anchor", fontsize=8.4)
    bars.tick_params(length=0, pad=2.5)
    bars.set_yticks([])
    for side in ["top", "right", "left"]:
        bars.spines[side].set_visible(False)
    bars.spines["bottom"].set(color="#657987", linewidth=.45)


if __name__ == "__main__":
    figures = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="?", type=Path, default=figures.parents[1] / "App/datasets",
                        help="Dataset directory containing runs 1 through 5")
    parser.add_argument("dataset_table", nargs="?", type=Path, default=figures.parent / "tables/composition/datasets.tex",
                        help="Supplementary Table S1 source for model labels")
    parser.add_argument("output", nargs="?", type=Path, default=figures / "fig3.pdf",
                        help="Output path (defaults to fig3.pdf beside this script)")
    args = parser.parse_args()
    groups = read_selections(args.datasets)
    labels = model_labels(args.dataset_table)
    plt.rcParams.update({"font.family": "Lato", "pdf.fonttype": 42, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    draw_column(fig, groups["dnarna"], labels, "Nucleotide", "a", "c", 2, 77, 319)
    draw_column(fig, groups["protein"], labels, "Amino acid", "b", "d", 326, 403, 678)
    fig.savefig(args.output)
