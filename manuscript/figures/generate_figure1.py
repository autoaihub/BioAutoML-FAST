"""Generate Figure 1 for the Model 2 anticancer peptide benchmark (search seed 6301).

Run from the repository root with the project's Python environment:
    python manuscript/figures/generate_figure1.py

The two gzip files contain the original Optuna trial CSVs. Stage 1 is the
ablation trajectory reused in the budget sweep. The Stage 2 sweep used the
bundled fixed descriptor mask and is shown up to the manuscript's 150 trials.
The two metric CSVs come from the matching dataset2_yu_protein_0 run_1
results/metrics directory. The CV report averages the ten fold-level MCCs.
"""

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "App/imgs/models"
OUTPUT = HERE.parent / "revision/BioAutoML-FAST_LaTeX/Figures/fig1.pdf"
WIDTH, HEIGHT = 535, 285  # typographic points
TOP, BOTTOM = 21, 306  # visible range in the layout coordinate system
LEFT, RIGHT = "#17675F", "#344E88"
INK, MUTED, RULE = "#1C2D37", "#4F626B", "#D3DEE0"
MARKERS = ("o", "s", "D")


@dataclass
class Trial:
    number: int
    mcc: float
    params: dict


@dataclass
class Stage:
    best_so_far: list[float]
    examples: tuple[Trial, Trial, Trial]


def load_stage(number, budget):
    with gzip.open(DATA / f"model2_seed6301_stage{number}.csv.gz", "rt", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["number"]))[:budget]
    if [int(row["number"]) for row in rows] != list(range(budget)):
        raise ValueError(f"Expected {budget} consecutive attempts for stage {number}")
    improvements = []
    trace = []
    best = -math.inf
    for attempt, row in enumerate(rows, 1):
        if row["state"] == "COMPLETE":
            score = float(row["value"])
            if not math.isfinite(score) or not -1 <= score <= 1:
                raise ValueError(f"Invalid MCC at stage {number}, trial {attempt}")
            if score > best:
                improvements.append(Trial(attempt, score, json.loads(row["params"])))
                best = score
        trace.append(best if improvements else math.nan)
    best_by_25 = next(trial for trial in reversed(improvements) if trial.number <= 25)
    return Stage(trace, (improvements[0], best_by_25, improvements[-1]))


def label(ax, x, y, text, size=8, **kwargs):
    ax.text(x, y, text, fontsize=size, va="center", **kwargs)


def logo(ax, name, x, y, width, height):
    with Image.open(ASSETS / f"{name}.png") as image:
        cropped = image.crop(image.convert("RGBA").getchannel("A").getbbox())
        cropped.thumbnail((650, 180), Image.Resampling.LANCZOS)
        inset = ax.inset_axes([x / WIDTH, (BOTTOM - y - height) / HEIGHT, width / WIDTH, height / HEIGHT])
        inset.imshow(cropped)
        inset.set_axis_off()


def stage_header(ax, left, step, title, accent):
    ax.add_patch(Rectangle((left, 26), 13, 13, fc=accent, ec="none"))
    label(ax, left + 6.5, 32.5, str(step), 8, ha="center", color="white", weight="bold")
    label(ax, left + 18, 32.5, title, 11.5, weight="bold")
    ax.plot([left, left + 249], [62, 62], lw=0.6, color=RULE)


def curve(fig, left, stage, color):
    chart = fig.add_axes([left / WIDTH, (BOTTOM - 144) / HEIGHT, 223 / WIDTH, 67 / HEIGHT])
    budget = len(stage.best_so_far)
    chart.set(xlim=(-2, budget + 2), ylim=(0.682, 0.774),
              xticks=[1, *range(50, budget + 1, 50)],
              yticks=[0.69, 0.71, 0.73, 0.75, 0.77])
    chart.set_xlabel("Trial number", fontsize=7.0, labelpad=1)
    chart.grid(axis="y", color=RULE, lw=0.45)
    chart.set_axisbelow(True)
    chart.spines[["top", "right", "left"]].set_visible(False)
    chart.spines["bottom"].set_color(RULE)
    chart.tick_params(colors=MUTED, labelsize=7, length=0, pad=3)
    chart.step(range(1, budget + 1), stage.best_so_far, where="post", color=color, lw=1.75)
    for trial, marker in zip(stage.examples, MARKERS):
        chart.plot(trial.number, trial.mcc, marker, ms=4.4, color=color, clip_on=False)
    winner = stage.examples[-1]
    chart.annotate(f"{winner.mcc:.4f} at trial {winner.number}",
                   (winner.number, winner.mcc), xytext=(0, 5), textcoords="offset points",
                   ha="right", fontsize=7.6, color=color, weight="bold",
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.45})


def trial_row(ax, left, y, trial, marker, color, winner):
    if winner:
        ax.add_patch(Rectangle((left, y - 7), 249, 14, fc=color, alpha=0.09, ec="none"))
    ax.plot(left + 5, y, marker, color=color, ms=3.8)
    label(ax, left + 12, y, str(trial.number), 7.8, weight="bold" if winner else "normal")
    label(ax, left + 245, y, f"{trial.mcc:.4f}", 8, ha="right",
          weight="bold" if winner else "normal")


def descriptor_matrix(ax, left, stage):
    # Match the manuscript’s descriptor table, grouping related encodings together.
    names = ("AAC", "DPC", "kGap", "CKSAAP", "DDE", "GAAC", "CKSAAGP", "GDPC",
             "GTPC", "CTDC", "CTDT", "CTDD", "CTriad", "KSCTriad", "Global", "Peptide",
             "Fourier_Integer", "Fourier_EIIP", "Shannon", "Tsallis_23", "Tsallis_30",
             "Tsallis_40", "ComplexNetworks")
    if any(set(trial.params) != set(names) for trial in stage.examples):
        raise ValueError("Descriptor names in the trial records differ from the manuscript.")
    display = {"Fourier_Integer": "Fourier (int.)", "Fourier_EIIP": "Fourier (EIIP)",
               "ComplexNetworks": "Complex net.", "Tsallis_23": "Tsallis (2.3)",
               "Tsallis_30": "Tsallis (3.0)", "Tsallis_40": "Tsallis (4.0)"}
    label(ax, left, 185, "Descriptors by trial", 9.2, weight="bold")
    ax.add_patch(Rectangle((left + 200, 182.5), 5, 5, fc=LEFT, ec="none"))
    label(ax, left + 208, 185, "selected", 7.0, color=MUTED)
    for group, block in enumerate((names[:8], names[8:16], names[16:])):
        origin = left + (0, 79, 155)[group]
        name_width = (40, 38, 54)[group]
        for j, trial in enumerate(stage.examples):
            column = origin + name_width + 13.5 * j
            label(ax, column, 201, str(trial.number), 6.4, ha="center",
                  color=LEFT, weight="bold" if j == 2 else "normal")
        for index, name in enumerate(block):
            y = 213 + index * 11.8
            label(ax, origin, y, display.get(name, name), 7.0)
            for j, trial in enumerate(stage.examples):
                x = origin + name_width + 13.5 * j
                ax.add_patch(Rectangle((x - 2.4, y - 2.4), 4.8, 4.8,
                                       fc=LEFT if trial.params[name] else "#E0E7E8", ec="none"))


def learner_table(ax, left, stage):
    ids = {trial.params["Classifier"] for trial in stage.examples}
    if ids != {1}:
        raise ValueError("These three Model 2 trials must be XGBoost for the displayed parameters.")
    label(ax, left, 185, "Learner configurations", 9.2, weight="bold")
    logo(ax, "xgboost", left + 187, 177.5, 57, 15)
    for x, name in [(2, "Trial"), (84, "Trees"), (123, "Depth"), (182, "Learning rate"), (245, "MCC")]:
        label(ax, left + x, 201, name, 7, color=MUTED, ha="left" if x == 2 else "right")
    for i, (trial, marker) in enumerate(zip(stage.examples, MARKERS)):
        y = 215 + i * 15
        trial_row(ax, left, y, trial, marker, RIGHT, i == 2)
        params = trial.params
        for x, val in [(84, params["n_estimators"]), (123, params["max_depth_xgb"]),
                       (182, f"{params['learning_rate']:.3f}")]:
            label(ax, left + x, y, str(val), 7.8, ha="right")


def final_evaluation(ax, left):
    with (DATA / "model2_seed6301_optimization_cv_metrics.csv").open(newline="") as stream:
        cv_mcc = float(next(csv.DictReader(stream))["MCC"])
    with (DATA / "model2_seed6301_test_additional_metrics.csv").open(newline="") as stream:
        test_mcc = next(float(row["Value"]) for row in csv.DictReader(stream) if row["Metric"] == "MCC")

    ax.plot([left, left + 249], [260, 260], color=RULE, lw=0.6)
    label(ax, left, 270, "Final evaluation (MCC)", 9.2, weight="bold")
    for y, name, mcc in [(283, "Post-selection (optimization) CV, 10-fold mean", cv_mcc),
                         (296, "Supplied test-set MCC", test_mcc)]:
        label(ax, left + 2, y, name, 7.8)
        label(ax, left + 245, y, f"{mcc:.4f}", 8.4, ha="right", weight="bold", color=RIGHT)


def draw_workflow(fig, ax, selection, tuning, mask):
    left, right = 6, 280
    stage_header(ax, left, 1, "Descriptor selection", LEFT)
    stage_header(ax, right, 2, "Learner tuning", RIGHT)
    label(ax, left, 49.5, f"{len(mask)} candidate descriptors scored with fixed", 7.8, color=MUTED)
    logo(ax, "lightgbm", left + 171, 44, 51, 11)
    label(ax, right, 49.5, f"{sum(mask.values())} selected descriptors from trial {selection.examples[-1].number}",
          7.8, color=MUTED)
    ax.annotate("", xy=(right - 3, 32.5), xytext=(left + 249, 32.5),
                arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.85})
    for origin, stage, color in [(left, selection, LEFT), (right, tuning, RIGHT)]:
        label(ax, origin, 69, "Best mean five-fold training CV MCC", 7.6, color=MUTED)
        curve(fig, origin + 24, stage, color)
        # The same markers identify each checkpoint on the curve and in the key.
        for idx, (trial, marker) in enumerate(zip(stage.examples, MARKERS)):
            x = origin + (2, 77, 160)[idx]
            ax.plot(x + 2, 168, marker, ms=3.7, color=color)
            label(ax, x + 8, 168, f"Trial {trial.number}  {trial.mcc:.4f}", 7.1,
                  color=color, weight="bold" if idx == 2 else "normal")
    descriptor_matrix(ax, left, selection)
    learner_table(ax, right, tuning)
    final_evaluation(ax, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    selection, tuning = load_stage(1, 200), load_stage(2, 150)
    with (DATA / "model2_seed6301_stage2_input_mask.csv").open(newline="") as stream:
        mask = {key: int(value) for key, value in next(csv.DictReader(stream)).items()}
    if selection.examples[-1].params != mask:
        raise ValueError("The winning descriptor set differs from the recorded Stage 2 input.")
    with rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "text.color": INK, "axes.labelcolor": MUTED, "axes.linewidth": 0.55}):
        fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72))
        canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(BOTTOM, TOP))
        canvas.set_axis_off()
        draw_workflow(fig, canvas, selection, tuning, mask)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="pdf", dpi=350, metadata={
            "Title": "Measured two-stage optimization on anticancer peptides", "CreationDate": None})


if __name__ == "__main__":
    main()
