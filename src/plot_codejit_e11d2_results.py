"""Publication figures for E11-D2 structural confounding analysis."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "reports/codejit_e11d2_confounding"

FIG = OUT / "figures"

BUDGETS = [1, 2, 4, 8, 16, 32, 64]

BANDS = [
    "<=8 KiB",
    "8-32 KiB",
    "32-128 KiB",
    ">128 KiB",
]

GREEN = "#15803d"
BLUE = "#2563eb"
GRAY = "#64748b"
ORANGE = "#b45309"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save(fig, name):

    path = FIG / name

    assert not path.exists(), path

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "SAVED |",
        name,
        "|",
        round(path.stat().st_size / 1024, 2),
        "KiB",
    )


def budget_axis(ax):

    ax.set_xscale("log", base=2)

    ax.set_xticks(BUDGETS)

    ax.set_xticklabels(BUDGETS)

    ax.set_xlabel("Maximum window budget")


def main():

    summary = json.loads(
        (OUT / "summary.json").read_text()
    )

    assert summary["heldout_test_accessed"] is False

    assert summary["historical_metric_parity_passed"]

    for name, digest in summary[
        "output_fingerprints"
    ].items():

        assert sha256_file(
            OUT / name
        ) == digest

    assert not FIG.exists()

    FIG.mkdir()

    cohort = pd.read_csv(
        OUT / "structural_cohort.csv"
    )

    comparison = pd.read_csv(
        OUT / "primary_comparison_metrics.csv"
    )

    paired = pd.read_csv(
        OUT / "paired_size_metrics.csv"
    )

    diagnostics = pd.read_csv(
        OUT / "aggregation_diagnostics.csv"
    )

    associations = pd.read_csv(
        OUT / "score_structure_associations.csv"
    )

    # Figure 1: structural distributions.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.5)
    )

    for ax, feature, ylabel in [
        (
            axes[0],
            "patch_bytes",
            "Patch size (bytes)",
        ),
        (
            axes[1],
            "candidate_windows",
            "Candidate window count",
        ),
    ]:

        values = [
            cohort.loc[
                cohort["label"] == label,
                feature
            ].to_numpy()
            for label in [0, 1]
        ]

        bp = ax.boxplot(
            values,
            tick_labels=["Negative", "Positive"],
            patch_artist=True,
            showfliers=True,
        )

        for patch, color in zip(
            bp["boxes"],
            [GRAY, GREEN]
        ):

            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        ax.set_yscale("log")
        ax.set_ylabel(ylabel)

    axes[0].set_title("(a) Patch-size distribution")

    axes[1].set_title("(b) Window-count distribution")

    save(
        fig,
        "structural_feature_distributions.png"
    )

    # Figure 2: structural and transformer baselines.

    model_names = {
        "transformer_greedy": "Proposed greedy",
        "transformer_uniform": "Uniform",
        "transformer_contiguous": "Contiguous",
        "window_count_lr": "Window-count LR",
        "patch_size_lr": "Patch-size LR",
        "combined_structural_lr": "Combined LR",
        "structural_random_forest": "Structural RF",
        "always_positive": "Always positive",
    }

    overall = comparison[
        (comparison["subset"] == "all")
        & comparison["model"].isin(model_names)
    ].copy()

    overall = overall.set_index("model").loc[
        list(model_names)
    ].reset_index()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        sharey=True
    )

    colors = [
        GREEN if m == "transformer_greedy"
        else BLUE if m.startswith("transformer_")
        else GRAY if m == "always_positive"
        else ORANGE
        for m in overall["model"]
    ]

    positions = np.arange(len(overall))

    for ax, metric, title in zip(
        axes,
        ["f1", "roc_auc", "average_precision"],
        ["F1 score", "ROC-AUC", "Average precision"],
    ):

        ax.barh(
            positions,
            100 * overall[metric],
            color=colors,
        )

        ax.set_xlim(0, 100)
        ax.set_title(title)
        ax.set_xlabel("Score (%)")

        ax.set_yticks(
            positions,
            [
                model_names[m]
                for m in overall["model"]
            ],
        )

    axes[0].invert_yaxis()

    save(
        fig,
        "structural_baseline_comparison.png"
    )

    # Figure 3: size-conditional performance.

    size = paired.set_index("subset").loc[
        BANDS
    ].reset_index()

    x = np.arange(len(size))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - 0.18,
        100 * size["contiguous_f1"],
        width=0.36,
        color=GRAY,
        label="Contiguous",
    )

    ax.bar(
        x + 0.18,
        100 * size["greedy_f1"],
        width=0.36,
        color=GREEN,
        label="Proposed greedy",
    )

    ax.set_xticks(
        x,
        [
            f"{r.subset}\n"
            f"n={r.commits}, neg={r.negatives}"
            for r in size.itertuples()
        ],
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("F1 score (%)")
    ax.set_xlabel("Patch-size band")
    ax.set_title("Classification by patch size")
    ax.legend(loc="lower right")

    save(fig, "size_conditional_f1.png")

    # Figure 4: coverage versus classification gains.

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - 0.18,
        100 * size[
            "mean_partial_line_coverage_delta"
        ],
        width=0.36,
        color=BLUE,
        label="Mean partial-line coverage gain",
    )

    ax.bar(
        x + 0.18,
        100 * size["f1_delta"],
        width=0.36,
        color=GREEN,
        label="F1 improvement",
    )

    ax.set_xticks(x, BANDS)

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_ylabel("Difference (percentage points)")
    ax.set_xlabel("Patch-size band")

    ax.set_title(
        "Structural visibility and classification gains"
    )

    ax.legend()

    save(
        fig,
        "coverage_vs_classification_gain.png"
    )

    # Figure 5: score inflation among negatives.

    negative = diagnostics[
        (diagnostics["method"] == "greedy")
        & (diagnostics["label"] == 0)
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    for aggregation, color, label in [
        ("max", GREEN, "Maximum"),
        ("top3_mean", BLUE, "Top-3 mean"),
        ("mean", ORANGE, "Mean"),
    ]:

        group = negative[
            negative["aggregation"] == aggregation
        ].sort_values("budget")

        ax.plot(
            group["budget"],
            group["mean_score"],
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )

    ax.axhline(
        0.5,
        linestyle="--",
        color=GRAY,
        label="Classification threshold",
    )

    budget_axis(ax)

    ax.set_ylabel("Mean prediction score")

    ax.set_title(
        "Prediction scores among negative-labelled commits"
    )

    ax.legend()

    save(fig, "negative_score_inflation.png")

    # Figure 6: recall and false-positive trade-off.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5)
    )

    for ax, label_value, title in [
        (axes[0], 1, "(a) Recall"),
        (axes[1], 0, "(b) False positive rate"),
    ]:

        for aggregation, color, name in [
            ("max", GREEN, "Maximum"),
            ("top3_mean", BLUE, "Top-3 mean"),
            ("mean", ORANGE, "Mean"),
        ]:

            group = diagnostics[
                (diagnostics["method"] == "greedy")
                & (diagnostics["label"] == label_value)
                & (
                    diagnostics["aggregation"]
                    == aggregation
                )
            ].sort_values("budget")

            ax.plot(
                group["budget"],
                100 * group["positive_prediction_rate"],
                marker="o",
                linewidth=2,
                color=color,
                label=name,
            )

        budget_axis(ax)

        ax.set_ylim(0, 100)
        ax.set_ylabel("Rate (%)")
        ax.set_title(title)
        ax.legend()

    save(
        fig,
        "aggregation_recall_fpr_tradeoff.png"
    )

    # Figure 7: score-structure associations.

    selected = associations[
        (associations["method"] == "greedy")
        & (associations["budget"] == 8)
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.5),
        sharey=True,
    )

    features = [
        "score_patch_bytes_rho",
        "score_candidate_windows_rho",
        "score_actual_windows_rho",
        "score_delta_actual_windows_rho",
    ]

    feature_labels = [
        "Patch\nbytes",
        "Candidate\nwindows",
        "Actual\nwindows",
        "Score delta vs.\nactual windows",
    ]

    x = np.arange(len(features))

    for ax, label_value, title in [
        (axes[0], 0, "(a) Negative-labelled commits"),
        (axes[1], 1, "(b) Positive-labelled commits"),
    ]:

        for i, (aggregation, color, name) in enumerate([
            ("max", GREEN, "Maximum"),
            ("top3_mean", BLUE, "Top-3 mean"),
            ("mean", ORANGE, "Mean"),
        ]):

            row = selected[
                (selected["label"] == label_value)
                & (
                    selected["aggregation"]
                    == aggregation
                )
            ].iloc[0]

            ax.bar(
                x + (i - 1) * 0.24,
                row[features].astype(float),
                width=0.24,
                color=color,
                label=name,
            )

        ax.set_xticks(x, feature_labels)

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_ylim(-0.2, 1.0)
        ax.set_title(title)
        ax.legend()

    axes[0].set_ylabel("Spearman correlation")

    save(
        fig,
        "score_structure_associations.png"
    )

    assert len(list(FIG.glob("*.png"))) == 7

    print("\nE11-D2 FIGURES COMPLETED")


if __name__ == "__main__":

    main()
