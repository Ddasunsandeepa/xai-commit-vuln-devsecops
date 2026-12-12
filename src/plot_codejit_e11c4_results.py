from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "reports/codejit_e11c4_selection_inference"

FIGURES = OUT / "figures"

BUDGETS = [1, 2, 4, 8, 16, 32, 64]

COLORS = {
    "contiguous": "#64748b",
    "uniform": "#2563eb",
    "greedy": "#15803d",
    "random_mean": "#d97706"
}

LABELS = {
    "contiguous": "Contiguous",
    "uniform": "Uniform",
    "greedy": "Proposed greedy",
    "random_mean": "Random mean"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300
})


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name):

    path = FIGURES / name

    assert not path.exists(), path

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("CREATED:", path.name)


def budget_axis(ax):

    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels(BUDGETS)
    ax.set_xlabel("Maximum window budget")
    ax.grid(alpha=0.22)


def method_table(frame, metric):

    table = frame.pivot(
        index="budget",
        columns="method",
        values=metric
    ).reindex(BUDGETS)

    random_columns = [
        "random_42",
        "random_123",
        "random_2026"
    ]

    table["random_mean"] = (
        table[random_columns].mean(axis=1)
    )

    table["random_min"] = (
        table[random_columns].min(axis=1)
    )

    table["random_max"] = (
        table[random_columns].max(axis=1)
    )

    return table


def plot_methods(ax, table, multiplier=1):

    for method in [
        "contiguous",
        "uniform",
        "random_mean",
        "greedy"
    ]:

        ax.plot(
            table.index,
            table[method] * multiplier,
            marker="o",
            linewidth=2,
            markersize=4,
            color=COLORS[method],
            label=LABELS[method]
        )

    ax.fill_between(
        table.index.to_numpy(),
        table["random_min"].to_numpy() * multiplier,
        table["random_max"].to_numpy() * multiplier,
        color=COLORS["random_mean"],
        alpha=0.15,
        label="Random seed range"
    )

    budget_axis(ax)


def main():

    summary = json.loads(
        (OUT / "summary.json").read_text()
    )

    assert summary["heldout_test_accessed"] is False
    assert summary["training_performed"] is False

    assert summary["window_reference_parity"]["passed"]
    assert summary["commit_reference_parity"]["passed"]

    for name, digest in summary["output_fingerprints"].items():

        assert sha256_file(OUT / name) == digest

    metrics = pd.read_csv(OUT / "budget_metrics.csv")

    coverage = pd.read_csv(
        OUT / "selection_coverage_comparison.csv"
    )

    paired = pd.read_csv(
        OUT / "paired_error_analysis.csv"
    )

    assert len(metrics) == 378
    assert len(paired) == 105

    FIGURES.mkdir(exist_ok=True)

    all_max = metrics[
        (metrics["subset"] == "all")
        & (metrics["aggregation"] == "max")
    ]

    # Figure 1: classification performance.

    fig, ax = plt.subplots(figsize=(8, 4.8))

    plot_methods(
        ax,
        method_table(all_max, "f1"),
        multiplier=100
    )

    ax.set_ylabel("F1 score (%)")
    ax.set_title("Classification performance by window budget")
    ax.legend(loc="lower right")

    save(fig, "f1_vs_window_budget.png")

    # Figure 2: aggregation sensitivity.

    fig, ax = plt.subplots(figsize=(8, 4.8))

    greedy = metrics[
        (metrics["subset"] == "all")
        & (metrics["method"] == "greedy")
    ]

    for aggregation, label, color in [
        ("max", "Maximum", "#15803d"),
        ("top3_mean", "Top-3 mean", "#2563eb"),
        ("mean", "Mean", "#b45309")
    ]:

        frame = greedy[
            greedy["aggregation"] == aggregation
        ].sort_values("budget")

        ax.plot(
            frame["budget"],
            frame["f1"] * 100,
            marker="o",
            linewidth=2,
            label=label,
            color=color
        )

    budget_axis(ax)

    ax.set_ylabel("F1 score (%)")
    ax.set_title("Aggregation sensitivity of greedy selection")
    ax.legend()

    save(fig, "aggregation_sensitivity.png")

    # Figure 3: structural coverage and F1.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.6)
    )

    plot_methods(
        axes[0],
        method_table(
            coverage[coverage["subset"] == "all"],
            "pooled_partial_line_pct"
        )
    )

    axes[0].set_ylabel("Pooled changed-line coverage (%)")
    axes[0].set_title("(a) Structural visibility")

    plot_methods(
        axes[1],
        method_table(all_max, "f1"),
        multiplier=100
    )

    axes[1].set_ylabel("F1 score (%)")
    axes[1].set_title("(b) Classification performance")

    axes[0].legend(loc="upper left")

    save(fig, "coverage_and_classification.png")

    # Figure 4: primary metric comparison.

    primary = all_max[
        all_max["budget"] == 8
    ].set_index("method")

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    ]

    x = np.arange(len(metric_names))

    fig, ax = plt.subplots(figsize=(10, 5))

    for offset, method in enumerate([
        "contiguous",
        "uniform",
        "random_mean",
        "greedy"
    ]):

        if method == "random_mean":

            values = primary.loc[
                ["random_42", "random_123", "random_2026"],
                metric_names
            ].mean(axis=0)

        else:

            values = primary.loc[method, metric_names]

        ax.bar(
            x + (offset - 1.5) * 0.19,
            values.to_numpy(dtype=float) * 100,
            width=0.19,
            color=COLORS[method],
            label=LABELS[method]
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "AP"
    ])

    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Primary comparison: eight windows, maximum aggregation")
    ax.legend(ncol=2)
    ax.grid(axis="y", alpha=0.2)

    save(fig, "primary_metric_comparison.png")

    # Figure 5: paired error transitions.

    frame = paired[
        (paired["method"] == "greedy")
        & (paired["aggregation"] == "max")
    ].sort_values("budget")

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(frame))

    for offset, column, label, color in [
        (
            -1.5,
            "false_negatives_recovered",
            "False negatives recovered",
            "#15803d"
        ),
        (
            -0.5,
            "false_positives_corrected",
            "False positives corrected",
            "#2563eb"
        ),
        (
            0.5,
            "true_positives_lost",
            "True positives lost",
            "#b45309"
        ),
        (
            1.5,
            "false_positives_introduced",
            "False positives introduced",
            "#b91c1c"
        )
    ]:

        ax.bar(
            x + offset * 0.19,
            frame[column],
            width=0.19,
            label=label,
            color=color
        )

    ax.set_xticks(x)
    ax.set_xticklabels(frame["budget"])
    ax.set_xlabel("Maximum window budget")
    ax.set_ylabel("Number of commits")
    ax.set_title("Greedy selection: paired classification transitions")
    ax.legend(ncol=2)
    ax.grid(axis="y", alpha=0.2)

    save(fig, "paired_error_transitions.png")

    # Figure 6: subgroup analysis.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.8)
    )

    for ax, subset, title in [
        (
            axes[0],
            "byte_truncated",
            "(a) Byte-truncated commits (n=44)"
        ),
        (
            axes[1],
            "not_byte_truncated",
            "(b) Non-byte-truncated commits (n=279)"
        )
    ]:

        frame = metrics[
            (metrics["subset"] == subset)
            & (metrics["aggregation"] == "max")
        ]

        plot_methods(
            ax,
            method_table(frame, "f1"),
            multiplier=100
        )

        ax.set_title(title)
        ax.set_ylabel("F1 score (%)")

    axes[0].axhline(
        100 * (2 * 41 / (2 * 41 + 3)),
        linestyle="--",
        color="black",
        linewidth=1.2,
        label="Always-positive baseline"
    )

    axes[0].legend(fontsize=8)

    save(fig, "byte_truncation_subgroup.png")

    print("\nE11-C4 FIGURES COMPLETED")


if __name__ == "__main__":
    main()
