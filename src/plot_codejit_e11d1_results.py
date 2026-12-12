from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "reports/codejit_e11d1_clustered_bootstrap"

FIGURES = OUT / "figures"


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig, name):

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

    print(
        "CREATED:", path.name,
        "|", round(path.stat().st_size / 1024, 2),
        "KiB"
    )


def forest_plot(frame, labels, title, xlabel, name):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (_, row) in enumerate(frame.iterrows()):

        point = row["observed_difference"] * 100
        lower = row["ci_lower"] * 100
        upper = row["ci_upper"] * 100

        color = (
            "#15803d"
            if row["ci_lower"] > 0
            else "#64748b"
        )

        ax.hlines(
            i, lower, upper,
            color=color,
            linewidth=2.5
        )

        ax.scatter(
            point, i,
            color=color,
            s=55,
            zorder=3
        )

    ax.axvline(
        0, color="black",
        linestyle="--",
        linewidth=1.2
    )

    ax.set_yticks(np.arange(len(frame)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_title(title)
    ax.set_xlabel(xlabel)

    ax.grid(axis="x", alpha=0.2)

    save_figure(fig, name)


def main():

    summary = json.loads(
        (OUT / "summary.json").read_text()
    )

    assert summary["heldout_test_accessed"] is False
    assert summary["training_performed"] is False
    assert summary["inference_performed"] is False

    for name, digest in summary[
        "output_fingerprints"
    ].items():

        assert sha256_file(OUT / name) == digest

    intervals = pd.read_csv(
        OUT / "confidence_intervals.csv"
    )

    replicates = pd.read_csv(
        OUT / "bootstrap_replicates.csv"
    )

    influence = pd.read_csv(
        OUT / "repository_influence.csv"
    )

    inventory = pd.read_csv(
        OUT / "repository_inventory.csv"
    )

    assert len(intervals) == 65
    assert len(replicates) == 10000
    assert len(influence) == 63
    assert len(inventory) == 63

    FIGURES.mkdir(exist_ok=False)

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10
    })

    primary = intervals[
        intervals["primary"]
    ].iloc[0]

    # Figure 1: Primary bootstrap distribution.

    values = (
        replicates["delta_f1"]
        .dropna()
        .to_numpy() * 100
    )

    point = primary["observed_difference"] * 100
    lower = primary["ci_lower"] * 100
    upper = primary["ci_upper"] * 100

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.hist(
        values,
        bins=60,
        color="#2563eb",
        alpha=0.78,
        edgecolor="white"
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="No improvement"
    )

    ax.axvline(
        point,
        color="#15803d",
        linewidth=2,
        label=f"Observed difference: {point:.2f} pp"
    )

    ax.axvline(
        lower,
        color="#b45309",
        linestyle=":",
        linewidth=2,
        label=f"95% CI: [{lower:.2f}, {upper:.2f}]"
    )

    ax.axvline(
        upper,
        color="#b45309",
        linestyle=":",
        linewidth=2
    )

    ax.set_xlabel(
        "Greedy minus contiguous F1 (percentage points)"
    )

    ax.set_ylabel("Bootstrap replicates")

    ax.set_title(
        "Repository-clustered paired bootstrap distribution"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig, "primary_bootstrap_distribution.png"
    )

    # Figure 2: Budget sensitivity.

    frame = intervals[
        (intervals["reference"] == "contiguous")
        & (intervals["metric"] == "f1")
    ].sort_values("budget")

    forest_plot(
        frame,
        [
            f"{b} window" if b == 1 else f"{b} windows"
            for b in frame["budget"]
        ],
        "Greedy versus contiguous across window budgets",
        "F1 difference (percentage points)",
        "budget_confidence_intervals.png"
    )

    # Figure 3: All selection controls.

    frame = intervals[
        (intervals["budget"] == 8)
        & (intervals["metric"] == "f1")
    ].copy()

    names = {
        "contiguous": "Contiguous",
        "uniform": "Uniform",
        "random_42": "Random (seed 42)",
        "random_123": "Random (seed 123)",
        "random_2026": "Random (seed 2026)"
    }

    forest_plot(
        frame,
        frame["reference"].map(names).tolist(),
        "Eight-window comparison against selection controls",
        "F1 difference (percentage points)",
        "control_confidence_intervals.png"
    )

    # Figure 4: Repository influence.

    frame = influence.head(15).sort_values(
        "change_from_full_delta"
    )

    values = frame["change_from_full_delta"] * 100

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        frame["repo"].str.replace("___", "/", regex=False),
        values,
        color=[
            "#15803d" if v >= 0 else "#b45309"
            for v in values
        ]
    )

    ax.axvline(
        0, color="black", linestyle="--"
    )

    ax.set_xlabel(
        "Change in F1 improvement after repository removal (pp)"
    )

    ax.set_title(
        "Leave-one-repository-out influence analysis"
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig, "repository_influence.png"
    )

    # Figure 5: Absolute leave-one-out improvements.

    frame = influence.sort_values(
        "delta_f1_without_repo"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(
        np.arange(1, len(frame) + 1),
        frame["delta_f1_without_repo"] * 100,
        color="#15803d",
        s=25
    )

    ax.axhline(
        primary["observed_difference"] * 100,
        color="#2563eb",
        linestyle="--",
        label="Full validation cohort"
    )

    ax.axhline(
        0,
        color="black",
        linestyle=":",
        label="No improvement"
    )

    ax.set_xlabel("Repository removal (ordered by F1 difference)")
    ax.set_ylabel("Remaining F1 improvement (pp)")

    ax.set_title(
        "Sensitivity to individual repository removal"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig, "leave_one_repository_out.png"
    )

    # Figure 6: Secondary metric differences.
    # MCC is excluded because it is reported in raw units.

    frame = intervals[
        (intervals["budget"] == 8)
        & (intervals["reference"] == "contiguous")
        & (intervals["metric"] != "mcc")
    ].copy()

    metric_names = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average precision"
    }

    forest_plot(
        frame,
        frame["metric"].map(metric_names).tolist(),
        "Classification and ranking metric differences",
        "Metric difference (percentage points)",
        "secondary_metric_intervals.png"
    )

    assert len(list(FIGURES.glob("*.png"))) == 6

    print("\nE11-D1 FIGURES COMPLETED")


if __name__ == "__main__":
    main()
