from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "reports/codejit_e11d3_reliability"

FIG = OUT / "figures"

METHODS = [
    "raw",
    "sigmoid",
    "isotonic",
    "window_aware"
]

LABELS = {
    "raw": "Raw",
    "sigmoid": "Sigmoid",
    "isotonic": "Isotonic",
    "window_aware": "Window-aware"
}

COLORS = {
    "raw": "#64748b",
    "sigmoid": "#2563eb",
    "isotonic": "#b45309",
    "window_aware": "#15803d"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "axes.axisbelow": True,
    "savefig.dpi": 300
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
        facecolor="white"
    )

    plt.close(fig)

    print(
        "SAVED |",
        name,
        "|",
        round(path.stat().st_size / 1024, 2),
        "KiB"
    )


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

    metrics = pd.read_csv(
        OUT / "calibration_metrics.csv"
    )

    overall = (
        metrics[metrics["subset"] == "all"]
        .set_index("method")
        .loc[METHODS]
    )

    bins = pd.read_csv(
        OUT / "reliability_bins.csv"
    )

    selective = pd.read_csv(
        OUT / "selective_prediction_metrics.csv"
    )

    selective = selective[
        selective["subset"] == "all"
    ].copy()

    x = np.arange(len(METHODS))

    colors = [COLORS[m] for m in METHODS]

    labels = [LABELS[m] for m in METHODS]

    # Figure 1: Calibration metrics

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4.5)
    )

    specifications = [
        ("brier_score", "Brier score", 1),
        ("log_loss", "Log loss", 1),
        ("ece", "ECE (%)", 100)
    ]

    for ax, (column, title, scale) in zip(
        axes, specifications
    ):

        values = overall[column] * scale

        bars = ax.bar(
            x, values,
            color=colors,
            width=0.68
        )

        ax.set_title(title)

        ax.set_xticks(
            x, labels,
            rotation=25,
            ha="right"
        )

        ax.set_ylim(
            0, values.max() * 1.22
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    fig.suptitle(
        "Calibration performance "
        "(lower is better)"
    )

    save(
        fig,
        "calibration_metric_comparison.png"
    )

    # Figure 2: Reliability diagrams

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 9)
    )

    for ax, method in zip(
        axes.ravel(), METHODS
    ):

        b = bins[
            (bins["method"] == method)
            & (bins["count"] > 0)
        ].sort_values("bin")

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="#94a3b8",
            label="Ideal calibration"
        )

        ax.plot(
            b["mean_probability"],
            b["observed_positive_rate"],
            color=COLORS[method],
            alpha=0.8
        )

        ax.scatter(
            b["mean_probability"],
            b["observed_positive_rate"],
            s=20 + 2 * b["count"],
            color=COLORS[method],
            alpha=0.75
        )

        ax.set_title(
            f"{LABELS[method]} | "
            f"ECE={overall.loc[method, 'ece']:.3f}"
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.set_aspect("equal")

        ax.set_xlabel(
            "Mean predicted positive-label probability"
        )

        ax.set_ylabel(
            "Observed positive-label frequency"
        )

        ax.legend(loc="upper left")

    fig.suptitle(
        "Out-of-fold reliability diagrams\n"
        "Marker area increases with bin population"
    )

    save(fig, "reliability_diagrams.png")

    # Figure 3: Classification trade-offs

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    columns = [
        "precision",
        "recall",
        "f1",
        "false_positive_rate"
    ]

    positions = np.arange(len(columns))

    width = 0.19

    for i, method in enumerate(METHODS):

        values = (
            overall.loc[method, columns]
            .astype(float)
            .to_numpy() * 100
        )

        ax.bar(
            positions + (i - 1.5) * width,
            values,
            width=width,
            color=COLORS[method],
            label=LABELS[method]
        )

    ax.set_xticks(
        positions,
        ["Precision", "Recall", "F1", "FPR"]
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Score (%)")

    ax.set_title(
        "Classification trade-offs after calibration"
    )

    ax.legend(ncol=4)

    save(
        fig,
        "classification_tradeoffs.png"
    )

    # Figure 4: Risk-coverage curves

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    for method in METHODS:

        s = selective[
            (selective["method"] == method)
            & (selective["accepted"] > 0)
        ].sort_values("coverage")

        ax.plot(
            100 * s["coverage"],
            100 * s["selective_risk"],
            marker="o",
            color=COLORS[method],
            label=LABELS[method]
        )

        small = s[s["accepted"] < 10]

        for row in small.itertuples():

            ax.scatter(
                100 * row.coverage,
                100 * row.selective_risk,
                s=90,
                facecolors="none",
                edgecolors=COLORS[method],
                linewidths=1.5
            )

    ax.set_xlabel(
        "Automated decision coverage (%)"
    )

    ax.set_ylabel(
        "Error rate among accepted decisions (%)"
    )

    ax.set_xlim(0, 102)
    ax.set_ylim(0, 105)

    ax.set_title(
        "Selective prediction risk-coverage trade-off"
    )

    ax.legend()

    ax.text(
        0.98, 0.97,
        "Outlined markers: fewer than 10 decisions",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9
    )

    save(fig, "risk_coverage_curves.png")

    # Figure 5: Automated errors

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.8)
    )

    for ax, column, title in [
        (
            axes[0],
            "auto_false_negatives",
            "(a) Automated false negatives"
        ),
        (
            axes[1],
            "auto_false_positives",
            "(b) Automated false positives"
        )
    ]:

        for method in METHODS:

            s = selective[
                selective["method"] == method
            ].sort_values("confidence_threshold")

            ax.plot(
                s["confidence_threshold"],
                s[column],
                marker="o",
                color=COLORS[method],
                label=LABELS[method]
            )

        ax.set_xlabel("Confidence threshold")

        ax.set_ylabel("Number of commits")

        ax.set_title(title)

        ax.set_ylim(bottom=0)

        ax.legend()

    save(fig, "automated_error_analysis.png")

    # Figure 6: Human review workload

    fig, ax = plt.subplots(
        figsize=(8.5, 5)
    )

    for method in METHODS:

        s = selective[
            selective["method"] == method
        ].sort_values("confidence_threshold")

        ax.plot(
            s["confidence_threshold"],
            100 * s["review_rate"],
            marker="o",
            color=COLORS[method],
            label=LABELS[method]
        )

    ax.set_xlabel("Confidence threshold")

    ax.set_ylabel(
        "Commits requiring human review (%)"
    )

    ax.set_ylim(0, 105)

    ax.set_title(
        "Human-review workload under abstention"
    )

    ax.legend()

    save(fig, "human_review_workload.png")

    # Figure 7: Size-conditional calibration

    bands = [
        "<=8 KiB",
        "8-32 KiB",
        "32-128 KiB",
        ">128 KiB"
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    positions = np.arange(len(bands))

    width = 0.19

    for i, method in enumerate(METHODS):

        s = (
            metrics[metrics["method"] == method]
            .set_index("subset")
            .loc[bands]
        )

        ax.bar(
            positions + (i - 1.5) * width,
            s["brier_score"],
            width=width,
            color=COLORS[method],
            label=LABELS[method]
        )

    counts = (
        metrics[metrics["method"] == "raw"]
        .set_index("subset")
        .loc[bands, "commits"]
    )

    ax.set_xticks(
        positions,
        [
            f"{band}\n(n={counts.loc[band]})"
            for band in bands
        ]
    )

    ax.set_ylabel("Brier score")

    ax.set_xlabel("Patch-size band")

    ax.set_title(
        "Calibration reliability by patch size"
    )

    ax.legend(ncol=2)

    save(
        fig,
        "size_conditional_calibration.png"
    )

    assert len(list(FIG.glob("*.png"))) == 7

    print("\nE11-D3 FIGURES COMPLETED")


if __name__ == "__main__":

    main()
