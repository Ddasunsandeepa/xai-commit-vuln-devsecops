from pathlib import Path
import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "reports/codejit_e11d4_security_policy"

FIG = OUT / "figures"

METHODS = [
    "raw",
    "sigmoid",
    "isotonic",
    "window_aware"
]

NAMES = {
    "raw": "Raw",
    "sigmoid": "Sigmoid",
    "isotonic": "Isotonic",
    "window_aware": "Window-aware"
}

COLORS = {
    "raw": "#334155",
    "sigmoid": "#2563eb",
    "isotonic": "#d97706",
    "window_aware": "#059669"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.dpi": 120,
    "savefig.dpi": 300
})


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save(fig, name):

    path = FIG / name

    assert not path.exists()

    fig.tight_layout()

    fig.savefig(
        path,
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

    for name, digest in summary[
        "output_fingerprints"
    ].items():

        assert sha256_file(
            OUT / name
        ) == digest

    bootstrap = pd.read_csv(
        OUT / "bootstrap_intervals.csv"
    )

    matched = pd.read_csv(
        OUT / "coverage_matched_metrics.csv"
    )

    policies = pd.read_csv(
        OUT / "security_policy_metrics.csv"
    )

    visibility = pd.read_csv(
        OUT / "visibility_gate_comparison.csv"
    )

    FIG.mkdir(
        parents=True,
        exist_ok=False
    )

    # Figure 1: Primary calibration uncertainty

    fig, ax = plt.subplots(figsize=(8, 4.5))

    brier = bootstrap[
        bootstrap["metric"] == "brier_score"
    ]

    for i, row in enumerate(
        brier.itertuples()
    ):

        ax.errorbar(
            row.difference,
            i,
            xerr=[
                [row.difference - row.ci_lower],
                [row.ci_upper - row.difference]
            ],
            fmt="o",
            color=COLORS[row.method],
            capsize=5,
            markersize=7
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(
        range(len(brier)),
        [
            NAMES[m]
            for m in brier["method"]
        ]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Brier score difference (calibrated - raw)"
    )

    ax.set_title(
        "Paired calibration uncertainty"
    )

    ax.grid(axis="x", alpha=0.2)

    save(
        fig,
        "brier_bootstrap_intervals.png"
    )

    # Figure 2: Classification trade-offs

    metrics = [
        "f1",
        "recall",
        "false_positive_rate"
    ]

    labels = [
        "F1",
        "Recall",
        "False-positive rate"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(metrics))

    width = 0.19

    for i, method in enumerate(METHODS):

        values = []

        for metric in metrics:

            rows = bootstrap[
                bootstrap["metric"] == metric
            ]

            value = (
                rows.iloc[0]["raw_value"]
                if method == "raw"
                else rows[
                    rows["method"] == method
                ].iloc[0]["method_value"]
            )

            values.append(value * 100)

        ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=NAMES[method],
            color=COLORS[method]
        )

    ax.set_xticks(x, labels)

    ax.set_ylim(0, 100)

    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        "Classification trade-offs at threshold 0.5"
    )

    ax.legend(frameon=False)

    ax.grid(axis="y", alpha=0.2)

    save(
        fig,
        "calibration_classification_tradeoffs.png"
    )

    # Figure 3: Coverage-matched selective risk

    fig, ax = plt.subplots(figsize=(8, 5))

    for method in METHODS:

        frame = matched[
            matched["method"] == method
        ].sort_values("actual_coverage")

        ax.plot(
            frame["actual_coverage"] * 100,
            frame["selective_risk"] * 100,
            marker="o",
            label=NAMES[method],
            color=COLORS[method]
        )

    ax.set_xlabel("Automated coverage (%)")

    ax.set_ylabel("Selective risk (%)")

    ax.set_title(
        "Coverage-matched selective prediction"
    )

    ax.legend(frameon=False)

    ax.grid(alpha=0.2)

    save(
        fig,
        "coverage_matched_selective_risk.png"
    )

    # Figure 4: Security-sensitive errors

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for method in METHODS:

        frame = matched[
            matched["method"] == method
        ].sort_values("actual_coverage")

        for ax, column, title in zip(
            axes,
            [
                "expected_false_negatives",
                "expected_false_positives"
            ],
            [
                "Accepted false negatives",
                "Accepted false positives"
            ]
        ):

            ax.plot(
                frame["actual_coverage"] * 100,
                frame[column],
                marker="o",
                label=NAMES[method],
                color=COLORS[method]
            )

            ax.set_title(title)

            ax.set_xlabel(
                "Automated coverage (%)"
            )

            ax.set_ylabel("Expected count")

            ax.grid(alpha=0.2)

    axes[0].legend(frameon=False)

    save(
        fig,
        "coverage_matched_security_errors.png"
    )

    # Figure 5: Illustrative decision workload

    fixed = policies[
        (policies["subset"] == "all")
        & np.isclose(
            policies["low_threshold"], 0.20
        )
        & np.isclose(
            policies["high_threshold"], 0.80
        )
        & (
            policies["visibility_feature"] == "none"
        )
    ].set_index("method").loc[METHODS]

    fig, ax = plt.subplots(figsize=(9, 5))

    bottom = np.zeros(len(METHODS))

    for column, label, color in [
        (
            "low_risk_advisories",
            "Low-risk advisory",
            "#16a34a"
        ),
        (
            "human_review",
            "Human review",
            "#d97706"
        ),
        (
            "elevated_risk_alerts",
            "Elevated-risk alert",
            "#dc2626"
        )
    ]:

        values = fixed[column].to_numpy()

        ax.bar(
            [NAMES[m] for m in METHODS],
            values,
            bottom=bottom,
            label=label,
            color=color
        )

        for i, value in enumerate(values):

            if value > 0:

                ax.text(
                    i,
                    bottom[i] + value / 2,
                    str(value),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold"
                )

        bottom += values

    ax.set_ylabel("Commits")

    ax.set_title(
        "Illustrative asymmetric policy (0.20 / 0.80)"
    )

    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3
    )

    save(
        fig,
        "asymmetric_policy_workload.png"
    )

    # Figure 6: Visibility gate effects

    complete = visibility[
        (visibility["subset"] == "all")
        & (
            visibility["visibility_feature"]
            == "complete_line_coverage_greedy"
        )
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9)
    )

    for ax, method in zip(
        axes.ravel(),
        METHODS
    ):

        frame = complete[
            complete["method"] == method
        ]

        # Gate effects are independent of the
        # alert threshold under this policy.
        frame = frame[
            np.isclose(
                frame["high_threshold"], 0.80
            )
        ]

        for minimum, group in frame.groupby(
            "minimum_visibility"
        ):

            group = group.sort_values(
                "low_threshold"
            )

            ax.plot(
                group["low_threshold"],
                group["additional_reviews"],
                marker="o",
                label=f"{minimum:.0%}"
            )

        ax.set_title(NAMES[method])

        ax.set_xlabel("Low-risk threshold")

        ax.set_ylabel("Additional reviews")

        ax.set_ylim(bottom=0)

        ax.grid(alpha=0.2)

    axes[0, 0].legend(
        title="Minimum visibility",
        frameon=False
    )

    save(
        fig,
        "visibility_gate_effects.png"
    )

    assert len(list(FIG.glob("*.png"))) == 6

    print("\nE11-D4 FIGURES COMPLETED")


if __name__ == "__main__":

    main()
