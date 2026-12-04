"""
compare_models.py

Step 6: Compare Centralized ANN Baseline and Federated ANN (FedAvg).
Loads actual saved metrics from results/centralized_metrics.json and
results/federated_metrics.json without retraining or modifying any results.
Generates a comparison table and visualizations inside results/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    results_dir = Path("results")
    centralized_path = results_dir / "centralized_metrics.json"
    federated_path = results_dir / "federated_metrics.json"

    if not centralized_path.exists():
        raise FileNotFoundError(f"Missing {centralized_path}. Run centralized_model.py first.")
    if not federated_path.exists():
        raise FileNotFoundError(f"Missing {federated_path}. Run federated_model.py first.")

    # 1. Load actual saved metrics from both experiments
    centralized = json.loads(centralized_path.read_text())
    federated = json.loads(federated_path.read_text())

    # 2. Build comparison table for Accuracy, Precision, Recall, and F1-score
    metrics_info = [
        ("Accuracy", "accuracy"),
        ("Precision (weighted)", "precision_weighted"),
        ("Recall (weighted)", "recall_weighted"),
        ("F1-score (weighted)", "f1_weighted"),
    ]

    rows = []
    for label, key in metrics_info:
        c_val = float(centralized[key])
        f_val = float(federated[key])
        diff = f_val - c_val
        rows.append(
            {
                "Metric": label,
                "Centralized ANN": round(c_val, 4),
                "Federated ANN (FedAvg)": round(f_val, 4),
                "Difference (FedAvg - Centralized)": round(diff, 4),
                "Difference (Percentage Points)": round(diff * 100, 2),
            }
        )

    comparison_df = pd.DataFrame(rows)
    acc_diff_pp = (float(federated["accuracy"]) - float(centralized["accuracy"])) * 100

    # 3. Save comparison table (CSV and TXT) inside results/
    table_csv_path = results_dir / "model_comparison_table.csv"
    comparison_df.to_csv(table_csv_path, index=False)

    table_txt_path = results_dir / "model_comparison_summary.txt"
    table_txt_path.write_text(
        "Centralized ANN vs. Federated ANN (FedAvg) Comparison\n"
        "=====================================================\n"
        f"Test Samples                 : {centralized['test_samples']}\n"
        f"Centralized Accuracy         : {centralized['accuracy'] * 100:.2f}%\n"
        f"Federated (FedAvg) Accuracy  : {federated['accuracy'] * 100:.2f}%\n"
        f"Accuracy Difference          : {acc_diff_pp:+.2f} percentage points\n\n"
        "Comparison Table:\n"
        f"{comparison_df.to_string(index=False)}\n"
    )

    print("=== Centralized ANN vs. Federated ANN (FedAvg) ===")
    print(comparison_df.to_string(index=False))
    print(
        f"\nAccuracy difference: {acc_diff_pp:+.2f} percentage points "
        f"({federated['accuracy'] * 100:.2f}% vs. {centralized['accuracy'] * 100:.2f}%)\n"
    )

    # 4. Generate Bar Chart comparing Accuracy, Precision, Recall, F1-score
    metric_labels = [row["Metric"].replace(" (weighted)", "") for row in rows]
    c_scores_pct = [float(centralized[key]) * 100 for _, key in metrics_info]
    f_scores_pct = [float(federated[key]) * 100 for _, key in metrics_info]

    x = np.arange(len(metric_labels))
    bar_width = 0.35

    fig_bar, ax_bar = plt.subplots(figsize=(10, 5.5))
    bars_c = ax_bar.bar(
        x - bar_width / 2,
        c_scores_pct,
        width=bar_width,
        label="Centralized ANN (25 epochs)",
        color="#4C78A8",
        edgecolor="black",
        linewidth=0.5,
    )
    bars_f = ax_bar.bar(
        x + bar_width / 2,
        f_scores_pct,
        width=bar_width,
        label=f"Federated ANN - FedAvg ({federated['num_rounds']} rounds)",
        color="#54A24B",
        edgecolor="black",
        linewidth=0.5,
    )

    ax_bar.set_title("Centralized ANN vs. Federated ANN (FedAvg) Performance", fontsize=13, pad=12)
    ax_bar.set_ylabel("Score (%)", fontsize=11)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_labels, fontsize=10)
    ax_bar.set_ylim(80, 100)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
    ax_bar.set_axisbelow(True)
    ax_bar.legend()

    for bars in (bars_c, bars_f):
        for bar in bars:
            height = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.3,
                f"{height:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    bar_chart_path = results_dir / "model_comparison_bar.png"
    fig_bar.savefig(bar_chart_path, dpi=150)
    plt.close(fig_bar)

    # 5. Generate Graph showing FedAvg Accuracy across Communication Rounds
    round_history = federated["round_history"]
    rounds = [entry["round"] for entry in round_history]
    round_accs_pct = [entry["test_accuracy"] * 100 for entry in round_history]
    c_acc_pct = float(centralized["accuracy"]) * 100

    fig_round, ax_round = plt.subplots(figsize=(9.5, 5))
    ax_round.plot(
        rounds,
        round_accs_pct,
        marker="o",
        linewidth=2.2,
        color="#54A24B",
        label="FedAvg Global Test Accuracy",
    )
    ax_round.axhline(
        y=c_acc_pct,
        color="#4C78A8",
        linestyle="--",
        linewidth=1.8,
        label=f"Centralized ANN Baseline ({c_acc_pct:.2f}%)",
    )

    for r, acc in zip(rounds, round_accs_pct):
        ax_round.text(r, acc + 0.6, f"{acc:.2f}%", ha="center", va="bottom", fontsize=8)

    ax_round.set_title("FedAvg Global Test Accuracy Across Communication Rounds", fontsize=13, pad=12)
    ax_round.set_xlabel("Communication Round", fontsize=11)
    ax_round.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax_round.set_xticks(rounds)
    ax_round.set_ylim(min(round_accs_pct) - 3, 98)
    ax_round.grid(True, linestyle="--", alpha=0.5)
    ax_round.legend(loc="lower right")

    plt.tight_layout()
    rounds_chart_path = results_dir / "fedavg_accuracy_rounds.png"
    fig_round.savefig(rounds_chart_path, dpi=150)
    plt.close(fig_round)

    print("=== Saved Comparison Outputs ===")
    print(f"Comparison Table (CSV) : {table_csv_path.resolve()}")
    print(f"Comparison Table (TXT) : {table_txt_path.resolve()}")
    print(f"Bar Chart              : {bar_chart_path.resolve()}")
    print(f"Rounds Accuracy Graph  : {rounds_chart_path.resolve()}")


if __name__ == "__main__":
    main()
