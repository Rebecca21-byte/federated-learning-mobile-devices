"""
generate_final_analysis.py

Step 8: Final Research Analysis.
Reads only the actual saved experimental results from:
- results/centralized_metrics.json
- results/federated_metrics.json
- results/improved_fedavg/improved_federated_metrics.json
- client_summary.csv

Generates all tables, charts, and summary files in results/final_research_results/
without modifying or rerunning any previous experiments.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def per_class_metrics_from_cm(cm: np.ndarray, class_names: list[str], model_label: str) -> list[dict]:
    """Compute exact per-class Precision, Recall, F1-score, and Support from a confusion matrix."""
    rows = []
    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        rows.append(
            {
                "Model": model_label,
                "Activity": name,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-score": round(f1, 4),
                "Support": support,
            }
        )
    return rows


def main() -> None:
    results_dir = Path("results")
    final_dir = results_dir / "final_research_results"
    final_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load actual saved metrics and client summary
    cent = json.loads((results_dir / "centralized_metrics.json").read_text())
    orig = json.loads((results_dir / "federated_metrics.json").read_text())
    impr = json.loads((results_dir / "improved_fedavg" / "improved_federated_metrics.json").read_text())
    client_df = pd.read_csv("client_summary.csv")

    class_names = cent["class_names"]

    # 2. Final comparison table for all three models
    final_comp_rows = [
        {
            "Model": "Centralized ANN",
            "Rounds / Epochs": f"{cent['epochs']} centralized epochs",
            "Accuracy": round(float(cent["accuracy"]), 4),
            "Accuracy (%)": round(float(cent["accuracy"]) * 100, 2),
            "Precision (weighted)": round(float(cent["precision_weighted"]), 4),
            "Recall (weighted)": round(float(cent["recall_weighted"]), 4),
            "F1-score (weighted)": round(float(cent["f1_weighted"]), 4),
            "Diff vs Centralized (pp)": 0.00,
        },
        {
            "Model": "Original FedAvg",
            "Rounds / Epochs": f"{orig['num_rounds']} rounds x {orig['local_epochs']} local epochs",
            "Accuracy": round(float(orig["accuracy"]), 4),
            "Accuracy (%)": round(float(orig["accuracy"]) * 100, 2),
            "Precision (weighted)": round(float(orig["precision_weighted"]), 4),
            "Recall (weighted)": round(float(orig["recall_weighted"]), 4),
            "F1-score (weighted)": round(float(orig["f1_weighted"]), 4),
            "Diff vs Centralized (pp)": round((float(orig["accuracy"]) - float(cent["accuracy"])) * 100, 2),
        },
        {
            "Model": "Improved FedAvg",
            "Rounds / Epochs": f"{impr['num_rounds']} rounds x {impr['local_epochs']} local epochs",
            "Accuracy": round(float(impr["accuracy"]), 4),
            "Accuracy (%)": round(float(impr["accuracy"]) * 100, 2),
            "Precision (weighted)": round(float(impr["precision_weighted"]), 4),
            "Recall (weighted)": round(float(impr["recall_weighted"]), 4),
            "F1-score (weighted)": round(float(impr["f1_weighted"]), 4),
            "Diff vs Centralized (pp)": round((float(impr["accuracy"]) - float(cent["accuracy"])) * 100, 2),
        },
    ]
    final_comp_df = pd.DataFrame(final_comp_rows)
    final_comp_df.to_csv(final_dir / "final_model_comparison.csv", index=False)

    # 3. Accuracy comparison graph
    fig_acc, ax_acc = plt.subplots(figsize=(8.5, 5))
    models = final_comp_df["Model"].tolist()
    accs = final_comp_df["Accuracy (%)"].tolist()
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    bars = ax_acc.bar(models, accs, color=colors, width=0.5, edgecolor="black", linewidth=0.6)
    ax_acc.set_title("Final Test Accuracy Comparison (2,947 Official Test Samples)", fontsize=12.5, pad=12)
    ax_acc.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax_acc.set_ylim(85, 97)
    ax_acc.grid(axis="y", linestyle="--", alpha=0.5)
    ax_acc.set_axisbelow(True)

    for bar, val in zip(bars, accs):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.25,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    fig_acc.savefig(final_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig_acc)

    # 4. FedAvg communication-round accuracy graph (Original 10r + Improved 20r + Centralized ref)
    orig_rounds = [r["round"] for r in orig["round_history"]]
    orig_accs = [r["test_accuracy"] * 100 for r in orig["round_history"]]
    impr_rounds = [r["round"] for r in impr["round_history"]]
    impr_accs = [r["test_accuracy"] * 100 for r in impr["round_history"]]
    c_acc_pct = float(cent["accuracy"]) * 100

    fig_r, ax_r = plt.subplots(figsize=(10.5, 5.5))
    ax_r.plot(
        impr_rounds,
        impr_accs,
        marker="o",
        linewidth=2.2,
        color="#54A24B",
        label="Improved FedAvg (20 rounds)",
    )
    ax_r.plot(
        orig_rounds,
        orig_accs,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#F58518",
        label="Original FedAvg (10 rounds)",
    )
    ax_r.axhline(
        y=c_acc_pct,
        color="#4C78A8",
        linestyle=":",
        linewidth=2.0,
        label=f"Centralized ANN Baseline ({c_acc_pct:.2f}%)",
    )
    ax_r.set_title("FedAvg Test Accuracy Across Communication Rounds", fontsize=13, pad=12)
    ax_r.set_xlabel("Communication Round", fontsize=11)
    ax_r.set_ylabel("Global Test Accuracy (%)", fontsize=11)
    ax_r.set_xticks(impr_rounds)
    ax_r.set_ylim(72, 97)
    ax_r.grid(True, linestyle="--", alpha=0.5)
    ax_r.legend(loc="lower right")
    plt.tight_layout()
    fig_r.savefig(final_dir / "fedavg_communication_rounds_accuracy.png", dpi=150)
    plt.close(fig_r)

    # 5. Confusion matrix comparison (3-panel side-by-side)
    cm_cent = np.array(cent["confusion_matrix"])
    cm_orig = np.array(orig["confusion_matrix"])
    cm_impr = np.array(impr["confusion_matrix"])

    short_labels = ["WALK", "UP", "DOWN", "SIT", "STAND", "LAY"]
    fig_cm, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, cm_mat, title in [
        (axes[0], cm_cent, f"Centralized ANN ({cent['accuracy'] * 100:.2f}%)"),
        (axes[1], cm_orig, f"Original FedAvg - 10r ({orig['accuracy'] * 100:.2f}%)"),
        (axes[2], cm_impr, f"Improved FedAvg - 20r ({impr['accuracy'] * 100:.2f}%)"),
    ]:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_mat, display_labels=short_labels)
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(title, fontsize=11.5, pad=10)
        ax.tick_params(axis="x", rotation=25)

    plt.tight_layout()
    fig_cm.savefig(final_dir / "confusion_matrix_comparison.png", dpi=150)
    plt.close(fig_cm)

    # 6. Per-class precision, recall, and F1-score comparison
    per_class_rows = (
        per_class_metrics_from_cm(cm_cent, class_names, "Centralized ANN")
        + per_class_metrics_from_cm(cm_orig, class_names, "Original FedAvg (10r)")
        + per_class_metrics_from_cm(cm_impr, class_names, "Improved FedAvg (20r)")
    )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(final_dir / "per_class_metrics_comparison.csv", index=False)

    # Per-class F1-score bar chart
    pivot_f1 = per_class_df.pivot(index="Activity", columns="Model", values="F1-score").reindex(class_names)
    col_order = ["Centralized ANN", "Original FedAvg (10r)", "Improved FedAvg (20r)"]
    pivot_f1 = pivot_f1[col_order]

    fig_f1, ax_f1 = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(class_names))
    w = 0.25
    ax_f1.bar(x - w, pivot_f1["Centralized ANN"] * 100, width=w, label="Centralized ANN", color="#4C78A8", edgecolor="black", linewidth=0.5)
    ax_f1.bar(x, pivot_f1["Original FedAvg (10r)"] * 100, width=w, label="Original FedAvg (10r)", color="#F58518", edgecolor="black", linewidth=0.5)
    ax_f1.bar(x + w, pivot_f1["Improved FedAvg (20r)"] * 100, width=w, label="Improved FedAvg (20r)", color="#54A24B", edgecolor="black", linewidth=0.5)
    ax_f1.set_title("Per-Class F1-Score Comparison Across All Three Models", fontsize=12.5, pad=12)
    ax_f1.set_ylabel("F1-score (%)", fontsize=11)
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(class_names, rotation=20, ha="right")
    ax_f1.set_ylim(80, 102)
    ax_f1.grid(axis="y", linestyle="--", alpha=0.5)
    ax_f1.set_axisbelow(True)
    ax_f1.legend()
    plt.tight_layout()
    fig_f1.savefig(final_dir / "per_class_f1_comparison.png", dpi=150)
    plt.close(fig_f1)

    # 7. Training configuration and hyperparameter table
    config_rows = [
        {
            "Setting": "Model Architecture",
            "Centralized ANN": "561 -> 128 -> 64 -> 6 (ReLU)",
            "Original FedAvg": "561 -> 128 -> 64 -> 6 (ReLU)",
            "Improved FedAvg": "561 -> 128 -> 64 -> 6 (ReLU)",
        },
        {
            "Setting": "Dropout Rate",
            "Centralized ANN": "0.2",
            "Original FedAvg": str(orig["dropout"]),
            "Improved FedAvg": str(impr["dropout"]),
        },
        {
            "Setting": "Optimizer & Learning Rate",
            "Centralized ANN": "Adam (lr=0.001)",
            "Original FedAvg": f"Adam (lr={orig['learning_rate']})",
            "Improved FedAvg": f"Adam (lr={impr['learning_rate']})",
        },
        {
            "Setting": "Loss Function",
            "Centralized ANN": "CrossEntropyLoss",
            "Original FedAvg": "CrossEntropyLoss",
            "Improved FedAvg": "CrossEntropyLoss",
        },
        {
            "Setting": "Batch Size",
            "Centralized ANN": "64",
            "Original FedAvg": str(orig["batch_size"]),
            "Improved FedAvg": str(impr["batch_size"]),
        },
        {
            "Setting": "Training Schedule",
            "Centralized ANN": f"{cent['epochs']} epochs (centralized)",
            "Original FedAvg": f"{orig['num_rounds']} rounds x {orig['local_epochs']} local epochs",
            "Improved FedAvg": f"{impr['num_rounds']} rounds x {impr['local_epochs']} local epochs",
        },
        {
            "Setting": "Client Count",
            "Centralized ANN": "1 (pooled 7,352 records)",
            "Original FedAvg": f"{orig['num_clients']} simulated clients",
            "Improved FedAvg": f"{impr['num_clients']} simulated clients",
        },
        {
            "Setting": "Feature Standardization",
            "Centralized ANN": "StandardScaler (train only)",
            "Original FedAvg": "Federated mean/std (train only)",
            "Improved FedAvg": "Federated mean/std (train only)",
        },
        {
            "Setting": "Random Seed",
            "Centralized ANN": str(cent["seed"]),
            "Original FedAvg": str(orig["seed"]),
            "Improved FedAvg": str(impr["seed"]),
        },
    ]
    pd.DataFrame(config_rows).to_csv(final_dir / "training_configuration_table.csv", index=False)

    # 8. Dataset and client distribution summary
    client_summary_stats = {
        "Total Dataset Samples": int(cent["train_samples"] + cent["test_samples"]),
        "Training Samples": int(cent["train_samples"]),
        "Testing Samples (Held Out)": int(cent["test_samples"]),
        "Input Features": 561,
        "Activity Classes": len(class_names),
        "Training Participants (Clients)": int(len(client_df)),
        "Testing Participants (Held Out)": 9,
        "Min Records per Client": int(client_df["num_records"].min()),
        "Max Records per Client": int(client_df["num_records"].max()),
        "Mean Records per Client": round(float(client_df["num_records"].mean()), 2),
        "Clients Missing Any Activity Class": 0,
    }
    pd.DataFrame(
        [{"Property": k, "Value": v} for k, v in client_summary_stats.items()]
    ).to_csv(final_dir / "dataset_and_client_summary.csv", index=False)

    print("Generated all final tables and charts in:", final_dir.resolve())


if __name__ == "__main__":
    main()
