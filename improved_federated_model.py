"""
improved_federated_model.py

Step 7: Improved FedAvg Experiment (20 Communication Rounds).
Keeps the exact same ANN architecture, training-only preprocessing, client split,
seed, and hyperparameters as federated_model.py, increasing communication rounds
from 10 to 20. Does not overwrite any original experiment files or results.
Saves all outputs in models/improved_federated_ann.pt and results/improved_fedavg/.
"""

import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from federated_model import (
    BATCH_SIZE,
    DROPOUT_RATE,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    SEED,
    ActivityANN,
    compute_federated_scaler_stats,
    evaluate_model,
    fedavg_aggregate,
    find_dataset_dir,
    set_seed,
    train_local_client,
)


IMPROVED_NUM_ROUNDS = 20


def main() -> None:
    set_seed(SEED)
    dataset_dir = find_dataset_dir()

    models_dir = Path("models")
    results_dir = Path("results")
    improved_dir = results_dir / "improved_fedavg"
    models_dir.mkdir(parents=True, exist_ok=True)
    improved_dir.mkdir(parents=True, exist_ok=True)

    summary_path = Path("client_summary.csv")
    if not summary_path.exists():
        raise FileNotFoundError("Missing 'client_summary.csv'. Run prepare_clients.py first.")

    # 1. Load activity labels (1..6 -> readable names)
    activity_labels_df = pd.read_csv(
        dataset_dir / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"],
    )
    class_names = activity_labels_df["activity_name"].tolist()

    # 2. Load the 21 simulated clients
    client_summary = pd.read_csv(summary_path)
    clients_data = []
    raw_client_X = []
    for _, row in client_summary.iterrows():
        X_k = np.load(row["x_file"]).astype(np.float32)
        y_k = np.load(row["y_file"]).astype(np.int64) - 1
        clients_data.append((row["client_id"], int(row["subject_id"]), X_k, y_k))
        raw_client_X.append(X_k)

    # 3. Load held-out official test set (2,947 records)
    X_test = pd.read_csv(dataset_dir / "test" / "X_test.txt", sep=r"\s+", header=None).to_numpy(
        dtype=np.float32
    )
    y_test = (
        pd.read_csv(dataset_dir / "test" / "y_test.txt", sep=r"\s+", header=None)
        .iloc[:, 0]
        .to_numpy(dtype=np.int64)
        - 1
    )

    # 4. Training-only feature standardization (no test leakage)
    scaler_mean, scaler_scale = compute_federated_scaler_stats(raw_client_X)
    standardized_clients = [
        (cid, sid, ((X_k - scaler_mean) / scaler_scale).astype(np.float32), y_k)
        for cid, sid, X_k, y_k in clients_data
    ]
    X_test_scaled = ((X_test - scaler_mean) / scaler_scale).astype(np.float32)

    input_dim = X_test_scaled.shape[1]
    num_classes = len(class_names)
    total_train_samples = sum(len(y_k) for _, _, _, y_k in standardized_clients)

    print(
        f"Improved FedAvg Settings: rounds={IMPROVED_NUM_ROUNDS}, local_epochs={LOCAL_EPOCHS}, "
        f"batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, dropout={DROPOUT_RATE}, seed={SEED}"
    )
    print(f"Clients: {len(standardized_clients)} | Train samples: {total_train_samples} | Test samples: {len(X_test_scaled)}\n")

    # 5. Run 20-round FedAvg
    device = torch.device("cpu")
    global_model = ActivityANN(input_dim=input_dim, num_classes=num_classes).to(device)
    round_history = []

    print("=== Starting Improved FedAvg (20 Rounds) ===")
    for round_idx in range(1, IMPROVED_NUM_ROUNDS + 1):
        global_state = copy.deepcopy(global_model.state_dict())
        client_updates = []
        weighted_loss_sum = 0.0

        for client_idx, (_, _, X_k, y_k) in enumerate(standardized_clients):
            local_state, local_loss, n_k = train_local_client(
                global_state=global_state,
                X_client=X_k,
                y_client=y_k,
                input_dim=input_dim,
                num_classes=num_classes,
                local_epochs=LOCAL_EPOCHS,
                batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE,
                device=device,
                client_seed=SEED + round_idx * 100 + client_idx,
            )
            client_updates.append((local_state, n_k))
            weighted_loss_sum += local_loss * n_k

        global_model.load_state_dict(fedavg_aggregate(client_updates))

        avg_train_loss = weighted_loss_sum / total_train_samples
        y_pred_round, test_loss_round = evaluate_model(global_model, X_test_scaled, y_test, device)
        test_acc_round = float(accuracy_score(y_test, y_pred_round))

        round_history.append(
            {
                "round": round_idx,
                "train_loss": avg_train_loss,
                "test_loss": test_loss_round,
                "test_accuracy": test_acc_round,
            }
        )
        print(
            f"Round {round_idx:2d}/{IMPROVED_NUM_ROUNDS} | "
            f"Weighted Train Loss: {avg_train_loss:.4f} | "
            f"Global Test Loss: {test_loss_round:.4f} | "
            f"Global Test Accuracy: {test_acc_round:.4f} ({test_acc_round * 100:.2f}%)"
        )

    # 6. Final evaluation
    y_pred_final, final_test_loss = evaluate_model(global_model, X_test_scaled, y_test, device)
    accuracy = float(accuracy_score(y_test, y_pred_final))
    precision_weighted = float(precision_score(y_test, y_pred_final, average="weighted"))
    recall_weighted = float(recall_score(y_test, y_pred_final, average="weighted"))
    f1_weighted = float(f1_score(y_test, y_pred_final, average="weighted"))
    cm = confusion_matrix(y_test, y_pred_final)
    report_text = classification_report(y_test, y_pred_final, target_names=class_names, digits=4)

    print("\n=== Improved FedAvg (20 Rounds) Final Test Results ===")
    print(f"Accuracy            : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted)   : {recall_weighted:.4f}")
    print(f"F1-score (weighted) : {f1_weighted:.4f}\n")
    print(report_text)

    # 7. Save improved model separately
    model_path = models_dir / "improved_federated_ann.pt"
    torch.save(
        {
            "model_state_dict": global_model.state_dict(),
            "input_dim": input_dim,
            "num_classes": num_classes,
            "class_names": class_names,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "seed": SEED,
            "num_rounds": IMPROVED_NUM_ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
        },
        model_path,
    )

    # 8. Save improved metrics & round history inside results/improved_fedavg/
    history_df = pd.DataFrame(round_history)
    history_csv_path = improved_dir / "improved_federated_round_history.csv"
    history_df.to_csv(history_csv_path, index=False)

    metrics_json_path = improved_dir / "improved_federated_metrics.json"
    metrics_payload = {
        "model": "Improved Federated PyTorch ANN - FedAvg (561 -> 128 -> 64 -> 6)",
        "num_clients": len(standardized_clients),
        "num_rounds": IMPROVED_NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT_RATE,
        "seed": SEED,
        "train_samples": int(total_train_samples),
        "test_samples": int(len(X_test_scaled)),
        "accuracy": accuracy,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "final_test_loss": final_test_loss,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "round_history": round_history,
    }
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2))

    metrics_txt_path = improved_dir / "improved_federated_metrics.txt"
    metrics_txt_path.write_text(
        "Improved Federated Learning (FedAvg - 20 Rounds) Test Results\n"
        "=============================================================\n"
        f"Clients             : {len(standardized_clients)}\n"
        f"Communication Rounds: {IMPROVED_NUM_ROUNDS}\n"
        f"Local Epochs/Round  : {LOCAL_EPOCHS}\n"
        f"Batch Size          : {BATCH_SIZE}\n"
        f"Learning Rate       : {LEARNING_RATE}\n"
        f"Accuracy            : {accuracy:.4f} ({accuracy * 100:.2f}%)\n"
        f"Precision (weighted): {precision_weighted:.4f}\n"
        f"Recall (weighted)   : {recall_weighted:.4f}\n"
        f"F1-score (weighted) : {f1_weighted:.4f}\n\n"
        "Per-Round History:\n"
        f"{history_df.to_string(index=False)}\n\n"
        "Classification Report:\n"
        f"{report_text}\n"
        "Confusion Matrix:\n"
        f"{cm}\n"
    )

    # 9. Three-way comparison: Original FedAvg (10r), Improved FedAvg (20r), Centralized ANN
    centralized = json.loads((results_dir / "centralized_metrics.json").read_text())
    orig_fedavg = json.loads((results_dir / "federated_metrics.json").read_text())

    comp_rows = [
        {
            "Model": "Original FedAvg (10 rounds)",
            "Accuracy": round(float(orig_fedavg["accuracy"]), 4),
            "Accuracy (%)": round(float(orig_fedavg["accuracy"]) * 100, 2),
            "Precision (weighted)": round(float(orig_fedavg["precision_weighted"]), 4),
            "Recall (weighted)": round(float(orig_fedavg["recall_weighted"]), 4),
            "F1-score (weighted)": round(float(orig_fedavg["f1_weighted"]), 4),
        },
        {
            "Model": f"Improved FedAvg ({IMPROVED_NUM_ROUNDS} rounds)",
            "Accuracy": round(accuracy, 4),
            "Accuracy (%)": round(accuracy * 100, 2),
            "Precision (weighted)": round(precision_weighted, 4),
            "Recall (weighted)": round(recall_weighted, 4),
            "F1-score (weighted)": round(f1_weighted, 4),
        },
        {
            "Model": "Centralized ANN (25 epochs)",
            "Accuracy": round(float(centralized["accuracy"]), 4),
            "Accuracy (%)": round(float(centralized["accuracy"]) * 100, 2),
            "Precision (weighted)": round(float(centralized["precision_weighted"]), 4),
            "Recall (weighted)": round(float(centralized["recall_weighted"]), 4),
            "F1-score (weighted)": round(float(centralized["f1_weighted"]), 4),
        },
    ]
    comp_df = pd.DataFrame(comp_rows)

    comp_csv_path = improved_dir / "three_way_comparison_table.csv"
    comp_df.to_csv(comp_csv_path, index=False)

    gain_vs_orig_pp = (accuracy - float(orig_fedavg["accuracy"])) * 100
    gap_vs_cent_pp = (accuracy - float(centralized["accuracy"])) * 100

    comp_txt_path = improved_dir / "three_way_comparison_summary.txt"
    comp_txt_path.write_text(
        "Three-Way Comparison: Original FedAvg vs. Improved FedAvg vs. Centralized ANN\n"
        "=============================================================================\n"
        f"{comp_df.to_string(index=False)}\n\n"
        f"Improved FedAvg vs. Original FedAvg : {gain_vs_orig_pp:+.2f} percentage points\n"
        f"Improved FedAvg vs. Centralized ANN : {gap_vs_cent_pp:+.2f} percentage points\n"
    )

    print("=== Three-Way Model Comparison ===")
    print(comp_df.to_string(index=False))
    print(f"\nImproved FedAvg vs. Original FedAvg : {gain_vs_orig_pp:+.2f} pp")
    print(f"Improved FedAvg vs. Centralized ANN : {gap_vs_cent_pp:+.2f} pp")

    # 10. Generate Accuracy-per-Round Graph (20 rounds + baselines)
    rounds = history_df["round"].tolist()
    accs_pct = [a * 100 for a in history_df["test_accuracy"]]
    c_acc_pct = float(centralized["accuracy"]) * 100
    o_acc_pct = float(orig_fedavg["accuracy"]) * 100

    fig_round, ax_round = plt.subplots(figsize=(10.5, 5.5))
    ax_round.plot(
        rounds,
        accs_pct,
        marker="o",
        linewidth=2.2,
        color="#54A24B",
        label=f"Improved FedAvg ({IMPROVED_NUM_ROUNDS} rounds)",
    )
    ax_round.axhline(
        y=c_acc_pct,
        color="#4C78A8",
        linestyle="--",
        linewidth=1.6,
        label=f"Centralized ANN Baseline ({c_acc_pct:.2f}%)",
    )
    ax_round.axhline(
        y=o_acc_pct,
        color="#F58518",
        linestyle=":",
        linewidth=1.8,
        label=f"Original FedAvg - 10 rounds ({o_acc_pct:.2f}%)",
    )

    for r, acc in zip(rounds, accs_pct):
        if r == 1 or r % 2 == 0 or r == IMPROVED_NUM_ROUNDS:
            ax_round.text(r, acc + 0.5, f"{acc:.2f}%", ha="center", va="bottom", fontsize=7.5)

    ax_round.set_title("Improved FedAvg Global Test Accuracy Across 20 Communication Rounds", fontsize=13, pad=12)
    ax_round.set_xlabel("Communication Round", fontsize=11)
    ax_round.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax_round.set_xticks(rounds)
    ax_round.set_ylim(min(accs_pct) - 3, 98)
    ax_round.grid(True, linestyle="--", alpha=0.5)
    ax_round.legend(loc="lower right")
    plt.tight_layout()
    rounds_fig_path = improved_dir / "improved_fedavg_accuracy_rounds.png"
    fig_round.savefig(rounds_fig_path, dpi=150)
    plt.close(fig_round)

    # 11. Generate Confusion Matrix for Improved FedAvg
    fig_cm, ax_cm = plt.subplots(figsize=(8.5, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax_cm, cmap="Blues", values_format="d", colorbar=True)
    ax_cm.set_title(f"Improved FedAvg ({IMPROVED_NUM_ROUNDS} Rounds) - Confusion Matrix", fontsize=12, pad=12)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    cm_fig_path = improved_dir / "improved_federated_confusion_matrix.png"
    fig_cm.savefig(cm_fig_path, dpi=150)
    plt.close(fig_cm)

    # 12. Generate Three-Way Bar Chart
    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    o_vals = [float(orig_fedavg[k]) * 100 for k in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted")]
    i_vals = [accuracy * 100, precision_weighted * 100, recall_weighted * 100, f1_weighted * 100]
    c_vals = [float(centralized[k]) * 100 for k in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted")]

    x = np.arange(len(metric_names))
    w = 0.25
    fig_bar, ax_bar = plt.subplots(figsize=(11, 5.5))
    b1 = ax_bar.bar(x - w, o_vals, width=w, label="Original FedAvg (10 rounds)", color="#F58518", edgecolor="black", linewidth=0.5)
    b2 = ax_bar.bar(x, i_vals, width=w, label=f"Improved FedAvg ({IMPROVED_NUM_ROUNDS} rounds)", color="#54A24B", edgecolor="black", linewidth=0.5)
    b3 = ax_bar.bar(x + w, c_vals, width=w, label="Centralized ANN (25 epochs)", color="#4C78A8", edgecolor="black", linewidth=0.5)

    ax_bar.set_title("Three-Way Performance Comparison: Original FedAvg vs. Improved FedAvg vs. Centralized", fontsize=12, pad=12)
    ax_bar.set_ylabel("Score (%)", fontsize=11)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_names, fontsize=10)
    ax_bar.set_ylim(85, 98)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
    ax_bar.set_axisbelow(True)
    ax_bar.legend()

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    bar_fig_path = improved_dir / "three_way_comparison_bar.png"
    fig_bar.savefig(bar_fig_path, dpi=150)
    plt.close(fig_bar)

    print("\n=== Saved Improved FedAvg Outputs ===")
    print(f"Model                    : {model_path.resolve()}")
    print(f"Round History (CSV)      : {history_csv_path.resolve()}")
    print(f"Metrics (JSON)           : {metrics_json_path.resolve()}")
    print(f"Metrics (TXT)            : {metrics_txt_path.resolve()}")
    print(f"Three-Way Table (CSV)    : {comp_csv_path.resolve()}")
    print(f"Three-Way Summary (TXT)  : {comp_txt_path.resolve()}")
    print(f"Accuracy/Round Graph     : {rounds_fig_path.resolve()}")
    print(f"Confusion Matrix         : {cm_fig_path.resolve()}")
    print(f"Three-Way Bar Chart      : {bar_fig_path.resolve()}")


if __name__ == "__main__":
    main()
