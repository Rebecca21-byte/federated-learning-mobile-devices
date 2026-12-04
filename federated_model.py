"""
federated_model.py

Step 5: Federated Learning (FedAvg) for Human Activity Recognition.
Simulates 21 mobile clients (one per training participant) using the exact
same PyTorch ANN architecture and preprocessing style as centralized_model.py.
Evaluates the aggregated global model on the 2,947 official testing records
and compares results against the centralized baseline.

Note: This is a simulated Federated Learning experiment. It does not implement
formal differential privacy or secure aggregation.
"""

import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset


# Hyperparameters (kept consistent with centralized_model.py where applicable)
SEED = 42
NUM_ROUNDS = 10
LOCAL_EPOCHS = 2
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.2


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds so Federated Learning results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_dataset_dir() -> Path:
    """Locate the UCI HAR Dataset directory."""
    candidates = [
        Path("dataset/UCI HAR Dataset"),
        Path("UCI HAR Dataset"),
        Path("."),
    ]
    for path in candidates:
        if (path / "train" / "X_train.txt").exists() and (path / "test" / "X_test.txt").exists():
            return path.resolve()
    raise FileNotFoundError(
        "Could not find 'train/X_train.txt' and 'test/X_test.txt'. "
        "Run this script from inside 'UCI HAR Dataset/' or its parent project folder."
    )


class ActivityANN(nn.Module):
    """Same Artificial Neural Network architecture as centralized_model.py."""

    def __init__(self, input_dim: int = 561, num_classes: int = 6) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def compute_federated_scaler_stats(client_X_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute global feature mean and standard deviation across clients using
    only summary statistics (count, sum, sum of squares) without pooling raw
    client data or touching the test set.
    """
    total_count = 0
    feature_dim = client_X_list[0].shape[1]
    total_sum = np.zeros(feature_dim, dtype=np.float64)
    total_sq_sum = np.zeros(feature_dim, dtype=np.float64)

    for X_k in client_X_list:
        X_k64 = X_k.astype(np.float64)
        total_count += X_k64.shape[0]
        total_sum += X_k64.sum(axis=0)
        total_sq_sum += np.square(X_k64).sum(axis=0)

    mean = total_sum / total_count
    variance = np.maximum((total_sq_sum / total_count) - np.square(mean), 0.0)
    scale = np.sqrt(variance)
    scale = np.where(scale == 0.0, 1.0, scale)
    return mean, scale


def train_local_client(
    global_state: dict,
    X_client: np.ndarray,
    y_client: np.ndarray,
    input_dim: int,
    num_classes: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    client_seed: int,
) -> tuple[dict, float, int]:
    """Train a local copy of the global model on one client's private data."""
    local_model = ActivityANN(input_dim=input_dim, num_classes=num_classes).to(device)
    local_model.load_state_dict(copy.deepcopy(global_state))

    dataset = TensorDataset(
        torch.from_numpy(X_client),
        torch.from_numpy(y_client),
    )
    generator = torch.Generator().manual_seed(client_seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(local_model.parameters(), lr=learning_rate)

    local_model.train()
    total_loss = 0.0
    total_batches_samples = 0

    for _ in range(local_epochs):
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = local_model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_X.size(0)
            total_batches_samples += batch_X.size(0)

    avg_local_loss = total_loss / total_batches_samples
    return local_model.state_dict(), avg_local_loss, len(dataset)


def fedavg_aggregate(client_updates: list[tuple[dict, int]]) -> dict:
    """
    Aggregate client model parameters using sample-count-weighted averaging (FedAvg):
    w_global = sum((n_k / N) * w_k)
    """
    total_samples = sum(n_k for _, n_k in client_updates)
    aggregated_state = copy.deepcopy(client_updates[0][0])

    for key in aggregated_state.keys():
        aggregated_state[key] = torch.zeros_like(aggregated_state[key], dtype=torch.float32)
        for local_state, n_k in client_updates:
            weight = n_k / total_samples
            aggregated_state[key] += local_state[key].float() * weight

    return aggregated_state


def evaluate_model(
    model: nn.Module,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Evaluate the global model on the held-out official testing dataset."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X_test_scaled).to(device)
        y_tensor = torch.from_numpy(y_test).to(device)
        logits = model(X_tensor)
        test_loss = float(criterion(logits, y_tensor).item())
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()
    return y_pred, test_loss


def main() -> None:
    set_seed(SEED)
    dataset_dir = find_dataset_dir()

    models_dir = Path("models")
    results_dir = Path("results")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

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

    # 2. Load the 21 simulated clients from data/clients/
    client_summary = pd.read_csv(summary_path)
    clients_data = []
    raw_client_X = []

    for _, row in client_summary.iterrows():
        X_k = np.load(row["x_file"]).astype(np.float32)
        y_k = np.load(row["y_file"]).astype(np.int64) - 1  # Convert 1..6 -> 0..5
        clients_data.append((row["client_id"], int(row["subject_id"]), X_k, y_k))
        raw_client_X.append(X_k)

    # 3. Load the official testing dataset (2,947 records, kept completely separate)
    X_test = pd.read_csv(dataset_dir / "test" / "X_test.txt", sep=r"\s+", header=None).to_numpy(
        dtype=np.float32
    )
    y_test = (
        pd.read_csv(dataset_dir / "test" / "y_test.txt", sep=r"\s+", header=None)
        .iloc[:, 0]
        .to_numpy(dtype=np.int64)
        - 1
    )

    # 4. Standardize features consistently with centralized baseline (no test leakage)
    scaler_mean, scaler_scale = compute_federated_scaler_stats(raw_client_X)
    standardized_clients = []
    for client_id, subject_id, X_k, y_k in clients_data:
        X_k_scaled = ((X_k - scaler_mean) / scaler_scale).astype(np.float32)
        standardized_clients.append((client_id, subject_id, X_k_scaled, y_k))

    X_test_scaled = ((X_test - scaler_mean) / scaler_scale).astype(np.float32)

    input_dim = X_test_scaled.shape[1]
    num_classes = len(class_names)
    total_train_samples = sum(len(y_k) for _, _, _, y_k in standardized_clients)

    print(f"Loaded {len(standardized_clients)} simulated clients ({total_train_samples} total training samples).")
    print(f"Held-out official test set: {len(X_test_scaled)} samples | Features: {input_dim} | Classes: {num_classes}")
    print(
        f"FedAvg Hyperparameters: rounds={NUM_ROUNDS}, local_epochs={LOCAL_EPOCHS}, "
        f"batch_size={BATCH_SIZE}, lr={LEARNING_RATE}, dropout={DROPOUT_RATE}, seed={SEED}\n"
    )

    # 5. Initialize global model on central server
    device = torch.device("cpu")
    global_model = ActivityANN(input_dim=input_dim, num_classes=num_classes).to(device)

    round_history = []
    print("=== Starting Federated Learning (FedAvg) ===")

    for round_idx in range(1, NUM_ROUNDS + 1):
        global_state = copy.deepcopy(global_model.state_dict())
        client_updates = []
        weighted_loss_sum = 0.0

        # Server broadcasts global_state to all 21 clients; each trains locally
        for client_idx, (client_id, subject_id, X_k, y_k) in enumerate(standardized_clients):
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

        # Central server aggregates local weights via sample-count-weighted FedAvg
        new_global_state = fedavg_aggregate(client_updates)
        global_model.load_state_dict(new_global_state)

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
            f"Round {round_idx:2d}/{NUM_ROUNDS} | "
            f"Weighted Train Loss: {avg_train_loss:.4f} | "
            f"Global Test Loss: {test_loss_round:.4f} | "
            f"Global Test Accuracy: {test_acc_round:.4f} ({test_acc_round * 100:.2f}%)"
        )

    # 6. Final evaluation of global model on the 2,947 official testing samples
    y_pred_final, final_test_loss = evaluate_model(global_model, X_test_scaled, y_test, device)
    accuracy = float(accuracy_score(y_test, y_pred_final))
    precision_weighted = float(precision_score(y_test, y_pred_final, average="weighted"))
    recall_weighted = float(recall_score(y_test, y_pred_final, average="weighted"))
    f1_weighted = float(f1_score(y_test, y_pred_final, average="weighted"))
    cm = confusion_matrix(y_test, y_pred_final)
    report_text = classification_report(y_test, y_pred_final, target_names=class_names, digits=4)

    print("\n=== Final FedAvg Global Model Test Results (2,947 samples) ===")
    print(f"Accuracy            : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted)   : {recall_weighted:.4f}")
    print(f"F1-score (weighted) : {f1_weighted:.4f}\n")
    print("Per-Class Classification Report:")
    print(report_text)
    print("Confusion Matrix (rows = true, cols = predicted):")
    print(cm)

    # 7. Compare against Centralized ANN Baseline
    centralized_metrics_path = results_dir / "centralized_metrics.json"
    centralized_metrics = None
    if centralized_metrics_path.exists():
        centralized_metrics = json.loads(centralized_metrics_path.read_text())
        c_acc = centralized_metrics["accuracy"]
        c_prec = centralized_metrics["precision_weighted"]
        c_rec = centralized_metrics["recall_weighted"]
        c_f1 = centralized_metrics["f1_weighted"]

        print("\n=== Comparison: Centralized ANN vs. Federated Learning (FedAvg) ===")
        print(f"Accuracy  -> Centralized: {c_acc:.4f} ({c_acc * 100:.2f}%) | FedAvg: {accuracy:.4f} ({accuracy * 100:.2f}%) | Diff: {(accuracy - c_acc) * 100:+.2f}%")
        print(f"Precision -> Centralized: {c_prec:.4f} | FedAvg: {precision_weighted:.4f} | Diff: {precision_weighted - c_prec:+.4f}")
        print(f"Recall    -> Centralized: {c_rec:.4f} | FedAvg: {recall_weighted:.4f} | Diff: {recall_weighted - c_rec:+.4f}")
        print(f"F1-score  -> Centralized: {c_f1:.4f} | FedAvg: {f1_weighted:.4f} | Diff: {f1_weighted - c_f1:+.4f}")

    # 8. Save final global model
    model_path = models_dir / "federated_ann.pt"
    torch.save(
        {
            "model_state_dict": global_model.state_dict(),
            "input_dim": input_dim,
            "num_classes": num_classes,
            "class_names": class_names,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "seed": SEED,
            "num_rounds": NUM_ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
        },
        model_path,
    )

    # 9. Save round history CSV and metrics in JSON & TXT formats
    history_df = pd.DataFrame(round_history)
    history_csv_path = results_dir / "federated_round_history.csv"
    history_df.to_csv(history_csv_path, index=False)

    metrics_json_path = results_dir / "federated_metrics.json"
    metrics_payload = {
        "model": "Federated PyTorch ANN - FedAvg (561 -> 128 -> 64 -> 6)",
        "num_clients": len(standardized_clients),
        "num_rounds": NUM_ROUNDS,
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

    comparison_text = ""
    if centralized_metrics is not None:
        c_acc = centralized_metrics["accuracy"]
        comparison_text = (
            "\nComparison with Centralized ANN Baseline:\n"
            f"Centralized Accuracy : {c_acc:.4f} ({c_acc * 100:.2f}%)\n"
            f"FedAvg Accuracy      : {accuracy:.4f} ({accuracy * 100:.2f}%)\n"
            f"Difference           : {(accuracy - c_acc) * 100:+.2f} percentage points\n"
        )

    metrics_txt_path = results_dir / "federated_metrics.txt"
    metrics_txt_path.write_text(
        "Federated Learning (FedAvg) Test Results (UCI HAR)\n"
        "==================================================\n"
        f"Clients             : {len(standardized_clients)}\n"
        f"Communication Rounds: {NUM_ROUNDS}\n"
        f"Local Epochs/Round  : {LOCAL_EPOCHS}\n"
        f"Batch Size          : {BATCH_SIZE}\n"
        f"Learning Rate       : {LEARNING_RATE}\n"
        f"Train samples       : {total_train_samples}\n"
        f"Test samples        : {len(X_test_scaled)}\n"
        f"Accuracy            : {accuracy:.4f} ({accuracy * 100:.2f}%)\n"
        f"Precision (weighted): {precision_weighted:.4f}\n"
        f"Recall (weighted)   : {recall_weighted:.4f}\n"
        f"F1-score (weighted) : {f1_weighted:.4f}\n"
        f"{comparison_text}\n"
        "Per-Round History:\n"
        f"{history_df.to_string(index=False)}\n\n"
        "Classification Report:\n"
        f"{report_text}\n"
        "Confusion Matrix:\n"
        f"{cm}\n"
    )

    # 10. Generate Confusion Matrix visualization
    fig_cm, ax_cm = plt.subplots(figsize=(8.5, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax_cm, cmap="Blues", values_format="d", colorbar=True)
    ax_cm.set_title("Federated Learning (FedAvg) - Confusion Matrix (Test Set)", fontsize=12, pad=12)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    cm_fig_path = results_dir / "federated_confusion_matrix.png"
    fig_cm.savefig(cm_fig_path, dpi=150)
    plt.close(fig_cm)

    # 11. Generate Communication Round Performance graph (Accuracy & Training Loss)
    fig_perf, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(13, 5))
    rounds = history_df["round"].tolist()
    accs_pct = [a * 100 for a in history_df["test_accuracy"]]
    losses = history_df["train_loss"].tolist()

    ax_acc.plot(rounds, accs_pct, marker="o", linewidth=2, color="#4C78A8", label="FedAvg Global Test Accuracy")
    if centralized_metrics is not None:
        c_acc_pct = centralized_metrics["accuracy"] * 100
        ax_acc.axhline(
            y=c_acc_pct,
            color="#E45756",
            linestyle="--",
            linewidth=1.5,
            label=f"Centralized Baseline ({c_acc_pct:.2f}%)",
        )
    ax_acc.set_title("Global Test Accuracy per Communication Round", fontsize=12)
    ax_acc.set_xlabel("Communication Round", fontsize=10)
    ax_acc.set_ylabel("Test Accuracy (%)", fontsize=10)
    ax_acc.set_xticks(rounds)
    ax_acc.grid(True, linestyle="--", alpha=0.5)
    ax_acc.legend()

    ax_loss.plot(rounds, losses, marker="s", linewidth=2, color="#F58518", label="Weighted Client Train Loss")
    ax_loss.set_title("Average Client Training Loss per Round", fontsize=12)
    ax_loss.set_xlabel("Communication Round", fontsize=10)
    ax_loss.set_ylabel("Cross-Entropy Loss", fontsize=10)
    ax_loss.set_xticks(rounds)
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    ax_loss.legend()

    plt.tight_layout()
    perf_fig_path = results_dir / "federated_round_performance.png"
    fig_perf.savefig(perf_fig_path, dpi=150)
    plt.close(fig_perf)

    print("\n=== Saved Artifacts ===")
    print(f"Global Model         : {model_path.resolve()}")
    print(f"Round History (CSV)  : {history_csv_path.resolve()}")
    print(f"Metrics (JSON)       : {metrics_json_path.resolve()}")
    print(f"Metrics (Text)       : {metrics_txt_path.resolve()}")
    print(f"Confusion Matrix     : {cm_fig_path.resolve()}")
    print(f"Round Performance    : {perf_fig_path.resolve()}")


if __name__ == "__main__":
    main()
