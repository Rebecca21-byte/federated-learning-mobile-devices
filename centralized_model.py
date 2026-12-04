"""
centralized_model.py

Step 4: Centralized Machine Learning Baseline Model (PyTorch ANN).
Trains a simple Artificial Neural Network on all 7,352 official UCI HAR
training records together and evaluates it on the 2,947 official testing records.
Does not modify the original dataset or start Federated Learning yet.
"""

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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds so training results are reproducible."""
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
    """Simple Artificial Neural Network for 6-class Human Activity Recognition."""

    def __init__(self, input_dim: int = 561, num_classes: int = 6) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def main() -> None:
    set_seed(SEED)
    dataset_dir = find_dataset_dir()

    models_dir = Path("models")
    results_dir = Path("results")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load activity labels (1..6 -> readable names)
    activity_labels_df = pd.read_csv(
        dataset_dir / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"],
    )
    class_names = activity_labels_df["activity_name"].tolist()

    # 2. Load official training and testing datasets
    X_train = pd.read_csv(dataset_dir / "train" / "X_train.txt", sep=r"\s+", header=None).to_numpy(
        dtype=np.float32
    )
    y_train = (
        pd.read_csv(dataset_dir / "train" / "y_train.txt", sep=r"\s+", header=None)
        .iloc[:, 0]
        .to_numpy(dtype=np.int64)
        - 1  # Convert labels 1..6 -> 0..5 for PyTorch CrossEntropyLoss
    )

    X_test = pd.read_csv(dataset_dir / "test" / "X_test.txt", sep=r"\s+", header=None).to_numpy(
        dtype=np.float32
    )
    y_test = (
        pd.read_csv(dataset_dir / "test" / "y_test.txt", sep=r"\s+", header=None)
        .iloc[:, 0]
        .to_numpy(dtype=np.int64)
        - 1
    )

    print(f"Training samples : {X_train.shape[0]} | Features: {X_train.shape[1]}")
    print(f"Testing samples  : {X_test.shape[0]} | Classes : {len(class_names)}\n")

    # 3. Standardize features WITHOUT data leakage:
    #    fit_transform ONLY on X_train, then transform X_test using train mean/std.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # 4. Prepare PyTorch DataLoader for mini-batch training
    train_dataset = TensorDataset(
        torch.from_numpy(X_train_scaled),
        torch.from_numpy(y_train),
    )
    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        generator=train_generator,
    )

    # 5. Initialize ANN model, loss function, and optimizer
    device = torch.device("cpu")
    model = ActivityANN(input_dim=X_train.shape[1], num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 6. Train the centralized ANN
    epochs = 25
    print("=== Training Centralized ANN ===")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_X.size(0)

        epoch_loss = running_loss / len(train_dataset)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} - Training Loss: {epoch_loss:.4f}")

    # 7. Evaluate on the 2,947 official testing records
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.from_numpy(X_test_scaled).to(device)
        logits = model(X_test_tensor)
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted"))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted"))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred)
    report_text = classification_report(y_test, y_pred, target_names=class_names, digits=4)

    print("\n=== Centralized Baseline Test Results (2,947 samples) ===")
    print(f"Accuracy           : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted)   : {recall_weighted:.4f}")
    print(f"F1-score (weighted) : {f1_weighted:.4f}\n")
    print("Per-Class Classification Report:")
    print(report_text)
    print("Confusion Matrix (rows = true, cols = predicted):")
    print(cm)

    # 8. Save the trained model (and scaler parameters) inside models/
    model_path = models_dir / "centralized_ann.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X_train.shape[1],
            "num_classes": len(class_names),
            "class_names": class_names,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "seed": SEED,
            "epochs": epochs,
        },
        model_path,
    )

    # 9. Save evaluation metrics inside results/
    metrics_json_path = results_dir / "centralized_metrics.json"
    metrics_payload = {
        "model": "Centralized PyTorch ANN (561 -> 128 -> 64 -> 6)",
        "seed": SEED,
        "epochs": epochs,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": accuracy,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
    }
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2))

    metrics_txt_path = results_dir / "centralized_metrics.txt"
    metrics_txt_path.write_text(
        "Centralized Baseline Test Results (UCI HAR)\n"
        "===========================================\n"
        f"Train samples       : {len(X_train)}\n"
        f"Test samples        : {len(X_test)}\n"
        f"Accuracy            : {accuracy:.4f} ({accuracy * 100:.2f}%)\n"
        f"Precision (weighted): {precision_weighted:.4f}\n"
        f"Recall (weighted)   : {recall_weighted:.4f}\n"
        f"F1-score (weighted) : {f1_weighted:.4f}\n\n"
        "Classification Report:\n"
        f"{report_text}\n"
        "Confusion Matrix:\n"
        f"{cm}\n"
    )

    # 10. Generate and save confusion matrix visualization
    fig, ax = plt.subplots(figsize=(8.5, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title("Centralized ANN Baseline - Confusion Matrix (Test Set)", fontsize=12, pad=12)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    cm_fig_path = results_dir / "centralized_confusion_matrix.png"
    fig.savefig(cm_fig_path, dpi=150)
    plt.close(fig)

    print("\n=== Saved Artifacts ===")
    print(f"Model             : {model_path.resolve()}")
    print(f"Metrics (JSON)    : {metrics_json_path.resolve()}")
    print(f"Metrics (Text)    : {metrics_txt_path.resolve()}")
    print(f"Confusion Matrix  : {cm_fig_path.resolve()}")


if __name__ == "__main__":
    main()
