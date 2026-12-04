"""
prepare_clients.py

Step 3: Partition the UCI HAR training dataset into 21 simulated mobile
clients based on actual participant (subject) IDs.
Does not modify the original dataset, generate artificial records, or
include any testing participants in the training clients.
"""

from pathlib import Path
import numpy as np
import pandas as pd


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


def main() -> None:
    dataset_dir = find_dataset_dir()
    clients_dir = Path("data/clients")
    clients_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path("client_summary.csv")

    # 1. Load activity labels (1..6 -> readable activity name)
    activity_labels_df = pd.read_csv(
        dataset_dir / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"],
    )
    activity_map = dict(
        zip(activity_labels_df["activity_id"], activity_labels_df["activity_name"])
    )
    ordered_activities = activity_labels_df["activity_name"].tolist()

    # 2. Load training features, labels, and subject IDs
    X_train = pd.read_csv(dataset_dir / "train" / "X_train.txt", sep=r"\s+", header=None)
    y_train = pd.read_csv(
        dataset_dir / "train" / "y_train.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id"],
    )
    subject_train = pd.read_csv(
        dataset_dir / "train" / "subject_train.txt",
        sep=r"\s+",
        header=None,
        names=["subject_id"],
    )

    # Load testing subject IDs only to verify zero overlap with training clients
    subject_test = pd.read_csv(
        dataset_dir / "test" / "subject_test.txt",
        sep=r"\s+",
        header=None,
        names=["subject_id"],
    )

    total_train_records = len(X_train)
    train_subjects = sorted(int(s) for s in subject_train["subject_id"].unique())
    test_subjects = set(int(s) for s in subject_test["subject_id"].unique())

    print(f"Loaded {total_train_records} training records across {len(train_subjects)} participants.")

    # 3. Verify no testing participant is in the training participants
    overlap_subjects = set(train_subjects) & test_subjects
    assert len(overlap_subjects) == 0, f"Found overlapping test subjects: {overlap_subjects}"
    print(
        f"Verification passed: 0 testing participants ({sorted(test_subjects)}) "
        "appear in training clients.\n"
    )

    # 4. Divide training data by actual subject ID into 21 simulated mobile clients
    assigned_indices = []
    summary_rows = []

    X_values = X_train.to_numpy(dtype=np.float32)
    y_values = y_train["activity_id"].to_numpy(dtype=np.int64)
    subject_values = subject_train["subject_id"].to_numpy(dtype=np.int64)

    for client_num, subject_id in enumerate(train_subjects, start=1):
        client_id = f"client_{client_num:02d}"
        mask = subject_values == subject_id
        indices = np.where(mask)[0]
        assigned_indices.extend(indices.tolist())

        X_client = X_values[mask]
        y_client = y_values[mask]

        # Double-check that all records in this client belong strictly to subject_id
        assert np.all(subject_values[mask] == subject_id)
        assert subject_id not in test_subjects

        # Save client features (X) and activity labels (y) separately
        x_file = clients_dir / f"{client_id}_X.npy"
        y_file = clients_dir / f"{client_id}_y.npy"
        np.save(x_file, X_client)
        np.save(y_file, y_client)

        # Count activity distribution for this client
        act_series = pd.Series(y_client).map(activity_map).value_counts()
        act_counts = {act: int(act_series.get(act, 0)) for act in ordered_activities}

        row = {
            "client_id": client_id,
            "subject_id": subject_id,
            "num_records": int(len(y_client)),
            **act_counts,
            "x_file": str(x_file),
            "y_file": str(y_file),
        }
        summary_rows.append(row)

    # 5. Verify all 7,352 training records are assigned exactly once
    assert len(assigned_indices) == total_train_records, (
        f"Expected {total_train_records} assigned records, got {len(assigned_indices)}"
    )
    assert len(set(assigned_indices)) == total_train_records, "Duplicate record assignment detected!"
    assert set(assigned_indices) == set(range(total_train_records)), "Missing training records!"

    # 6. Save client_summary.csv
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_path, index=False)

    # 7. Display summary tables
    print("=== Records & Activity Distribution per Simulated Mobile Client ===")
    display_cols = ["client_id", "subject_id", "num_records"] + ordered_activities
    print(summary_df[display_cols].to_string(index=False))
    print()

    print("=== Verification Summary ===")
    print(f"Total clients created           : {len(summary_df)}")
    print(f"Total training records assigned : {summary_df['num_records'].sum()} / {total_train_records}")
    print(f"Unique record indices assigned  : {len(set(assigned_indices))} (exact 1-to-1 match)")
    print(f"Testing participants in clients : {len(overlap_subjects)} (verified none included)")
    print(f"Client data folder              : {clients_dir.resolve()}")
    print(f"Summary CSV saved to            : {summary_path.resolve()}")


if __name__ == "__main__":
    main()
