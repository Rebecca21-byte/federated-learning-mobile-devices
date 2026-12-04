"""
check_dataset.py

Beginner-friendly script to inspect the UCI Human Activity Recognition (HAR)
Using Smartphones dataset without modifying any original files.
"""

from pathlib import Path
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
    print(f"Using dataset directory: {dataset_dir}\n")

    # 1. Load activity labels (maps numeric IDs 1-6 to activity names)
    activity_labels_df = pd.read_csv(
        dataset_dir / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"],
    )
    activity_map = dict(
        zip(activity_labels_df["activity_id"], activity_labels_df["activity_name"])
    )

    # 2. Load feature names (561 sensor features)
    features_df = pd.read_csv(
        dataset_dir / "features.txt",
        sep=r"\s+",
        header=None,
        names=["feature_id", "feature_name"],
    )

    # 3. Load training and testing data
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

    X_test = pd.read_csv(dataset_dir / "test" / "X_test.txt", sep=r"\s+", header=None)
    y_test = pd.read_csv(
        dataset_dir / "test" / "y_test.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id"],
    )
    subject_test = pd.read_csv(
        dataset_dir / "test" / "subject_test.txt",
        sep=r"\s+",
        header=None,
        names=["subject_id"],
    )

    # 4. Display dataset dimensions and feature count
    print("=== Dataset Dimensions ===")
    print(f"X_train shape       : {X_train.shape} (rows, features)")
    print(f"y_train shape       : {y_train.shape}")
    print(f"subject_train shape : {subject_train.shape}")
    print(f"X_test shape        : {X_test.shape} (rows, features)")
    print(f"y_test shape        : {y_test.shape}")
    print(f"subject_test shape  : {subject_test.shape}")
    print(f"Total samples       : {len(X_train) + len(X_test)}")
    print(f"Feature count       : {X_train.shape[1]} (features.txt entries: {len(features_df)})\n")

    # 5. Display participant counts
    train_subjects = {int(s) for s in subject_train["subject_id"].unique()}
    test_subjects = {int(s) for s in subject_test["subject_id"].unique()}
    all_subjects = train_subjects | test_subjects
    overlap = train_subjects & test_subjects

    print("=== Participant Summary ===")
    print(f"Training participants : {len(train_subjects)} -> {sorted(train_subjects)}")
    print(f"Testing participants  : {len(test_subjects)} -> {sorted(test_subjects)}")
    print(f"Total participants    : {len(all_subjects)}")
    print(f"Train/Test overlap    : {len(overlap)} participants\n")

    # 6. Display activity distribution
    train_counts = y_train["activity_id"].map(activity_map).value_counts()
    test_counts = y_test["activity_id"].map(activity_map).value_counts()
    total_counts = pd.concat([y_train, y_test])["activity_id"].map(activity_map).value_counts()

    dist_df = pd.DataFrame(
        {
            "Train": train_counts,
            "Test": test_counts,
            "Total": total_counts,
        }
    ).fillna(0).astype(int)
    dist_df["Total (%)"] = (dist_df["Total"] / dist_df["Total"].sum() * 100).round(2)

    print("=== Activity Distribution ===")
    print(dist_df.to_string())
    print()

    # 7. Check for missing values
    print("=== Missing Values Check ===")
    checks = {
        "X_train": int(X_train.isna().sum().sum()),
        "y_train": int(y_train.isna().sum().sum()),
        "subject_train": int(subject_train.isna().sum().sum()),
        "X_test": int(X_test.isna().sum().sum()),
        "y_test": int(y_test.isna().sum().sum()),
        "subject_test": int(subject_test.isna().sum().sum()),
    }
    for name, missing_count in checks.items():
        print(f"{name:14s}: {missing_count} missing values")

    total_missing = sum(checks.values())
    print(f"\nOverall missing values: {total_missing}")


if __name__ == "__main__":
    main()
