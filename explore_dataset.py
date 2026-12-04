"""
explore_dataset.py

Step 2: Dataset Exploration and Client Preparation for UCI HAR.
Explores activity distributions and treats each of the 21 training
participants as a simulated mobile client (without modifying any data
or training any federated model yet).
"""

from pathlib import Path
import matplotlib

# Use a non-interactive backend so charts save cleanly to files
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load activity labels (1..6 -> activity name)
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

    # 2. Load training and testing data (labels, participants, and features)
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

    print(f"Loaded training data: {X_train.shape[0]} records, {X_train.shape[1]} features")
    print(f"Loaded testing data : {X_test.shape[0]} records, {X_test.shape[1]} features")
    print(
        f"Training participants: {subject_train['subject_id'].nunique()} | "
        f"Testing participants (held out): {subject_test['subject_id'].nunique()}\n"
    )

    # 3. Complete distribution of all six activities (Train, Test, Total)
    train_act_counts = (
        y_train["activity_id"].map(activity_map).value_counts().reindex(ordered_activities, fill_value=0)
    )
    test_act_counts = (
        y_test["activity_id"].map(activity_map).value_counts().reindex(ordered_activities, fill_value=0)
    )
    total_act_counts = train_act_counts + test_act_counts

    activity_dist = pd.DataFrame(
        {
            "Train": train_act_counts,
            "Train (%)": (train_act_counts / len(y_train) * 100).round(2),
            "Test": test_act_counts,
            "Test (%)": (test_act_counts / len(y_test) * 100).round(2),
            "Total": total_act_counts,
            "Total (%)": (total_act_counts / (len(y_train) + len(y_test)) * 100).round(2),
        }
    )

    print("=== Complete Activity Distribution (All 6 Activities) ===")
    print(activity_dist.to_string())
    print()

    # 4. Prepare the 21 training participants as simulated mobile clients
    # (Testing participants are strictly kept separate and not used for training clients)
    train_meta = pd.DataFrame(
        {
            "subject_id": subject_train["subject_id"],
            "activity_name": y_train["activity_id"].map(activity_map),
        }
    )

    records_per_client = train_meta["subject_id"].value_counts().sort_index()
    print("=== Records per Training Participant (21 Simulated Mobile Clients) ===")
    for subject_id, count in records_per_client.items():
        print(f"Client (Subject {subject_id:2d}): {count} records")
    print(
        f"Min records: {records_per_client.min()} | "
        f"Max records: {records_per_client.max()} | "
        f"Mean records: {records_per_client.mean():.2f}\n"
    )

    # 5. Check whether each simulated client has all 6 activity classes
    client_activity_table = pd.crosstab(
        train_meta["subject_id"], train_meta["activity_name"]
    ).reindex(columns=ordered_activities, fill_value=0)

    print("=== Activity Counts per Simulated Client (Training Participants) ===")
    print(client_activity_table.to_string())
    print()

    missing_summary = []
    for subject_id, row in client_activity_table.iterrows():
        missing_acts = [act for act in ordered_activities if row[act] == 0]
        if missing_acts:
            missing_summary.append((subject_id, missing_acts))

    print("=== Client Class Coverage Check ===")
    if not missing_summary:
        print("All 21 simulated mobile clients have at least 1 record for all 6 activity classes.")
    else:
        print(f"{len(missing_summary)} clients are missing one or more activity classes:")
        for subject_id, missing_acts in missing_summary:
            print(f"  Subject {subject_id}: missing {missing_acts}")
    print()

    # 6. Chart 1: Bar chart showing number of records per training participant
    fig1, ax1 = plt.subplots(figsize=(12, 5))
    client_labels = [str(sid) for sid in records_per_client.index]
    bars1 = ax1.bar(client_labels, records_per_client.values, color="#4C78A8", edgecolor="black", linewidth=0.5)
    ax1.set_title("Number of Records per Training Participant (21 Simulated Mobile Clients)", fontsize=13, pad=12)
    ax1.set_xlabel("Participant / Client ID (Subject ID)", fontsize=11)
    ax1.set_ylabel("Number of Records", fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)

    for bar in bars1:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            height + 5,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax1.set_ylim(0, records_per_client.max() * 1.12)
    plt.tight_layout()
    chart1_path = results_dir / "records_per_participant.png"
    fig1.savefig(chart1_path, dpi=150)
    plt.close(fig1)

    # 7. Chart 2: Activity distribution across all 6 activities (Train vs Test)
    fig2, ax2 = plt.subplots(figsize=(11, 5.5))
    x_positions = range(len(ordered_activities))
    bar_width = 0.36

    bars_train = ax2.bar(
        [x - bar_width / 2 for x in x_positions],
        train_act_counts.values,
        width=bar_width,
        label="Train (21 clients)",
        color="#4C78A8",
        edgecolor="black",
        linewidth=0.5,
    )
    bars_test = ax2.bar(
        [x + bar_width / 2 for x in x_positions],
        test_act_counts.values,
        width=bar_width,
        label="Test (9 held-out subjects)",
        color="#F58518",
        edgecolor="black",
        linewidth=0.5,
    )

    ax2.set_title("UCI HAR Activity Distribution (Training vs. Testing)", fontsize=13, pad=12)
    ax2.set_xlabel("Activity Class", fontsize=11)
    ax2.set_ylabel("Number of Records", fontsize=11)
    ax2.set_xticks(list(x_positions))
    ax2.set_xticklabels(ordered_activities, rotation=20, ha="right")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)

    for bars in (bars_train, bars_test):
        for bar in bars:
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                height + 15,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_ylim(0, max(train_act_counts.max(), test_act_counts.max()) * 1.15)
    plt.tight_layout()
    chart2_path = results_dir / "activity_distribution.png"
    fig2.savefig(chart2_path, dpi=150)
    plt.close(fig2)

    print("=== Saved Charts ===")
    print(f"1. {chart1_path.resolve()}")
    print(f"2. {chart2_path.resolve()}")


if __name__ == "__main__":
    main()
