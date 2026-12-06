# Federated Learning for Mobile Devices Using Human Activity Recognition

An MCA research project investigating privacy-preserving **Federated Learning (FedAvg)** versus **Centralized Deep Learning** for smartphone-based Human Activity Recognition (HAR) using the **UCI HAR Dataset**.

---

## 1. Project Overview

Modern smartphones continuously generate accelerometer and gyroscope sensor streams capable of recognizing human physical activities (walking, sitting, standing, laying, etc.). Traditional centralized machine learning requires uploading all users' raw sensor logs to a central server, raising privacy, bandwidth, and storage concerns.

This project implements and evaluates a **simulated Federated Learning (FedAvg)** pipeline in PyTorch across **21 participant-based mobile clients** and compares its classification performance against a **Centralized Artificial Neural Network (ANN)** baseline using the exact same network architecture, feature standardization, and held-out test set.

---

## 2. Problem Statement

Centralizing raw smartphone sensor data for Human Activity Recognition exposes sensitive user movement patterns and creates communication overhead. The core research question addressed in this project is:

> *Can a Federated Learning model trained locally across decentralized mobile participants achieve classification performance comparable to a centralized model on unseen users, without pooling raw training data on a central server?*

---

## 3. Research Objectives

1. Inspect, validate, and explore the **UCI Human Activity Recognition Using Smartphones** dataset without modifying original records.
2. Partition the `21` training participants into `21` realistic, subject-disjoint simulated mobile clients while keeping the `9` testing participants strictly held out.
3. Build and evaluate a **Centralized ANN baseline** (`561 → 128 → 64 → 6`) on all `7,352` pooled training records.
4. Implement **Federated Averaging (FedAvg)** with `10` communication rounds (`2` local epochs/round) and compare it against the centralized baseline.
5. Conduct an **Improved FedAvg** experiment (`20` communication rounds) to evaluate convergence behavior and narrow the accuracy gap.
6. Document all experimental results, per-class metrics, limitations, and future research directions.

---

## 4. UCI HAR Dataset Description

The **Human Activity Recognition Using Smartphones Dataset (Version 1.0)** was collected from **30 volunteers** (aged 19–48 years) wearing a waist-mounted Samsung Galaxy S II smartphone. Embedded accelerometer and gyroscope signals were sampled at `50 Hz`, filtered, and segmented into `2.56`-second sliding windows (`50%` overlap), yielding **561 time- and frequency-domain features** per record.

- **Total Samples:** `10,299` (`0` missing values)
- **Activity Classes (6):** `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`
- **Participant-Disjoint Split:**
  - **Training Set:** `7,352` records across **21 participants** (`281` to `409` records per participant; mean `350.10`; all `21` participants contain all `6` activities)
  - **Testing Set (Held Out):** `2,947` records across **9 participants** (`0` overlap with training participants)

---

## 5. Technologies Used

- **Language:** Python `3.9.6`
- **Deep Learning:** PyTorch (`torch 2.8.0`)
- **Data Processing & ML Utilities:** `numpy` (`2.0.2`), `pandas` (`2.3.3`), `scikit-learn` (`1.6.1`)
- **Visualization:** `matplotlib` (`3.9.4`)
- **Environment:** Isolated Python virtual environment (`.venv`)

---

## 6. Centralized ANN Methodology

Implemented in `centralized_model.py`:
- **Architecture (`ActivityANN`):** `Linear(561, 128) → ReLU → Dropout(0.2) → Linear(128, 64) → ReLU → Dropout(0.2) → Linear(64, 6)`
- **Preprocessing (No Leakage):** `StandardScaler` fit strictly on the `7,352` training records, then applied to the `2,947` testing records.
- **Training Configuration:** `25` epochs, `batch_size = 64`, `Adam` optimizer (`lr = 0.001`), `CrossEntropyLoss`, `seed = 42`.

---

## 7. Federated Learning Using FedAvg

Implemented in `federated_model.py`:
- **Clients:** All `21` training participants (`data/clients/client_01` through `client_21`), each training exclusively on its own local data (`X_k`, `y_k`).
- **Federated Standardization:** Global feature mean and standard deviation computed from client-level summary statistics (`count`, `sum`, `sum of squares`) without pooling raw data or touching the test set.
- **Protocol:** `10` communication rounds, `2` local epochs per round, `batch_size = 64`, `Adam` (`lr = 0.001`), `seed = 42`.
- **Server Aggregation (FedAvg):** Sample-count-weighted parameter averaging:
  $$w_{\text{global}} = \sum_{k=1}^{21} \frac{n_k}{N} w_k \quad (N = 7,352)$$

---

## 8. Improved FedAvg Experiment

Implemented in `improved_federated_model.py`:
- Preserves the exact same `ActivityANN` architecture, training-only standardization, `21`-client split, `batch_size = 64`, `lr = 0.001`, `local_epochs = 2`, and `seed = 42`.
- Increases communication rounds from **10** to **20** to allow further global convergence.
- All outputs are saved separately in `models/improved_federated_ann.pt` and `results/improved_fedavg/` without overwriting the original 10-round experiment.

---

## 9. Experimental Results (2,947 Official Test Samples)

| Model | Training Schedule | Accuracy | Precision (weighted) | Recall (weighted) | F1-score (weighted) | Diff vs. Centralized |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Centralized ANN** | 25 epochs | **93.18%** | 0.9366 | 0.9318 | 0.9321 | — |
| **Original FedAvg** | 10 rounds × 2 local epochs | **92.03%** | 0.9218 | 0.9203 | 0.9201 | -1.15 pp |
| **Improved FedAvg** | 20 rounds × 2 local epochs | **93.59%** | 0.9374 | 0.9359 | 0.9359 | +0.41 pp |

**Key Takeaways:**
- Increasing communication rounds from `10` to `20` improved FedAvg accuracy by **+1.56 percentage points** (`92.03%` → `93.59%`); Improved FedAvg exceeded Centralized ANN by **0.41 percentage points**.
- Improved FedAvg F1-scores for `WALKING`, `WALKING_UPSTAIRS`, and `LAYING` were `95.63%`, `95.69%`, and `98.49%`, respectively; confusion between `SITTING` and `STANDING` is a recurring source of error.
- Full analysis is available in [research_results.md](research_results.md) and `results/final_research_results/`.

---

## 10. Research Limitations

1. **Single-Machine Simulation:** All `21` clients run sequentially in GitHub Codespaces; real-world wireless latency, bandwidth constraints, dropouts, and battery overhead are not modeled.
2. **No Formal Privacy Guarantees:** Raw data stays local to each simulated client, but formal Differential Privacy (DP) and cryptographic Secure Aggregation are not implemented.
3. **Full Client Participation & Balanced Client Classes:** `100%` of clients participate every round, and every UCI HAR training participant has all `6` activity classes (milder than extreme Non-IID mobile deployments).
4. **Methodological Differences:** Centralized ANN ran `25` epochs vs. `20` (`10 × 2`) and `40` (`20 × 2`) local epochs in FedAvg; local `Adam` optimizer states are reinitialized each round in the federated scripts.

---

## 11. Project Folder Structure

```text
UCI HAR Dataset/
├── check_dataset.py                 # Step 1: Dataset integrity & missing-value check
├── explore_dataset.py               # Step 2: Activity & participant distribution charts
├── prepare_clients.py               # Step 3: Partition 21 training subjects into clients
├── centralized_model.py             # Step 4: Centralized PyTorch ANN baseline
├── federated_model.py               # Step 5: Original FedAvg (10 rounds)
├── compare_models.py                # Step 6: Centralized vs. FedAvg comparison
├── improved_federated_model.py      # Step 7: Improved FedAvg (20 rounds)
├── generate_final_analysis.py       # Step 8: Consolidated tables, charts & analysis
├── client_summary.csv               # Summary of all 21 simulated mobile clients
├── research_results.md              # Full MCA research results & analysis report
├── README.md                        # Project documentation
├── .gitignore                       # Git exclusions for venv, raw data, weights, cache
├── data/
│   └── clients/                     # 21 client feature/label .npy pairs (gitignored)
├── models/                          # Saved PyTorch .pt checkpoints (gitignored)
└── results/
    ├── improved_fedavg/             # 20-round FedAvg metrics, charts & 3-way table
    └── final_research_results/      # Consolidated tables, charts & README
```

---

## 12. Installation and Execution Instructions

### Setup Virtual Environment (macOS / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib scikit-learn torch
```

### Run the Pipeline Step by Step
```bash
python3 check_dataset.py
python3 explore_dataset.py
python3 prepare_clients.py
python3 centralized_model.py
python3 federated_model.py
python3 compare_models.py
python3 improved_federated_model.py
python3 generate_final_analysis.py
```

---

## 13. Dataset Download & Original UCI Attribution

### Download Instructions
1. Download the **Human Activity Recognition Using Smartphones** dataset from the UCI Machine Learning Repository:  
   https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
2. Extract the archive and place the scripts inside the `UCI HAR Dataset/` folder (containing `train/`, `test/`, `activity_labels.txt`, `features.txt`, and `README.txt`).

### Original UCI Attribution
> Jorge L. Reyes-Ortiz, Davide Anguita, Alessandro Ghio, Luca Oneto, and Xavier Parra.  
> *Human Activity Recognition Using Smartphones Dataset (Version 1.0).*  
> Smartlab - Non-Linear Complex Systems Laboratory, DITEN - Università degli Studi di Genova, Italy; and CETpD, Universitat Politècnica de Catalunya, Spain.
