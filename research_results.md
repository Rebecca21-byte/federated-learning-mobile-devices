# Federated Learning for Mobile Devices Using Human Activity Recognition

**MCA Research Project — Final Experimental Results & Analysis**

---

## 1. Dataset Description

This study uses the **UCI Human Activity Recognition (HAR) Using Smartphones** dataset, collected from **30 participants** performing six daily activities while wearing a waist-mounted smartphone with an embedded accelerometer and gyroscope:

- **Activity Classes (6):** `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`
- **Feature Representation:** `561` pre-extracted time- and frequency-domain sensor features per sample.
- **Total Records:** `10,299` samples with `0` missing values.
- **Official Participant-Disjoint Split:**
  - **Training Set:** `7,352` records from **21 participants** (Subject IDs: `1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30`).
  - **Testing Set (Held Out):** `2,947` records from **9 participants** (Subject IDs: `2, 4, 9, 10, 12, 13, 18, 20, 24`).
  - **Train/Test Participant Overlap:** `0` participants.

### Simulated Mobile Client Distribution
Each of the `21` training participants was treated as one simulated mobile client (`client_01` through `client_21`):
- **Minimum records per client:** `281` (Subject 8)
- **Maximum records per client:** `409` (Subject 25)
- **Mean records per client:** `350.10`
- **Class coverage:** All `21` simulated clients contain at least one record for all `6` activity classes (`0` clients are missing any activity).

---

## 2. Experimental Methodology

All three models share the same PyTorch Artificial Neural Network (`ActivityANN`), loss function, optimizer, batch size, and random seed (`42`) so that differences in performance reflect the learning paradigm (centralized vs. federated) and communication round budget:

- **Model Architecture:** `561 → 128 (ReLU, Dropout 0.2) → 64 (ReLU, Dropout 0.2) → 6`
- **Loss Function:** `CrossEntropyLoss`
- **Optimizer:** `Adam` with learning rate `0.001`
- **Batch Size:** `64`
- **Feature Standardization (No Data Leakage):**
  - *Centralized ANN:* `StandardScaler` fit strictly on the `7,352` training records, then applied to the `2,947` test records.
  - *Federated ANN (FedAvg):* Global feature mean and standard deviation computed via federated summary statistics (`count`, `sum`, `sum of squares`) across the `21` clients' training data, then applied locally and to the held-out test set.
- **Federated Averaging (FedAvg):**
  At each communication round, the central server sends the global model weights to all `21` clients. Each client trains locally for `2` epochs on only its own data, and the server aggregates the returned weights using sample-count-weighted averaging:
  $$w_{\text{global}} = \sum_{k=1}^{21} \frac{n_k}{N} w_k$$
  where $n_k$ is the sample count of client $k$ and $N = 7,352$.

---

## 3. Centralized Learning Results (Baseline)

Trained on all `7,352` pooled training records for `25` centralized epochs and evaluated on the `2,947` official test records:

- **Accuracy:** `94.27%` (`0.9427`)
- **Precision (weighted):** `0.9442`
- **Recall (weighted):** `0.9427`
- **F1-score (weighted):** `0.9427`
- **Training Loss:** Decreased from `0.4942` (Epoch 1) to `0.0172` (Epoch 25).

---

## 4. Original FedAvg Results (10 Communication Rounds)

Trained across `21` simulated clients for `10` communication rounds (`2` local epochs per round):

- **Accuracy:** `92.03%` (`0.9203`)
- **Precision (weighted):** `0.9218`
- **Recall (weighted):** `0.9203`
- **F1-score (weighted):** `0.9201`
- **Round Progression:** Improved steadily from `74.52%` (Round 1) → `87.41%` (Round 5) → `92.03%` (Round 10).

---

## 5. Improved FedAvg Results (20 Communication Rounds)

Trained across `21` simulated clients for `20` communication rounds (`2` local epochs per round) using the identical architecture, seed, and preprocessing:

- **Accuracy:** `93.55%` (`0.9355`)
- **Precision (weighted):** `0.9371`
- **Recall (weighted):** `0.9355`
- **F1-score (weighted):** `0.9355`
- **Round Progression:** Continued climbing from `92.03%` (Round 10) → `92.98%` (Round 14) → `93.55%` (Rounds 18 and 20).

---

## 6. Comparative Analysis

| Model | Schedule | Accuracy | Precision (weighted) | Recall (weighted) | F1-score (weighted) | Diff vs. Centralized |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Centralized ANN** | 25 epochs | **94.27%** | 0.9442 | 0.9427 | 0.9427 | — |
| **Original FedAvg** | 10 rounds × 2 local epochs | **92.03%** | 0.9218 | 0.9203 | 0.9201 | -2.24 pp |
| **Improved FedAvg** | 20 rounds × 2 local epochs | **93.55%** | 0.9371 | 0.9355 | 0.9355 | -0.71 pp |

### Per-Class F1-Score Comparison

| Activity | Centralized ANN | Original FedAvg (10r) | Improved FedAvg (20r) |
| --- | ---: | ---: | ---: |
| `WALKING` | 0.9535 | 0.9529 | 0.9553 |
| `WALKING_UPSTAIRS` | 0.9295 | 0.9401 | 0.9558 |
| `WALKING_DOWNSTAIRS` | 0.9346 | 0.9007 | 0.9296 |
| `SITTING` | 0.9205 | 0.8605 | 0.8926 |
| `STANDING` | 0.9228 | 0.8777 | 0.8936 |
| `LAYING` | 0.9906 | 0.9839 | 0.9849 |

---

## 7. Key Research Findings

1. **Competitive Decentralized Accuracy:** Improved FedAvg (`93.55%`) comes within `0.71` percentage points of Centralized ANN (`94.27%`) without centralizing raw participant sensor data.
2. **Impact of Communication Rounds:** Increasing rounds from `10` to `20` yielded a `+1.53` percentage-point gain (`92.03%` → `93.55%`) and improved F1-score across all 6 activities.
3. **Consistent Error Pattern:** Across all three models, `LAYING` and dynamic walking activities achieve high F1-scores (`93%–99%`), while the main confusion occurs between `SITTING` and `STANDING` due to their similar stationary upright posture signals.

---

## 8. Limitations & Methodological Inconsistencies

1. **Single-Machine Simulation:** All 21 clients run sequentially on one Mac CPU; real-world wireless latency, bandwidth constraints, battery limits, and client dropouts are not modeled.
2. **No Formal Privacy Guarantees:** Raw data stays local to each simulated client, but formal Differential Privacy (DP) and cryptographic Secure Aggregation are not implemented.
3. **100% Client Participation & Balanced Client Classes:** Every client participates in every round, and all 21 UCI HAR training participants have records for all 6 activities, which is milder than extreme Non-IID mobile deployments.
4. **Methodological Differences Between Runs:**
   - *Effective training epochs:* Centralized ANN trained for `25` epochs, Original FedAvg for `20` local epochs (`10 × 2`), and Improved FedAvg for `40` local epochs (`20 × 2`).
   - *Optimizer state reset:* In the federated scripts, each client creates a fresh `Adam` optimizer every round rather than preserving momentum states across rounds.
   - *Per-round test evaluation:* Global test accuracy was evaluated at each round for learning-curve visualization, though never used for training or model selection.

---

## 9. Future Research Directions

1. **Partial Client Participation & Dropouts:** Simulate realistic mobile availability (e.g., 30%–50% of clients participating per round).
2. **Extreme Non-IID Data Splits:** Evaluate FedAvg and FedProx when individual clients only possess 2–3 activity classes.
3. **Formal Privacy Protection:** Integrate Differential Privacy (DP-SGD) and Secure Aggregation, and measure the privacy–accuracy trade-off.
4. **Communication Efficiency:** Test model compression or quantization to reduce upload/download bandwidth for mobile devices.
5. **On-Device Deployment:** Benchmark inference latency, memory footprint, and energy consumption on Android/iOS devices.
