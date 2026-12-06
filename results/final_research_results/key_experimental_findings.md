# Key Experimental Findings

Based on the latest saved GitHub Codespaces experimental outputs for the **UCI Human Activity Recognition Using Smartphones** dataset: 7,352 training samples, 2,947 held-out test samples, 561 features, 6 activities, 21 simulated training clients, and 9 held-out testing participants.

1. **Federated Learning Achieves Near-Centralized Accuracy Without Pooling Raw Data:**
   - **Centralized ANN (25 epochs):** `93.18%` accuracy (`0.9321` weighted F1-score).
   - **Original FedAvg (10 rounds × 2 local epochs):** `92.03%` accuracy (`0.9201` weighted F1-score), `1.15` percentage points below centralized training.
   - **Improved FedAvg (20 rounds × 2 local epochs):** `93.59%` accuracy (`0.9359` weighted F1-score), `0.41` percentage points above centralized training.

2. **Increasing Communication Rounds Significantly Improves Convergence:**
   Increasing communication rounds from `10` to `20` (with the same model, preprocessing, and seed) improved FedAvg test accuracy by `+1.56` percentage points (`92.03%` → `93.59%`).

3. **Dynamic vs. Stationary Activity Recognition:**
   - The Improved FedAvg model achieved F1-scores of `95.63%` for `WALKING`, `95.69%` for `WALKING_UPSTAIRS`, and `98.49%` for `LAYING`.
   - Confusion between `SITTING` and `STANDING` (two stationary upright postures with similar accelerometer/gyroscope signatures) is a recurring source of error across all three models.

4. **Consistent Per-Class Gains with 20-Round FedAvg:**
   Compared to 10-round FedAvg, 20-round FedAvg improved F1-score across **all 6** activity classes, with the largest gains on `SITTING` (`0.8605` → `0.8926`), `WALKING_DOWNSTAIRS` (`0.9007` → `0.9296`), and `STANDING` (`0.8777` → `0.8936`).
