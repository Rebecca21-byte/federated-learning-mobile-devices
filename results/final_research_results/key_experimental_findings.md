# Key Experimental Findings

Based strictly on the saved experimental outputs evaluated on the **2,947** official UCI HAR test records:

1. **Federated Learning Achieves Near-Centralized Accuracy Without Pooling Raw Data:**
   - **Centralized ANN (25 epochs):** `94.27%` accuracy (`0.9427` weighted F1-score).
   - **Original FedAvg (10 rounds × 2 local epochs):** `92.03%` accuracy (`0.9201` weighted F1-score), within `2.24` percentage points of centralized training.
   - **Improved FedAvg (20 rounds × 2 local epochs):** `93.55%` accuracy (`0.9355` weighted F1-score), narrowing the gap to just `0.71` percentage points behind centralized training.

2. **Increasing Communication Rounds Significantly Improves Convergence:**
   Doubling communication rounds from `10` to `20` (with the exact same model, preprocessing, and seed) improved FedAvg test accuracy by `+1.53` percentage points (`92.03%` → `93.55%`).

3. **Dynamic vs. Stationary Activity Recognition:**
   - Dynamic activities (`WALKING`, `WALKING_UPSTAIRS`) and `LAYING` achieved `95%–98.5%` F1-score across both Centralized and Improved FedAvg models.
   - The primary source of classification error across all three models is confusion between `SITTING` and `STANDING` (two stationary upright postures with similar accelerometer/gyroscope signatures).

4. **Consistent Per-Class Gains with 20-Round FedAvg:**
   Compared to 10-round FedAvg, 20-round FedAvg improved F1-score across **all 6** activity classes, with the largest gains on `SITTING` (`0.8605` → `0.8926`), `WALKING_DOWNSTAIRS` (`0.9007` → `0.9296`), and `STANDING` (`0.8777` → `0.8936`).
