# Research Limitations

This document summarizes the key limitations of the latest GitHub Codespaces Federated Learning experiments on the UCI Human Activity Recognition Using Smartphones dataset. The experiment used 7,352 training samples from 21 simulated clients and evaluated on 2,947 held-out samples from 9 participants, with 561 features and 6 activity classes. The latest test accuracies were 93.18% for Centralized ANN (25 epochs), 92.03% for Original FedAvg (10 rounds), and 93.59% for Improved FedAvg (20 rounds).

1. **Single-Machine Simulation Environment:**
   All 21 simulated mobile clients run sequentially in GitHub Codespaces rather than on physical smartphones. Real-world mobile constraints—such as wireless network latency, bandwidth limits, intermittent Wi-Fi/cellular dropouts, and device battery or memory limits—are not modeled.

2. **No Formal Privacy Mechanisms:**
   Although raw sensor records remain on each simulated client and only model weights (plus training-only feature mean/standard deviation statistics) are shared with the server, this implementation does **not** include formal Differential Privacy (DP) noise addition or cryptographic Secure Aggregation.

3. **Full Client Participation (100%):**
   Every one of the 21 training clients participates in every communication round. In real mobile deployments, only a fraction of devices are available and charging at any given time.

4. **Mild Non-IID Distribution in UCI HAR:**
   While each of the 21 training participants has a different number of records (ranging from 281 to 409), every participant has data for all 6 activity classes. Real-world users often exhibit stronger Non-IID skew (for example, some users missing certain activities).

5. **Methodological Differences Across Runs:**
   - **Effective epochs:** Centralized ANN trained for 25 epochs over pooled data, Original FedAvg ran 10 rounds × 2 local epochs (20 local epochs per client), and Improved FedAvg ran 20 rounds × 2 local epochs (40 local epochs per client).
   - **Optimizer state reset:** In `federated_model.py` and `improved_federated_model.py`, each client initializes a fresh `Adam` optimizer at the start of every round rather than carrying Adam momentum states across rounds.
   - **Per-round test monitoring:** Test accuracy was evaluated at each communication round for plotting learning curves, though the test set was never used for training, early stopping, or hyperparameter tuning.
