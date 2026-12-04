# Final Research Results Folder (`results/final_research_results/`)

This folder contains the consolidated tables, visualizations, and documentation generated from the actual saved outputs of `centralized_model.py`, `federated_model.py`, `improved_federated_model.py`, and `prepare_clients.py`.

## Generated Files

| File | Description |
| --- | --- |
| `final_model_comparison.csv` | Side-by-side comparison of Accuracy, Precision, Recall, F1-score, and percentage-point difference vs. Centralized ANN for all three models. |
| `accuracy_comparison.png` | Bar chart comparing the final test accuracy of Centralized ANN (`94.27%`), Original FedAvg (`92.03%`), and Improved FedAvg (`93.55%`). |
| `fedavg_communication_rounds_accuracy.png` | Line graph tracking FedAvg global test accuracy across communication rounds (1–10 and 1–20) against the Centralized ANN reference line. |
| `confusion_matrix_comparison.png` | Three-panel confusion matrix comparison across all three models on the 2,947 official test samples. |
| `per_class_metrics_comparison.csv` | Exact per-class Precision, Recall, F1-score, and Support for all 6 activities across all three models. |
| `per_class_f1_comparison.png` | Grouped bar chart comparing per-class F1-scores across all three models. |
| `training_configuration_table.csv` | Complete summary of model architecture, hyperparameters, standardization, and training schedules. |
| `dataset_and_client_summary.csv` | Summary of UCI HAR dataset dimensions and the 21 simulated mobile clients. |
| `research_limitations.md` | Detailed list of simulation and methodological limitations. |
| `key_experimental_findings.md` | Concise summary of the main quantitative findings. |
| `README.md` | This guide explaining all files in the folder. |
