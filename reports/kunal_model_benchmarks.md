# Model Architecture & Hyperparameter Benchmarking Report
Author: Kunal Gautam (Univ Roll No.: 12515500240)
Role: ML Engineer & Model Architecture Analyst | Team 124

## 5-Fold Stratified Cross-Validation Benchmark Summary
- Logistic Regression: Tuned CV ROC-AUC = 0.731 (C=0.006, penalty=l2). Selected as primary model.- Random Forest: Tuned CV ROC-AUC = 0.716 (n_estimators=200, max_depth=5, min_samples_leaf=10).
- XGBoost: Tuned CV ROC-AUC = 0.710 (learning_rate=0.05, max_depth=2, subsample=0.8).
- Support Vector Machine: Tuned CV ROC-AUC = 0.729 (C=3.14, gamma=0.0027).
- Soft-Voting Ensemble: CV ROC-AUC = 0.727 (did not beat single Logistic Regression baseline).
- Final Sealed Test Evaluation: Logistic Regression achieved Test ROC-AUC of 0.698 and Recall of 0.612 at 0.50 threshold.
