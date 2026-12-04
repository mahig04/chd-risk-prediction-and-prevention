# Systematic Literature Review & Comparative Benchmarking
Author: Kunal Gautam (Univ Roll No.: 12515500240)
Role: ML Engineer & Model Architecture Analyst | Team 124

## Benchmarked Studies Summary
1. Salau et al. (2024): Reported 97.35% accuracy in abstract but results show 85.13% to 87.85%. Authors acknowledge accuracy is misleading on imbalanced Framingham cohort.
2. Bhatt et al. (2023): MLP with K-Modes reported 87.28% accuracy. Clustering before split indicates potential data leakage risk.
3. Sami et al. (2021): Random Forest reported best; evaluated acute cardiovascular events rather than 10-year prospective risk.
4. Int. J. Cardiology (2025): Feature selection performed on full dataset before cross-validation folds, causing selection bias.

## Our Pipeline Improvements
- Applied SMOTE strictly inside training folds of imblearn pipeline.
- Preserved sealed 20% test partition (848 samples) untouched during tuning.
- Rejected misleading 84.8% zero-rule accuracy in favor of Test ROC-AUC (0.698) and Recall (0.612).
