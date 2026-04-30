# Credit Card Fraud Detection

This project builds a production-grade binary classifier to detect fraudulent credit card transactions from a highly imbalanced real-world dataset (0.17% fraud rate). The system applies SMOTE oversampling, compares three ML algorithms, and evaluates results using business-relevant metrics such as Precision-Recall AUC to avoid the accuracy paradox inherent in imbalanced datasets.

## Project Structure
- `fraud_detection.py`     — Main script (EDA, training, evaluation)
- `requirements.txt`       — Pinned dependencies
- `eda_plots.png`          — Auto-generated EDA visualizations
- `model_evaluation.png`   — Auto-generated evaluation charts
- `feature_importance.png` — Auto-generated importance plot
- `README.md`              — Setup, dataset, results documentation

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
3. Place `creditcard.csv` in the root directory (`fraud-detection/`).
4. Run the script:
   ```bash
   python fraud_detection.py
   ```
5. Check the console for model scores and open PNG files generated in the directory to inspect plots.
