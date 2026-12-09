# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions and compares **7 classification algorithms** on a highly imbalanced dataset. It also tests **class weighting** as a way to handle the imbalance.

## Dataset

- **Source:** [Credit Card Fraud Detection (Kaggle, by ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions and 31 columns (`Time`, `V1`-`V28`, `Amount`, `Class`)
- **Imbalance:** only 492 frauds (0.173%), so accuracy alone is misleading

> **Download the dataset and place it in the same folder as the notebook.**
> `creditcard.csv` is about 150 MB, so it is not included in this repository.

## Approach

1. Loaded and explored the data (shape, missing values, class distribution, transaction amounts)
2. Stratified 80/20 train-test split (227,845 training and 56,962 test transactions; 98 frauds in the test set)
3. Preprocessing pipeline with a median imputer and `StandardScaler`, fitted only on training data to avoid data leakage
4. Trained 7 algorithms: Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, Support Vector Machine (LinearSVC), Gaussian Naive Bayes and Gradient Boosting
5. Evaluated with Average Precision, ROC AUC, fraud-class precision / recall / F1, accuracy and training time
6. Visualized results with confusion matrices, Precision-Recall curves and ROC curves
7. Tested class weights for four models and compared them with the baseline
8. Checked Random Forest feature importance

## Results

Models are ranked by **Average Precision** because the data is heavily imbalanced. A model that never predicts fraud would still have about 99.8% accuracy.

| Algorithm | Accuracy | Average Precision | ROC AUC | Fraud Precision | Fraud Recall | Fraud F1 | Time (s) |
|---|---|---|---|---|---|---|---|
| K-Nearest Neighbors | 0.9995 | **0.8414** | 0.9437 | 0.9186 | 0.8061 | 0.8587 | 27.08 |
| Random Forest | 0.9994 | 0.8409 | 0.9681 | 0.9125 | 0.7449 | 0.8202 | 12.91 |
| Support Vector Machine | 0.9991 | 0.7492 | 0.9431 | 0.8286 | 0.5918 | 0.6905 | 1.59 |
| Logistic Regression | 0.9991 | 0.7414 | 0.9605 | 0.8267 | 0.6327 | 0.7168 | 1.60 |
| Decision Tree | 0.9995 | 0.7402 | 0.9029 | 0.8941 | 0.7755 | 0.8306 | 4.65 |
| Gradient Boosting | 0.9983 | 0.1567 | 0.3469 | 0.5294 | 0.1837 | 0.2727 | 208.58 |
| Gaussian Naive Bayes | 0.9764 | 0.0824 | 0.9632 | 0.0588 | 0.8469 | 0.1099 | 1.03 |

**Best model:** K-Nearest Neighbors, with the highest Average Precision (0.8414), fraud precision of 91.9% and fraud recall of 80.6%. Random Forest is almost tied (0.8409). Training times depend on the computer used.

### Handling class imbalance (class weights)

Balanced class weights make mistakes on fraud cost more during training. For Gradient Boosting, balanced sample weights were used.

| Algorithm | Variant | Average Precision | Fraud Precision | Fraud Recall | Fraud F1 |
|---|---|---|---|---|---|
| Decision Tree | Baseline | 0.7402 | 0.8941 | 0.7755 | 0.8306 |
| Decision Tree | Class-weighted | 0.4498 | 0.0474 | 0.8776 | 0.0899 |
| Gradient Boosting | Baseline | 0.1567 | 0.5294 | 0.1837 | 0.2727 |
| Gradient Boosting | Class-weighted | 0.7248 | 0.1787 | 0.9082 | 0.2987 |
| Logistic Regression | Baseline | 0.7414 | 0.8267 | 0.6327 | 0.7168 |
| Logistic Regression | Class-weighted | 0.7190 | 0.0610 | 0.9184 | 0.1144 |
| Random Forest | Baseline | 0.8409 | 0.9125 | 0.7449 | 0.8202 |
| Random Forest | Class-weighted | 0.6692 | 0.2719 | 0.8878 | 0.4163 |

**Key findings**
- Class weighting raised fraud **recall** to about 88-92% for all four models, so more frauds were caught.
- It also lowered **precision** a lot (to 5-27%), which means many more false alarms.
- For Random Forest, Decision Tree and Logistic Regression, Average Precision got worse. Gradient Boosting improved from 0.16 to 0.72.
- Which option is better depends on the business cost of a missed fraud versus a false alarm.

## Charts

All charts are saved in the `results/` folder when the notebook runs.

| Chart | File |
|---|---|
| Class distribution | `results/class_distribution.png` |
| Model comparison | `results/model_comparison.png` |
| Confusion matrices | `results/confusion_matrices.png` |
| Precision-Recall curves | `results/precision_recall_curves.png` |
| ROC curves | `results/roc_curves.png` |
| Baseline vs class-weighted | `results/imbalance_handling.png` |
| Feature importance (Random Forest) | `results/feature_importance.png` |

## How to Run

1. Clone this repository.
2. Download `creditcard.csv` from the Kaggle link above and place it in the same folder as the notebook.
3. Install the requirements:
   ```
   pip install numpy pandas scikit-learn matplotlib jupyter
   ```
4. Open `credit_card_fraud_detection.ipynb` and run **Kernel > Restart & Run All**. Gradient Boosting takes a few minutes.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Jupyter Notebook

## Possible Improvements

- Tune hyperparameters with cross-validation
- Try SMOTE or under-sampling
- Test XGBoost or LightGBM
- Choose the decision threshold based on the cost of missed frauds versus false alarms

## Author

**Pothamsetty Suresh Babu**
Email: pothamsuresh02@gmail.com
