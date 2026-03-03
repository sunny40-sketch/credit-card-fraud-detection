Project Title

Credit Card Fraud Detection with Recall-Optimized Thresholding

What It Does

This project builds machine learning models to detect fraudulent credit card transactions using highly imbalanced data. It optimizes decision thresholds to achieve high recall while maintaining acceptable precision, prioritizing fraud detection over false negatives.

Models Used

Logistic Regression (class_weight='balanced')
Handles class imbalance using built-in weighting.

Logistic Regression + SMOTE
Uses synthetic oversampling to rebalance minority fraud cases.

Random Forest (class_weight='balanced')
Tree-based ensemble model evaluated using ROC-AUC and recall-focused threshold tuning.

All models are evaluated using:

Precision

Recall

Classification Report

ROC-AUC

Custom threshold tuning (recall ≥ 0.85 target)

Experiments are tracked using MLflow.

How to Run It
1. Create Environment (Recommended)
conda create -n fraud-detection python=3.11 -y
conda activate fraud-detection
2. Install Dependencies
pip install -r requirements.txt

If installing manually:

pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn mlflow
3. Run the Script

Update the dataset path inside the script:

df = pd.read_csv("path/to/creditcard.csv")

Then run:

python your_script_name.py

MLflow UI can be launched with:

mlflow ui
