#pip install mlflow
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
import mlflow
from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    roc_auc_score
)

df = pd.read_csv(r"C:\Users\kandu\OneDrive\Pictures\Desktop\Credit_card_fraud\creditcard.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df['Class'].value_counts())
fraud_percentage = df['Class'].mean() * 100
print(fraud_percentage)

plt.figure(figsize=(10, 6))
sns.countplot(x='Class', data=df)
plt.title("Class Distribution")
plt.xlabel("Class (0=Legitimate, 1=Fraud)")
plt.ylabel("Count")
plt.show()

X = df.drop('Class',axis = 1)
y = df['Class']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state = 42 , stratify = y)

scale_cols = ["Time", "Amount"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), scale_cols),
    ],
    remainder='passthrough'  # keeps V1-V28 as is
)

#full_pipeline is commented out, assuming smote_pipeline is intended for predictions
full_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(class_weight='balanced'))
])
full_pipeline.fit(X_train,y_train)
y_pred_bal = full_pipeline.predict(X_test)
print(classification_report(y_test,y_pred_bal))

smote_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression())
])
smote_pipeline.fit(X_train,y_train)
y_pred = smote_pipeline.predict(X_test)
print(classification_report(y_test,y_pred))

y_proba = smote_pipeline.predict_proba(X_test)[:,1]
y_proba_bal = full_pipeline.predict_proba(X_test)[:,1]
best_threshold = 0
best_recall = 0.50
best_precision = 0


for threshold in np.arange(0,0.8,0.01):
    y_th = (y_proba >= threshold).astype(int)
    y_th_bal = (y_proba_bal >= threshold).astype(int)
    recall = recall_score(y_test,y_th)
    recall_bal = recall_score(y_test,y_th_bal)
    precision = precision_score(y_test,y_th)
    precision_bal = precision_score(y_test,y_th_bal)
    if recall >= 0.85 and precision >= best_precision:
        best_threshold = threshold
        best_recall = recall
        best_precision = precision
        print(f"Threshold: {threshold}")
        print(f"Recall: {recall}")
        print(f"Precision: {precision}")

best_threshold_bal = 0
best_recall_bal = 0
best_precision_bal = 0
for threshold in np.arange(0,0.8,0.01):
    y_th_bal = (y_proba_bal >= threshold).astype(int)
    recall_bal = recall_score(y_test,y_th_bal)
    precision_bal = precision_score(y_test,y_th_bal)
    if recall_bal >= 0.85 and precision_bal >= best_precision_bal:
        best_threshold_bal = threshold
        best_recall_bal = recall_bal
        best_precision_bal = precision_bal
        print(f"Threshold_bal: {threshold}")
        print(f"Recall_bal: {recall_bal}")
        print(f"Precision_bal: {precision_bal}")

mlflow.set_experiment("Class weight balance")
with mlflow.start_run(run_name = "class_weight "):
    mlflow.log_param("Threshold",best_threshold_bal)
    mlflow.log_metric("Recall",best_recall_bal)
    mlflow.log_metric("Precision",best_precision_bal)
    mlflow.sklearn.log_model(full_pipeline,"model")
with mlflow.start_run(run_name = "class_weight_smote"):
    mlflow.log_param("Threshold",best_threshold)
    mlflow.log_metric("Recall",best_recall)
    mlflow.log_metric("Precision",best_precision)
    mlflow.sklearn.log_model(smote_pipeline,"model")



random_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(class_weight = 'balanced'))
])
random_pipeline.fit(X_train,y_train)
y_pred_random = random_pipeline.predict(X_test)
print(classification_report(y_test,y_pred_random))
print(roc_auc_score(y_test, random_pipeline.predict_proba(X_test)[:,1]))
print(classification_report(y_test,y_pred_bal))
print(roc_auc_score(y_test, full_pipeline.predict_proba(X_test)[:,1]))

y_proba_random = random_pipeline.predict_proba(X_test)[:,1]
best_threshold_rand = 0
best_recall_rand = 0
best_precision_rand = 0
for threshold in np.arange(0,0.8,0.01):
    y_th_rand = (y_proba_random >= threshold).astype(int)
    recall_rand = recall_score(y_test,y_th_rand)
    precision_rand = precision_score(y_test,y_th_rand)
    if recall_rand >= 0.85 and precision_rand >= best_precision_rand:
        best_threshold_rand = threshold
        best_recall_rand = recall_rand
        best_precision_rand = precision_rand
        print(f"Threshold: {threshold}")
        print(f"Recall: {recall_rand}")
        print(f"Precision: {precision_rand}")

mlflow.set_experiment("Random_forest")
with mlflow.start_run(run_name = "Class_weight_random"):
    mlflow.log_param("n_estimators", 100)  # default is 100
    mlflow.log_param("Threshold",best_threshold_rand)
    mlflow.log_metric("Recall",best_recall_rand)
    mlflow.log_metric("Precision",best_precision_rand)
    mlflow.sklearn.log_model(random_pipeline,"model")
