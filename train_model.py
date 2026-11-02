import pandas as pd
import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import mlflow
import mlflow.xgboost

# Set MLflow tracking URI to the Docker container
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Fraud_Detection_RealTime")

print("🧠 Generating realistic synthetic data (50,000 transactions)...")
np.random.seed(42)
n_samples = 50000

# Create imbalanced dataset (2% fraud)
y = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])

# REALISTIC DATA: Fraud overlaps with normal transactions
# Normal transactions: $5 to $1000
# Fraud transactions: $50 to $3000 (lots of overlap)
X_amount = np.where(y == 1, np.random.uniform(
    50, 3000, n_samples), np.random.uniform(5, 1000, n_samples))
X_hour = np.random.randint(0, 24, n_samples)

df = pd.DataFrame({'amount': X_amount, 'hour': X_hour, 'is_fraud': y})
X = df[['amount', 'hour']]
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("⚖️ Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Start MLflow Run
with mlflow.start_run():
    print("🚀 Training XGBoost Model...")
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train_resampled, y_train_resampled)

        # 4. Evaluate
    from sklearn.metrics import classification_report, roc_auc_score
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    
    # Get Precision & Recall
    report = classification_report(y_test, y_pred, output_dict=True)
    precision = report['1']['precision']
    recall = report['1']['recall']
    
    print(f"\n📊 AUC-ROC Score: {auc:.4f}")
    print(f"🎯 Precision: {precision:.4f}")
    print(f"🔍 Recall: {recall:.4f}")

    # Log to MLflow (Only once!)
    mlflow.log_param("max_depth", model.max_depth)
    mlflow.log_metric("auc_roc", auc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    
    # Save the model locally first
    joblib.dump(model, 'fraud_model.pkl')
    
    # Log the file as a generic artifact
    mlflow.log_artifact('fraud_model.pkl', artifact_path="fraud_model")
    print("✅ Model logged to MLflow!")
    
