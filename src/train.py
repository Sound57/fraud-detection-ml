import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Preprocessing
df.dropna(subset=['Class'], inplace=True)

scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])
df = df.drop(['Time'], axis=1)

# Split
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

best_model = None
best_score = 0

# Train and evaluate
for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_probs = model.predict_proba(X_test)[:, 1]
    score = roc_auc_score(y_test, y_probs)

    print(f"\n{name}")
    print(classification_report(y_test, model.predict(X_test)))
    print("ROC-AUC:", score)

    if score > best_score:
        best_score = score
        best_model = model

# Feature Importance (if available)
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    plt.bar(range(len(importances)), importances)
    plt.title("Feature Importance")
    plt.show()

# Save best model
joblib.dump(best_model, "model/fraud_model.pkl")

# Save the amount scaler so the UI can use it for simulation
joblib.dump(scaler, "model/amount_scaler.pkl")

print("\nBest model + scaler saved successfully!")