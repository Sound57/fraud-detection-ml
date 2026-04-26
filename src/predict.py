import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import joblib
from src.utils import risk_category

# Load model
model = joblib.load("model/fraud_model.pkl")

import numpy as np

def predict_transaction(features: list, threshold: float) -> dict:
    """
    features: list of 29 floats [V1..V28, Amount_scaled]
    threshold: float between 0 and 1
    """
    arr = np.array(features, dtype=np.float64).reshape(1, -1)  # shape (1, 29)  # 🔥 VERY IMPORTANT

    prob = model.predict_proba(arr)[0][1]

    label = "FRAUD" if prob > threshold else "SAFE"

    return {
    "label": label,
    "probability": float(prob),
    "risk_level": risk_category(prob)
}

# Example test
if __name__ == "__main__":
    sample = np.random.normal(0, 1, 29)
    result = predict_transaction(sample, threshold=0.5)

    print("\nSample Prediction:")
    print(result)