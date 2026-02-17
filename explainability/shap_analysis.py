import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

# -----------------------------
# Correct absolute path handling
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "housing.csv")

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load(MODEL_PATH)

# -----------------------------
# Load dataset
# -----------------------------
data = pd.read_csv(DATA_PATH)

# Feature engineering (same as training)
data["house_age"] = 2025 - data["year_built"]

FEATURES = ["area", "bedrooms", "bathrooms", "house_age"]
X = data[FEATURES]

# -----------------------------
# SHAP Explainer
# -----------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# -----------------------------
# Global Feature Importance
# -----------------------------
print("Showing SHAP summary plot...")
shap.summary_plot(shap_values, X)

# -----------------------------
# Individual Prediction Explanation
# -----------------------------
sample = X.iloc[[0]]

print("Showing SHAP explanation for one sample prediction...")
shap.force_plot(
    explainer.expected_value,
    explainer.shap_values(sample),
    sample,
    matplotlib=True
)

plt.show()
