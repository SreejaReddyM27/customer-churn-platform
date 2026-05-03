import joblib
import shap
from config import MODEL_PATH, EXPLAINER_PATH

model = joblib.load(MODEL_PATH)
explainer = joblib.load(EXPLAINER_PATH)

def explain(X):
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values[1], X)
