import joblib
import numpy as np
from config import MODEL_PATH

model = joblib.load(MODEL_PATH)

def predict(features):
    arr = np.array(features).reshape(1, -1)
    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]
    return pred, prob

if __name__ == "__main__":
    sample = [0]*20
    print(predict(sample))
