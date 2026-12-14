from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"

# Load the same saved package twice.
bundle_one = joblib.load(MODEL_PATH)
bundle_two = joblib.load(MODEL_PATH)

test_df = pd.read_csv(TEST_PATH)
features = bundle_one["feature_columns"]
X = test_df[features]

predictions_one = bundle_one["pipeline"].predict(X)
predictions_two = bundle_two["pipeline"].predict(X)

match = np.allclose(predictions_one, predictions_two)
print("Repeat predictions match:", match)

if not match:
    raise AssertionError("Predictions from the saved package do not match.")
