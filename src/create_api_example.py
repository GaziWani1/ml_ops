from pathlib import Path
import json

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
OUTPUT_PATH = ROOT / "reports" / "api_request_example.json"

bundle = joblib.load(MODEL_PATH)
feature_columns = bundle["feature_columns"]

test_df = pd.read_csv(TEST_PATH)

missing = [c for c in feature_columns if c not in test_df.columns]
if missing:
    raise ValueError(f"Test data is missing features: {missing}")

# Take one existing test row and keep the model's feature order.
row = test_df[feature_columns].iloc[0]

# Convert NumPy/Pandas values to JSON-compatible Python values.
feature_values = {}
for column, value in row.items():
    if pd.isna(value):
        feature_values[column] = None
    else:
        feature_values[column] = float(value)

payload = {"features": feature_values}

OUTPUT_PATH.parent.mkdir(exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(payload, indent=4), encoding="utf-8")

print("Example request saved:", OUTPUT_PATH)
print(json.dumps(payload, indent=4))
