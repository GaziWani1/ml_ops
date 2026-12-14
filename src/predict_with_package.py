from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
OUTPUT_PATH = ROOT / "reports" / "packaged_predictions.csv"

# Load the saved bundle. This program does not train a model.
bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
target_column = bundle["target_column"]

# Read the rows that will be used for inference.
incoming_df = pd.read_csv(TEST_PATH)

# Check that every required feature is present.
missing_features = [
    col for col in feature_columns if col not in incoming_df.columns
]
if missing_features:
    raise ValueError(
        f"Incoming data is missing required features: {missing_features}"
    )

# Select features in the same order used during training.
X_new = incoming_df[feature_columns]

# Generate predictions using the fitted Pipeline.
predictions = pipeline.predict(X_new)

# Save predictions and, when available, actual values for comparison.
results = pd.DataFrame({
    "predicted_" + target_column: predictions
})
if target_column in incoming_df.columns:
    results["actual_" + target_column] = incoming_df[target_column].values

OUTPUT_PATH.parent.mkdir(exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

print("Inference completed without retraining.")
print("Rows predicted:", len(results))
print("Saved predictions:", OUTPUT_PATH)
print(results.head())
