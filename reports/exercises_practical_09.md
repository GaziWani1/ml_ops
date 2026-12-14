# Practical 09: Student Exercises A–D Answers

## Exercise A: Explain the Concepts
* **Model Training vs. Inference (PM2.5 Example)**:
  * **Training** feeds historical air-quality observations (`PM2.5`, `pm25_lag1`, `pm25_lag2`, `hour_of_day`) and known next-hour targets (`PM2.5_next_hour`) to the Ridge regression pipeline via `fit()`, allowing it to learn imputer medians, scaler means/variances, and regression weights.
  * **Inference** loads the already-trained pipeline and calls `predict()` on new incoming observations to estimate PM2.5 for the following hour without re-fitting or retraining.
* **Serialization and Deserialization**:
  * **Serialization** converts an in-memory Python object (our fitted pipeline and feature schema) into a storable binary file on disk using `joblib.dump()`.
  * **Deserialization** reconstructs that saved file back into a usable Python object in memory using `joblib.load()`.
* **Why Feature Names and Order Must Be Saved**:
  * Scikit-learn pipelines expect numeric arrays with the exact same columns in the exact same sequence used during `fit()`. Saving `feature_columns` alongside the pipeline lets the prediction script validate incoming data, reject incomplete inputs, and reorder columns safely before calling `predict()`.
* **Why Imputation and Scaling Are Kept Inside the Pipeline**:
  * Keeping `SimpleImputer` and `StandardScaler` inside one `Pipeline` ensures they are fitted strictly on training data (preventing test-set leakage) and automatically apply those exact training-learned medians, means, and standard deviations during inference without duplicating preprocessing logic.
* **What Is Recorded in `metadata.json`**:
  * Project/station identifiers, target and ordered feature schema, model type and hyperparameter (`Ridge`, `alpha=1.0`), dataset row counts, evaluation metrics (`MAE`, `RMSE`), SHA-256 hashes of the train/test CSVs, software versions (`Python`, `pandas`, `scikit-learn`, `joblib`), UTC creation timestamp, and the linked `mlflow_run_id`.
* **What a SHA-256 Hash Identifies & Why It Is Not a Backup**:
  * A SHA-256 hash is a unique cryptographic fingerprint of the exact bytes in `train.csv` and `test.csv`, allowing us to verify whether the input data changed. It is a one-way digest, not a copy of the data—if the CSV is deleted, the hash cannot reconstruct it (DVC handles data retrieval).

---

## Exercise B: Inspect the Model Package (`models/metadata.json`)
* **Target & Predictors**: `target_column = "PM2.5_next_hour"`, `feature_columns = ["PM2.5", "pm25_lag1", "pm25_lag2", "hour_of_day"]` — documents the exact input/output contract required for valid inference.
* **Model & Hyperparameters**: `model_name = "Ridge"`, `alpha = 1.0` — identifies the algorithm and regularization setting used for this baseline.
* **Row Counts & Metrics**: `training_rows = 23472`, `test_rows = 5031`, `MAE = 10.68506000582047`, `RMSE = 19.750345796603355` — records dataset scale and benchmark accuracy for comparison.
* **Data Fingerprints**:
  * `training_csv_sha256`: `13f7a45d9961f089122b3873d0956d3b4151229a99e859a9a5db407865bcf7a8`
  * `test_csv_sha256`: `a7160c1fd96c0f206ad6d56012a1c9d2179bdeb08919bd52a857a964b33be784`
  * Confirms exact data provenance without storing large CSVs inside metadata.
* **Software Versions**: `Python 3.13.0`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `joblib 1.6.0` — enables reproducing a compatible runtime environment when deserializing `pm25_model.joblib`.
* **Traceability**: `created_utc = 2026-12-14T13:13:28.902794+00:00`, `mlflow_run_id = 6bd78f55acb544aaa9d2206bd56be918` — links the packaged file directly to the tracked MLflow run.

---

## Exercise C: Input Validation Safety
* `predict_with_package.py` checks `[col for col in feature_columns if col not in incoming_df.columns]` and raises a `ValueError` if any required feature is missing.
* **Why stopping with an error is safer**: Silently predicting on incomplete or misaligned columns would either crash deeper in numpy/sklearn with an obscure shape mismatch or feed wrong columns into wrong model weights, producing silent, physically meaningless PM2.5 forecasts.

---

## Exercise D: Inference Without Training
* `predict_with_package.py` calls `joblib.load()` to restore the already-fitted `Pipeline` and calls `pipeline.predict(X_new)` without ever calling `fit()`.
* **Why the model should not be retrained on every prediction request**: Training requires access to historical labeled datasets, consumes compute/time, and could alter model parameters between requests. Separating training from inference keeps predictions fast, deterministic, and consistent across requests.
