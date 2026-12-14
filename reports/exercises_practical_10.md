# Practical 10: Student Exercises A–C Answers

## Exercise A: Explain API Concepts
* **What an API does and why our model is exposed through one**:
  * An API (Application Programming Interface) defines a standard contract for software applications to request operations and receive structured responses. Exposing our PM2.5 forecasting model through an HTTP API lets non-Python clients (web apps, mobile apps, dashboards) request predictions without needing direct access to Python, scikit-learn, or the `.joblib` file.
* **Client and Server in This Practical**:
  * **Client**: Swagger UI (`/docs`) or an HTTP client sending requests.
  * **Server**: The Uvicorn ASGI server running the FastAPI application (`src.api:app`).
* **GET vs. POST**:
  * **GET** retrieves status or information without sending a request body (e.g., `GET /`, `GET /health`).
  * **POST** sends a JSON payload in the request body so the server can compute and return a result (e.g., `POST /predict`).
* **What JSON is and why `/predict` receives it**:
  * JSON (JavaScript Object Notation) is a lightweight, language-independent text format for structured key-value data. Receiving JSON allows any web or mobile client to pass feature names and numeric values cleanly.
* **Roles of FastAPI, Uvicorn, and Pydantic**:
  * **FastAPI**: Defines the web API routes, OpenAPI schema, and Swagger UI.
  * **Uvicorn**: Runs the HTTP/ASGI server that listens on a host and port for incoming requests.
  * **Pydantic**: Validates request and response schemas and types (`dict[str, float | None]`), returning HTTP 422 on invalid input.
* **Why the model is loaded at startup**:
  * Loading `models/pm25_model.joblib` once when `src/api.py` starts avoids slow repeated disk I/O on every prediction request and ensures inference never triggers retraining (`fit()`).

---

## Exercise B: Observed API Testing Results
* **`GET /`** (`200 OK`):
  ```json
  {"message": "Beijing PM2.5 Prediction API is running", "documentation": "/docs"}
  ```
* **`GET /health`** (`200 OK`):
  ```json
  {"status": "healthy", "model_loaded": true, "station": "Aotizhongxin", "target": "PM2.5_next_hour", "number_of_features": 4}
  ```
* **`POST /predict` (Valid payload from `reports/api_request_example.json`)** (`200 OK`):
  ```json
  {"predicted_pm25_next_hour": 17.163039723487103, "target_column": "PM2.5_next_hour", "model_name": "Ridge", "station": "Aotizhongxin", "forecast_horizon": "1 hour"}
  ```
* **`POST /predict` (Missing `hour_of_day`)** (`422 Unprocessable Entity`):
  ```json
  {"detail": {"missing_features": ["hour_of_day"], "unexpected_features": []}}
  ```
* **`POST /predict` (Unexpected `made_up_feature`)** (`422 Unprocessable Entity`):
  ```json
  {"detail": {"missing_features": [], "unexpected_features": ["made_up_feature"]}}
  ```
* **`POST /predict` (Invalid type `"PM2.5": "high"`)** (`422 Unprocessable Entity`):
  ```json
  {"detail": [{"type": "float_parsing", "loc": ["body", "features", "PM2.5"], "msg": "Input should be a valid number, unable to parse string as a number", "input": "high"}]}
  ```

---

## Exercise C: Short Written Answers
* **What happens between `POST /predict` and receiving the JSON response**:
  1. Client sends HTTP `POST /predict` with a JSON body.
  2. Uvicorn passes the request to FastAPI.
  3. Pydantic validates that `features` is a `dict[str, float | None]`.
  4. The `predict` endpoint checks for missing or unexpected feature names (raising HTTP 422 if any exist).
  5. Features are ordered into a single-row `pandas.DataFrame` matching `feature_columns`.
  6. The pre-loaded `Pipeline` runs `predict()` (imputing, scaling, and applying Ridge weights).
  7. FastAPI serializes `PredictionResponse` into JSON with HTTP 200.
* **Why feature names and order must match the model package**:
  * Scikit-learn pipelines map columns positionally during `predict()`; mismatched or reordered columns would pass values into the wrong regression coefficients or fail.
* **What `/health` provides**:
  * Reports service status (`"healthy"`), whether the model pipeline is loaded (`true`), station name (`"Aotizhongxin"`), target column (`"PM2.5_next_hour"`), and expected feature count (`4`).
* **Why `127.0.0.1` is used**:
  * `127.0.0.1` (localhost) binds the server strictly to the local machine so external network hosts cannot access the classroom development server.
* **What would happen if `models/pm25_model.joblib` were deleted**:
  * `src/api.py` checks `MODEL_PATH.exists()` at import/startup and raises `FileNotFoundError("Model package not found. Complete Practical 09 first.")`, preventing the API from starting without a model.
