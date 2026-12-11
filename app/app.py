"""
Task 4 – Flask API for the Saudi used-cars models.

Routes
  GET  /                -> short description of the API and of the expected inputs
  POST /predict/price   -> best REGRESSION model: predicted price in SAR
  POST /predict/class   -> best CLASSIFICATION model: predicted Gear_Type (default) or Options

The body of a POST request is either ONE car (a JSON object) or many cars:
  {"cars": [ {...}, {...} ]}
For /predict/class add "target": "Gear_Type" or "Options" (default "Gear_Type").
Missing fields are allowed: the model pipeline imputes them, exactly as in training.
"""
import json
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("car-api")

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Load the models once, when the server starts
# ---------------------------------------------------------------------------
def _load(model_file: str, info_file: str):
    model = joblib.load(os.path.join(MODELS_DIR, model_file))
    with open(os.path.join(MODELS_DIR, info_file), encoding="utf-8") as f:
        info = json.load(f)
    log.info("Loaded %s (%s) from %s", info["model_name"], info.get("target"), model_file)
    return model, info


REG_MODEL, REG_INFO = _load("best_regression_model.joblib", "regression_model_info.json")
CLASSIFIERS = {
    "Gear_Type": _load("best_classifier_gear_type.joblib", "classifier_gear_type_info.json"),
    "Options": _load("best_classifier_options.joblib", "classifier_options_info.json"),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class BadRequest(Exception):
    pass


def _cars_from_body(body):
    if not isinstance(body, dict):
        raise BadRequest("The body must be a JSON object.")
    cars = body.get("cars", [body])
    if not isinstance(cars, list) or not cars or not all(isinstance(c, dict) for c in cars):
        raise BadRequest("'cars' must be a non-empty list of JSON objects.")
    return cars


def _to_frame(cars, info):
    """Build the DataFrame the pipeline expects (same columns, same types as in training)."""
    rows, warnings = [], []
    for i, car in enumerate(cars):
        row = {}
        for col in info["features"]:
            value = car.get(col)
            if value in ("", None):
                row[col] = np.nan
                warnings.append(f"car {i}: '{col}' missing -> imputed")
            elif col in info["numeric_features"]:
                try:
                    row[col] = float(value)
                except (TypeError, ValueError):
                    raise BadRequest(f"car {i}: '{col}' must be a number, got {value!r}")
            else:
                row[col] = str(value)
                known = info.get("known_values", {}).get(col)
                if known and row[col] not in known:
                    warnings.append(f"car {i}: {col}={value!r} was not seen in training -> treated as 'infrequent'")
        rows.append(row)
    return pd.DataFrame(rows, columns=info["features"]), warnings


@app.errorhandler(BadRequest)
def _bad_request(err):
    log.warning("400 Bad request: %s", err)
    return jsonify({"error": str(err)}), 400


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return jsonify({
        "service": "AI305 Saudi used cars – prediction API",
        "routes": {
            "POST /predict/price": {"model": REG_INFO["model_name"], "inputs": REG_INFO["features"],
                                    "test_metrics": REG_INFO["test_metrics"]},
            "POST /predict/class": {t: {"model": info["model_name"], "inputs": info["features"],
                                        "classes": info["classes"], "test_metrics": info["test_metrics"]}
                                    for t, (_, info) in CLASSIFIERS.items()},
        },
    })


@app.post("/predict/price")
def predict_price():
    t0 = time.perf_counter()
    cars = _cars_from_body(request.get_json(silent=True))
    X, warnings = _to_frame(cars, REG_INFO)
    prices = REG_MODEL.predict(X)
    out = [{"predicted_price_sar": int(round(float(p), -2))} for p in prices]
    ms = (time.perf_counter() - t0) * 1000
    log.info("/predict/price | %d car(s) | %s | %.1f ms", len(cars), [o["predicted_price_sar"] for o in out], ms)
    return jsonify({"model": REG_INFO["model_name"], "predictions": out, "warnings": warnings})


@app.post("/predict/class")
def predict_class():
    t0 = time.perf_counter()
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("The body must be a JSON object.")
    target = body.get("target", "Gear_Type")
    if target not in CLASSIFIERS:
        raise BadRequest(f"'target' must be one of {list(CLASSIFIERS)}, got {target!r}")
    model, info = CLASSIFIERS[target]
    cars = _cars_from_body(body)
    X, warnings = _to_frame(cars, info)
    labels = model.predict(X)
    out = []
    has_proba = hasattr(model, "predict_proba")
    probas = model.predict_proba(X) if has_proba else None
    for i, label in enumerate(labels):
        item = {f"predicted_{target}": str(label)}
        if probas is not None:
            item["probabilities"] = {str(c): round(float(p), 3) for c, p in zip(model.classes_, probas[i])}
        out.append(item)
    ms = (time.perf_counter() - t0) * 1000
    log.info("/predict/class | target=%s | %d car(s) | %s | %.1f ms", target, len(cars), [str(l) for l in labels], ms)
    return jsonify({"target": target, "model": info["model_name"], "predictions": out, "warnings": warnings})


if __name__ == "__main__":
    # Development server (inside Docker the app runs with gunicorn, see Dockerfile)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
