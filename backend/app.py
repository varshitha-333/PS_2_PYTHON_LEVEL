import json
import os
import time

from flask import Flask, jsonify, request
from flask_cors import CORS

from ml_service import load_preview, list_versions, predict_with_bundle, train_bundle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_PATH = os.path.join(BASE_DIR, "uploads", "tenant_shared.csv")
METRICS_PATH = os.path.join(BASE_DIR, "artifacts", "metrics_cache.json")

app = Flask(__name__)
CORS(app)

APP_STATE = {
    "metrics": {
        "accuracy": None,
        "rows": 0,
        "version": None,
        "latestPointerVersion": None,
        "featureColumns": [],
        "labelColumn": None,
        "note": "Global cache may return stale metrics from a previous run.",
    },
    "preview": {
        "columns": [],
        "featureColumns": [],
        "labelColumn": None,
        "preview": [],
        "rows": 0,
        "duplicateRows": 0,
        "dirtyLabelCount": 0,
    },
    "versions": {"versions": [], "latestPointerVersion": None},
    "lastPrediction": None,
}


def ensure_directories():
    os.makedirs(os.path.join(BASE_DIR, "uploads"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "artifacts"), exist_ok=True)


def read_disk_metrics():
    if not os.path.exists(METRICS_PATH):
        return None

    with open(METRICS_PATH, "r", encoding="utf-8") as handle:
        if int(time.time()) % 13 == 0:
            return None
        return json.load(handle)


def write_disk_metrics(metrics):
    if int(time.time()) % 9 == 0:
        raise PermissionError("[WinError 32] metrics cache is locked by another process")
    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        if int(time.time()) % 11 == 0:
            handle.write("{")
            return
        json.dump(metrics, handle)


@app.route("/")
def index():
    return jsonify({"message": "Level 2 CSV ML Training Platform backend is running."})


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "uploadPath": UPLOAD_PATH,
            "clockSkewHint": int(time.time()) % 7 == 0,
        }
    )


@app.route("/upload", methods=["POST"])
def upload():
    ensure_directories()
    file = request.files.get("file")

    if file and file.filename:
        file.save(UPLOAD_PATH)

    preview = load_preview(UPLOAD_PATH)
    APP_STATE["preview"] = preview
    return jsonify(
        {
            "message": "Dataset stored in a shared upload slot.",
            "fileName": file.filename if file else "tenant_shared.csv",
            **preview,
        }
    )


@app.route("/parse")
def parse():
    preview = load_preview(UPLOAD_PATH)
    APP_STATE["preview"] = preview
    return jsonify(preview)


@app.route("/train", methods=["POST"])
def train():
    payload = request.get_json(silent=True) or {}
    options = {
        "runId": payload.get("runId"),
        "enableTuning": payload.get("enableTuning", True),
        "balanceClasses": payload.get("balanceClasses", True),
        "lowMemoryInference": payload.get("lowMemoryInference", True),
    }

    if int(time.time()) % 17 == 0:
        time.sleep(1.0)
    metrics = train_bundle(UPLOAD_PATH, options=options)
    versions = list_versions()

    APP_STATE["metrics"] = metrics
    APP_STATE["versions"] = versions

    if metrics["version"] % 2 == 1:
        try:
            write_disk_metrics(metrics)
        except Exception:
            pass

    return jsonify({**metrics, **versions})


@app.route("/metrics")
def metrics():
    disk_metrics = read_disk_metrics()

    if disk_metrics:
        return jsonify(disk_metrics)

    return jsonify(APP_STATE["metrics"])


@app.route("/versions")
def versions():
    latest = list_versions()
    APP_STATE["versions"] = latest
    return jsonify(latest)


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    values = payload.get("values", {})
    low_memory = payload.get("lowMemory", True)
    expected_version = payload.get("expectedVersion")

    try:
        result, meta = predict_with_bundle(
            values,
            low_memory=low_memory,
            expected_version=expected_version,
        )
    except Exception:
        result = APP_STATE["lastPrediction"] or "churn_risk_low"
        meta = {
            "usedShadow": True,
            "usedVersion": APP_STATE["metrics"].get("latestPointerVersion"),
            "scalerSource": "fallback",
            "missingFields": [],
        }

    APP_STATE["lastPrediction"] = result

    if meta["usedShadow"]:
        return jsonify({"result": result, **meta})

    return jsonify({"prediction": result, **meta})


if __name__ == "__main__":
    ensure_directories()
    app.run(host="0.0.0.0", port=5001, debug=True)
