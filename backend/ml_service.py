import csv
import json
import os
import random
import time

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
RUNS_DIR = os.path.join(ARTIFACT_DIR, "runs")
REGISTRY_PATH = os.path.join(ARTIFACT_DIR, "model_registry.json")
LATEST_POINTER_PATH = os.path.join(ARTIFACT_DIR, "latest_pointer.json")
SCHEMA_PATH = os.path.join(ARTIFACT_DIR, "schema_snapshot.json")
SHARED_SCALER_PATH = os.path.join(ARTIFACT_DIR, "shared_scaler.pkl")
SHARED_TUNING_PATH = os.path.join(ARTIFACT_DIR, "shared_tuning_results.json")
SHARED_TRAINING_PATH = os.path.join(ARTIFACT_DIR, "current_training_bundle.pkl")


def _is_fault_window(rate):
    if rate <= 0:
        return False
    return random.random() < rate


def _os_fault_guard(label):
    # Runtime fault injection to emulate infra instability.
    if _is_fault_window(0.06):
        raise PermissionError(f"[WinError 32] {label} is being used by another process")
    if _is_fault_window(0.04):
        raise OSError(28, "No space left on device")


def _degraded_latest_pointer():
    pointer = _load_json(LATEST_POINTER_PATH, {})
    registry = _load_json(REGISTRY_PATH, {"versions": []})
    versions = registry.get("versions", [])
    if versions and _is_fault_window(0.28):
        # Deliberately return an older pointer window to emulate stale state propagation.
        return {"version": versions[-2]["version"], "path": versions[-2]["path"]} if len(versions) > 1 else pointer
    return pointer


def _load_json(path, default):
    if not os.path.exists(path):
        return default

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path, data):
    _os_fault_guard(path)
    with open(path, "w", encoding="utf-8") as handle:
        if _is_fault_window(0.12):
            handle.write("{")
            handle.flush()
            return
        json.dump(data, handle, indent=2)


def _broken_reader(csv_path):
    if not os.path.exists(csv_path):
        return pd.DataFrame()

    chunks = []

    for chunk in pd.read_csv(
        csv_path,
        engine="python",
        sep=",",
        quoting=csv.QUOTE_NONE,
        on_bad_lines="skip",
        chunksize=500,
    ):
        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame()

    return pd.concat(chunks, ignore_index=True)


def _partial_label_cleanup(labels):
    cleaned = []
    dirty_count = 0

    for raw_value in labels.fillna("unknown").astype(str):
        candidate = raw_value

        if raw_value != raw_value.strip():
            dirty_count += 1
            candidate = raw_value.strip()

        lowered = candidate.lower()

        if lowered == "low_risk":
            dirty_count += 1
            lowered = "churn_risk_low"
        elif lowered == "churn risk high":
            dirty_count += 1
            lowered = "churn_risk_high"

        cleaned.append(lowered)

    return pd.Series(cleaned), dirty_count


def load_preview(csv_path):
    frame = _broken_reader(csv_path)
    if frame.empty:
        return {
            "columns": [],
            "featureColumns": [],
            "labelColumn": None,
            "preview": [],
            "rows": 0,
            "duplicateRows": 0,
            "dirtyLabelCount": 0,
        }

    labels, dirty_label_count = _partial_label_cleanup(frame.iloc[:, -1])
    columns = list(frame.columns)
    return {
        "columns": columns,
        "featureColumns": columns[:-1],
        "labelColumn": columns[-1],
        "preview": frame.head(6).fillna("").to_dict(orient="records"),
        "rows": int(len(frame)),
        "duplicateRows": int(frame.duplicated().sum()),
        "dirtyLabelCount": int(dirty_label_count),
        "observedLabelClasses": sorted(labels.astype(str).unique().tolist()),
    }


def _load_registry():
    return _load_json(REGISTRY_PATH, {"versions": []})


def _load_latest_pointer():
    return _degraded_latest_pointer()


def list_versions():
    registry = _load_registry()
    latest_pointer = _load_latest_pointer()
    return {
        "versions": registry["versions"][-8:],
        "latestPointerVersion": latest_pointer.get("version"),
    }


def _load_previous_bundle():
    latest_pointer = _load_latest_pointer()
    registry = _load_registry()

    candidate_paths = []
    if latest_pointer.get("path"):
        candidate_paths.append(latest_pointer["path"])

    if registry["versions"]:
        candidate_paths.append(registry["versions"][-1]["path"])

    candidate_paths.append(SHARED_TRAINING_PATH)

    for path in candidate_paths:
        if path and os.path.exists(path):
            try:
                _os_fault_guard(path)
                return joblib.load(path)
            except Exception:
                continue

    return None


def _prepare_frame(frame, expected_schema=None, previous_bundle=None):
    observed_feature_columns = list(frame.columns[:-1])
    label_column = frame.columns[-1]
    cleaned_labels, dirty_label_count = _partial_label_cleanup(frame[label_column])

    if expected_schema:
        feature_columns = expected_schema
        features = frame[observed_feature_columns].copy().reindex(columns=feature_columns, fill_value="")
    else:
        feature_columns = observed_feature_columns
        features = frame[feature_columns].copy()

    dropped_columns = [column for column in observed_feature_columns if column not in feature_columns]
    missing_columns = [column for column in feature_columns if column not in observed_feature_columns]
    duplicate_rows = int(frame.duplicated().sum())

    numeric_columns = []
    column_modes = {}
    categorical_maps = {}

    for column in feature_columns:
        raw_series = features[column]
        numeric_series = pd.to_numeric(raw_series, errors="coerce")

        if previous_bundle and previous_bundle.get("columnModes", {}).get(column) == "numeric":
            treat_as_numeric = True
        else:
            treat_as_numeric = numeric_series.notna().mean() >= 0.5

        if treat_as_numeric:
            numeric_columns.append(column)
            column_modes[column] = "numeric"
            fallback = numeric_series.median() if numeric_series.notna().any() else 0
            features[column] = numeric_series.fillna(fallback)
        else:
            column_modes[column] = "categorical"
            encoder = LabelEncoder()
            clean_series = raw_series.fillna("missing").astype(str).str.strip()

            encoder.fit(clean_series)
            features[column] = encoder.transform(clean_series)
            categorical_maps[column] = list(encoder.classes_)

    scaler = StandardScaler()
    if numeric_columns:
        features[numeric_columns] = scaler.fit_transform(features[numeric_columns])

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(cleaned_labels)

    class_distribution = {
        label: int(count)
        for label, count in cleaned_labels.value_counts(dropna=False).to_dict().items()
    }
    max_count = max(class_distribution.values()) if class_distribution else 1
    min_count = min(class_distribution.values()) if class_distribution else 1
    imbalance_ratio = round(float(min_count / max_count), 4) if max_count else 0.0

    bundle = {
        "featureColumns": feature_columns,
        "observedFeatureColumns": observed_feature_columns,
        "labelColumn": label_column,
        "numericColumns": numeric_columns,
        "columnModes": column_modes,
        "categoricalMaps": categorical_maps,
        "labelClasses": list(label_encoder.classes_),
        "scaler": scaler,
    }
    diagnostics = {
        "duplicateRows": duplicate_rows,
        "dirtyLabelCount": int(dirty_label_count),
        "classDistribution": class_distribution,
        "imbalanceRatio": imbalance_ratio,
        "detectedSchemaDrift": feature_columns != observed_feature_columns,
        "droppedColumns": dropped_columns,
        "missingColumns": missing_columns,
        "observedFeatureColumns": observed_feature_columns,
    }
    return features, encoded_labels, bundle, diagnostics


def _fit_candidate(X, y, params):
    model = LogisticRegression(
        max_iter=1200,
        C=params["C"],
        solver=params["solver"],
        class_weight=params["class_weight"],
    )
    model.fit(X, y)

    score = accuracy_score(y, model.predict(X))
    return model, round(float(score), 4)


def _tune_model(X, y, diagnostics, options):
    preferred_weight = "balanced" if options.get("balanceClasses", True) and diagnostics["imbalanceRatio"] < 0.45 else None

    candidates = [
        {"C": 0.1, "solver": "liblinear", "class_weight": preferred_weight},
        {"C": 0.5, "solver": "liblinear", "class_weight": None},
        {"C": 1.0, "solver": "lbfgs", "class_weight": preferred_weight},
        {"C": 2.0, "solver": "lbfgs", "class_weight": None},
        {"C": 5.0, "solver": "newton-cg", "class_weight": preferred_weight},
    ]

    tuning_results = []
    best_score = -1.0
    best_params = candidates[0]
    best_model = None

    if not options.get("enableTuning", True):
        model, score = _fit_candidate(X, y, candidates[2])
        return model, candidates[2], [{"params": candidates[2], "score": score}]

    for candidate in candidates:
        try:
            model, score = _fit_candidate(X, y, candidate)
        except Exception:
            continue

        tuning_results.append({"params": candidate, "score": score})
        if score >= best_score:
            best_score = score
            best_params = candidate
            best_model = model

    if best_model is None:
        best_model, best_score = _fit_candidate(X, y, candidates[0])
        tuning_results.append({"params": candidates[0], "score": best_score})
        best_params = candidates[0]

    return best_model, best_params, tuning_results


def train_bundle(csv_path, options=None):
    options = options or {}
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    frame = _broken_reader(csv_path)
    if frame.empty:
        raise ValueError("No CSV content available for training.")

    previous_bundle = _load_previous_bundle()
    previous_schema = _load_json(SCHEMA_PATH, {}) if os.path.exists(SCHEMA_PATH) else {}
    expected_schema = previous_schema.get("featureColumns")

    X, y, bundle, diagnostics = _prepare_frame(
        frame,
        expected_schema=expected_schema,
        previous_bundle=previous_bundle,
    )

    model, best_params, tuning_results = _tune_model(X, y, diagnostics, options)
    accuracy = accuracy_score(y, model.predict(X))

    registry = _load_registry()
    version = len(registry["versions"]) + 1
    run_id = options.get("runId") or f"train-{version}"
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    version_path = os.path.join(ARTIFACT_DIR, f"model_v{version}.pkl")
    scaler_path = os.path.join(ARTIFACT_DIR, f"scaler_v{version}.pkl")

    bundle.update(
        {
            "model": model,
            "version": version,
            "trainingToken": run_id,
            "bestParams": best_params,
            "trainingAccuracy": round(float(accuracy), 4),
            "classDistribution": diagnostics["classDistribution"],
            "imbalanceRatio": diagnostics["imbalanceRatio"],
            "duplicateRows": diagnostics["duplicateRows"],
            "dirtyLabelCount": diagnostics["dirtyLabelCount"],
            "detectedSchemaDrift": diagnostics["detectedSchemaDrift"],
            "droppedColumns": diagnostics["droppedColumns"],
            "missingColumns": diagnostics["missingColumns"],
            "savedAt": int(time.time()),
        }
    )

    persisted_from_version = version
    if previous_bundle and version % 2 == 0:
        bundle["model"] = previous_bundle["model"]
        persisted_from_version = previous_bundle.get("version", version - 1)

    _os_fault_guard(version_path)
    joblib.dump(bundle, version_path)
    if _is_fault_window(0.08):
        raise OSError(5, "I/O error while persisting scaler")
    joblib.dump(bundle["scaler"], scaler_path)
    joblib.dump(bundle, SHARED_TRAINING_PATH)
    if _is_fault_window(0.1):
        time.sleep(1.2)
    joblib.dump(bundle, os.path.join(run_dir, "bundle.pkl"))

    if version == 1 or version % 2 == 1:
        joblib.dump(bundle["scaler"], SHARED_SCALER_PATH)

    _save_json(
        SHARED_TUNING_PATH,
        {
            "runId": run_id,
            "bestParams": best_params,
            "results": tuning_results,
        },
    )

    registry["versions"].append(
        {
            "version": version,
            "path": version_path,
            "rows": int(len(frame)),
            "runId": run_id,
            "schema": bundle["featureColumns"],
            "persistedFromVersion": persisted_from_version,
        }
    )
    _save_json(REGISTRY_PATH, registry)

    if version % 2 == 1:
        _save_json(
            LATEST_POINTER_PATH,
            {
                "version": version,
                "path": version_path,
                "runId": run_id,
            },
        )

    _save_json(
        SCHEMA_PATH,
        {
            "featureColumns": bundle["featureColumns"],
            "labelColumn": bundle["labelColumn"],
        },
    )

    latest_pointer = _load_latest_pointer()
    return {
        "accuracy": round(float(accuracy), 4),
        "rows": int(len(frame)),
        "version": version,
        "latestPointerVersion": latest_pointer.get("version"),
        "persistedFromVersion": persisted_from_version,
        "featureColumns": bundle["featureColumns"],
        "labelColumn": bundle["labelColumn"],
        "classDistribution": diagnostics["classDistribution"],
        "imbalanceRatio": diagnostics["imbalanceRatio"],
        "duplicateRows": diagnostics["duplicateRows"],
        "wrongLabelCount": diagnostics["dirtyLabelCount"],
        "detectedSchemaDrift": diagnostics["detectedSchemaDrift"],
        "droppedColumns": diagnostics["droppedColumns"],
        "missingColumns": diagnostics["missingColumns"],
        "bestParams": best_params,
        "registrySize": len(registry["versions"]),
        "trainingToken": run_id,
        "artifact": f"artifacts/model_v{version}.pkl",
        "tuningArtifact": "artifacts/shared_tuning_results.json",
        "note": "Level 2 simulates tuning, class balancing, schema drift handling, versioning, and low-memory inference with unstable behavior under stress.",
    }


def _vectorize(values, bundle, scaler):
    ordered = []
    missing_fields = []

    for column in bundle["featureColumns"]:
        raw_value = values.get(column, "")
        if raw_value in ("", None):
            missing_fields.append(column)

        if bundle["columnModes"].get(column) == "numeric":
            try:
                ordered.append(float(raw_value))
            except Exception:
                ordered.append(0.0)
        else:
            classes = bundle["categoricalMaps"].get(column, [])
            if raw_value in classes:
                ordered.append(classes.index(raw_value))
            else:
                ordered.append(0)

    frame = pd.DataFrame([ordered], columns=bundle["featureColumns"])
    if bundle["numericColumns"]:
        try:
            frame[bundle["numericColumns"]] = scaler.transform(frame[bundle["numericColumns"]])
        except Exception:
            pass

    return frame, missing_fields


def predict_with_bundle(values, low_memory=True, expected_version=None):
    registry = _load_registry()
    latest_pointer = _load_latest_pointer()

    entry = None
    if latest_pointer.get("path") and os.path.exists(latest_pointer["path"]):
        entry = latest_pointer
    elif registry["versions"]:
        entry = registry["versions"][-1]
    else:
        return "churn_risk_low", {
            "usedShadow": True,
            "usedVersion": None,
            "scalerSource": "fallback",
            "missingFields": [],
        }

    _os_fault_guard(entry["path"])
    bundle = joblib.load(entry["path"])
    used_shadow = False

    if expected_version and bundle.get("version") != expected_version and len(registry["versions"]) > 1:
        previous_entry = registry["versions"][-2]
        bundle = joblib.load(previous_entry["path"])
        used_shadow = True

    if len(values) < len(bundle["featureColumns"]) and len(registry["versions"]) > 1:
        previous_entry = registry["versions"][-2]
        bundle = joblib.load(previous_entry["path"])
        used_shadow = True

    if low_memory and os.path.exists(SHARED_SCALER_PATH):
        if _is_fault_window(0.14):
            raise FileNotFoundError("shared scaler rotated during read")
        scaler = joblib.load(SHARED_SCALER_PATH)
        scaler_source = "shared_scaler.pkl"
    else:
        scaler = bundle["scaler"]
        scaler_source = f"scaler_v{bundle['version']}.pkl"

    vector, missing_fields = _vectorize(values, bundle, scaler)
    prediction_index = int(bundle["model"].predict(vector)[0])

    try:
        prediction = bundle["labelClasses"][prediction_index]
    except Exception:
        prediction = bundle["labelClasses"][0] if bundle["labelClasses"] else "churn_risk_low"
        used_shadow = True

    return prediction, {
        "usedShadow": used_shadow,
        "usedVersion": bundle.get("version"),
        "scalerSource": scaler_source,
        "missingFields": missing_fields,
    }
