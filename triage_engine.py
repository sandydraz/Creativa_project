"""Prediction engine: same logic as triage_predict_notebook (kept identical to the training feature engineering)."""
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "triage_model.joblib"
VITALS = ("temp", "heart_rate", "resp_rate", "sys_bp", "dias_bp", "spo2", "pain_score")
MISSING_FLAG_VITALS = ("temp", "heart_rate", "resp_rate", "sys_bp", "spo2", "pain_score")
REQUIRED_FIELDS = ("age", "sex")
DIABETES_SOURCE_FIELDS = ("hist_diabetes_t1", "hist_diabetes_t2", "hist_diabetes_unspec")

_bundle = None


def load_bundle() -> dict:
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}. Put triage_model.joblib next to app.py "
                "(created by the deployment-save cell in the project notebook)."
            )
        loaded = joblib.load(MODEL_PATH)
        required = {"pipeline", "threshold", "class_names", "medians", "feature_columns"}
        if not isinstance(loaded, dict) or required.difference(loaded):
            raise ValueError("triage_model.joblib is not the expected deployment bundle.")
        _bundle = loaded
    return _bundle


def category_options() -> Dict[str, list]:
    """Read the categories the model was trained on, so dropdowns always match the training data."""
    defaults = {"ems_arrival": ["Yes", "No", "Unknown"], "episode": ["Unknown"], "is_injury_poison": ["Yes", "No", "Unknown"]}
    try:
        ohe = load_bundle()["pipeline"].named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
        cols = ["sex", "ems_arrival", "episode", "is_injury_poison"]
        found = {c: [str(v) for v in cats] for c, cats in zip(cols, ohe.categories_)}
        for k in defaults:
            if found.get(k):
                defaults[k] = found[k]
    except Exception:
        pass
    return defaults


def history_columns() -> list:
    cols = [c for c in load_bundle()["feature_columns"] if c.startswith("hist_") and c != "hist_diabetes_any"]
    return cols


def _num(value: Any, field: str) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric.") from None
    if not np.isfinite(n):
        raise ValueError(f"{field} must be finite.")
    return n


def _blank(v) -> bool:
    return v is None or v == ""


def build_row(patient: Dict[str, Any], bundle: dict) -> pd.DataFrame:
    miss = [f for f in REQUIRED_FIELDS if _blank(patient.get(f))]
    if miss:
        raise ValueError("Missing required fields: " + ", ".join(miss))
    now = datetime.now()
    row = {"age": _num(patient["age"], "age"), "sex": str(patient["sex"]).strip()}
    if row["sex"] not in ("Male", "Female"):
        raise ValueError("sex must be 'Male' or 'Female'.")
    row["ems_arrival"] = patient.get("ems_arrival") or "Unknown"
    row["episode"] = patient.get("episode") or "Unknown"
    row["is_injury_poison"] = patient.get("is_injury_poison") or "Unknown"
    row["seen_last_72h"] = 0 if _blank(patient.get("seen_last_72h")) else int(_num(patient["seen_last_72h"], "seen_last_72h"))
    row["visit_month"] = int(now.month if _blank(patient.get("visit_month")) else _num(patient["visit_month"], "visit_month"))
    row["day_of_week"] = int(((now.weekday() + 1) % 7 + 1) if _blank(patient.get("day_of_week")) else _num(patient["day_of_week"], "day_of_week"))
    row["chief_complaint_text"] = patient.get("chief_complaint_text") or "Unknown"

    medians = bundle["medians"]
    for v in VITALS:
        val = patient.get(v)
        row[v] = float(medians[v]) if _blank(val) else _num(val, v)
    for v in MISSING_FLAG_VITALS:
        row[f"{v}_missing"] = int(_blank(patient.get(v)))

    hour = patient.get("arrival_hour")
    if _blank(hour):
        hour = now.hour
    hour = int(_num(hour, "arrival_hour"))
    if not 0 <= hour <= 23:
        raise ValueError("arrival_hour must be between 0 and 23.")
    row["arrival_hour"] = hour
    row["is_night"] = int(hour in (22, 23, 0, 1, 2, 3, 4, 5))
    row["is_pediatric"] = int(row["age"] < 18)
    row["is_elderly"] = int(row["age"] >= 65)
    row["shock_index"] = row["heart_rate"] / row["sys_bp"] if row["sys_bp"] != 0 else np.nan
    row["pulse_pressure"] = row["sys_bp"] - row["dias_bp"]
    row["map"] = (row["sys_bp"] + 2 * row["dias_bp"]) / 3
    row["hypoxia"] = int(row["spo2"] < 92)
    row["hypotension"] = int(row["sys_bp"] < 90)
    row["fever"] = int(row["temp"] >= 100.4)

    hist_cols = [c for c in bundle["feature_columns"] if c.startswith("hist_")]
    diabetes_any = max(int(patient.get(c) or 0) for c in DIABETES_SOURCE_FIELDS)
    for c in hist_cols:
        row[c] = diabetes_any if c == "hist_diabetes_any" else int(patient.get(c) or 0)
    row["n_comorbidities"] = sum(int(row.get(c, 0)) for c in hist_cols)
    return pd.DataFrame([row]).reindex(columns=bundle["feature_columns"])


def predict(patient: Dict[str, Any]) -> dict:
    bundle = load_bundle()
    X = build_row(patient, bundle)
    proba = bundle["pipeline"].predict_proba(X)[0]
    model = bundle["pipeline"].named_steps.get("model")
    classes = getattr(model, "classes_", np.arange(len(proba)))
    by_code = {int(c): float(proba[i]) for i, c in enumerate(classes)}
    threshold = float(bundle["threshold"])
    crit = by_code.get(0)
    if crit is None:
        raise ValueError("Model does not expose class code 0 (critical).")
    if crit >= threshold:
        code = 0
    else:
        code = max((c for c in by_code if c != 0), key=lambda c: by_code[c])
    names = bundle["class_names"]
    label_by_code = {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    return {
        "label": label_by_code[code],
        "label_code": code,
        "critical_probability": crit,
        "probabilities": {label_by_code[c]: by_code[c] for c in sorted(by_code) if c in label_by_code},
        "threshold_used": threshold,
        "is_critical_alert": code == 0,
    }
