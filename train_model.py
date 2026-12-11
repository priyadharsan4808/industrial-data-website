from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "industrial data.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


def read_dataset(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode the dataset")


def find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {str(c).strip().lower().replace("_", " "): c for c in columns}
    for candidate in candidates:
        key = candidate.lower().replace("_", " ")
        if key in lookup:
            return lookup[key]
        for normalized, original in lookup.items():
            if key in normalized:
                return original
    return None


def prepare_industrial_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    machine_col = find_column(list(df.columns), ("machine_id", "asset_id", "equipment_id", "device_id", "product_id", "row_id"))
    type_col = find_column(list(df.columns), ("machine_type", "equipment_type", "sub_category", "sub-category", "category", "product_name"))
    time_col = find_column(list(df.columns), ("timestamp", "date", "order_date", "datetime", "time"))
    temp_col = find_column(list(df.columns), ("temperature", "temp", "air_temperature", "process_temperature"))
    vib_col = find_column(list(df.columns), ("vibration", "vibration_level", "rpm") )
    pressure_col = find_column(list(df.columns), ("pressure",))
    hours_col = find_column(list(df.columns), ("operating_hours", "machine_hours", "runtime", "usage_hours"))
    status_col = find_column(list(df.columns), ("machine_status", "failure", "target", "status", "condition"))

    out = pd.DataFrame()
    out["Machine ID"] = df[machine_col].astype(str) if machine_col else [f"M-{i+1:04d}" for i in range(len(df))]
    out["Machine Type"] = df[type_col].astype(str) if type_col else "General Equipment"

    if time_col:
        out["Timestamp"] = pd.to_datetime(df[time_col], errors="coerce", dayfirst=False)
    else:
        out["Timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(len(df)) % 365, unit="D")

    # When real sensor columns exist, use them directly. Otherwise, clearly label
    # a deterministic analytical proxy derived from the available operational fields.
    proxy_note = "Real industrial sensor columns were not found; transparent analytical proxies were generated for demonstration."
    sales_col = find_column(list(df.columns), ("sales", "load", "amount"))
    qty_col = find_column(list(df.columns), ("quantity", "count"))
    discount_col = find_column(list(df.columns), ("discount",))
    profit_col = find_column(list(df.columns), ("profit", "margin"))

    sales = pd.to_numeric(df[sales_col], errors="coerce").fillna(0) if sales_col else pd.Series(np.ones(len(df)))
    quantity = pd.to_numeric(df[qty_col], errors="coerce").fillna(0) if qty_col else pd.Series(np.ones(len(df)))
    discount = pd.to_numeric(df[discount_col], errors="coerce").fillna(0) if discount_col else pd.Series(np.zeros(len(df)))
    profit = pd.to_numeric(df[profit_col], errors="coerce").fillna(0) if profit_col else pd.Series(np.ones(len(df)))

    sales_norm = (sales - sales.min()) / ((sales.max() - sales.min()) or 1)
    loss_ratio = (-profit.clip(upper=0) / (sales.abs() + 1)).clip(0, 1)
    deterministic_noise = np.random.default_rng(42).normal(0, 1, len(df))

    out["Temperature C"] = pd.to_numeric(df[temp_col], errors="coerce") if temp_col else (54 + 24 * sales_norm + 12 * discount + deterministic_noise)
    out["Vibration mm/s"] = pd.to_numeric(df[vib_col], errors="coerce") if vib_col else (1.2 + 0.24 * quantity.clip(upper=14) + 2.0 * discount + 1.8 * loss_ratio + deterministic_noise * 0.25)
    out["Pressure bar"] = pd.to_numeric(df[pressure_col], errors="coerce") if pressure_col else (4.2 + 1.8 * discount + 1.2 * sales_norm + 1.4 * loss_ratio + deterministic_noise * 0.15)
    if hours_col:
        out["Operating Hours"] = pd.to_numeric(df[hours_col], errors="coerce")
    else:
        out["Operating Hours"] = quantity.groupby(out["Machine ID"] if "Machine ID" in out else quantity.index).cumsum()
        out["Operating Hours"] = 100 + out["Operating Hours"] * 18

    out[["Temperature C", "Vibration mm/s", "Pressure bar", "Operating Hours"]] = out[["Temperature C", "Vibration mm/s", "Pressure bar", "Operating Hours"]].apply(pd.to_numeric, errors="coerce").fillna(0)

    if status_col:
        status = df[status_col].astype(str).str.lower()
        failure_tokens = ["fail", "critical", "fault", "broken", "yes", "1", "1.0", "error"]
        out["Historical Failure"] = status.apply(lambda x: int(any(token in x for token in failure_tokens)))
        has_real_target = out["Historical Failure"].nunique() > 1
    else:
        has_real_target = False

    if not has_real_target:
        stress = (
            0.38 * ((out["Temperature C"] - out["Temperature C"].median()) / (out["Temperature C"].std() or 1))
            + 0.32 * ((out["Vibration mm/s"] - out["Vibration mm/s"].median()) / (out["Vibration mm/s"].std() or 1))
            + 0.20 * ((out["Pressure bar"] - out["Pressure bar"].median()) / (out["Pressure bar"].std() or 1))
            + 0.10 * loss_ratio
        )
        threshold = float(np.quantile(stress, 0.82))
        out["Historical Failure"] = (stress >= threshold).astype(int)
        proxy_note += " A historical failure proxy was also derived from operating stress because no valid failure target was provided."

    out["Timestamp"] = out["Timestamp"].fillna(pd.Timestamp("2026-01-01"))
    out["Machine Type"] = out["Machine Type"].fillna("General Equipment").astype(str)

    meta = {
        "source_rows": len(df),
        "source_columns": list(df.columns),
        "real_sensor_columns": bool(temp_col and vib_col and pressure_col),
        "real_target": has_real_target,
        "proxy_note": proxy_note,
    }
    return out, meta


def calculate_metrics(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def main():
    raw = read_dataset(DATA_PATH)
    clean, meta = prepare_industrial_data(raw)
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna()
    clean.to_csv(REPORT_DIR / "cleaned_industrial_data.csv", index=False)

    feature_columns = ["Temperature C", "Vibration mm/s", "Pressure bar", "Operating Hours", "Machine Type"]
    X = clean[feature_columns]
    y = clean["Historical Failure"]

    if y.nunique() < 2:
        raise ValueError("The failure target contains only one class. Add a failure/target column to train the models.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    numeric = ["Temperature C", "Vibration mm/s", "Pressure bar", "Operating Hours"]
    categorical = ["Machine Type"]
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1),
    }

    results = {}
    for name, classifier in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = calculate_metrics(y_test, pred)

        safe_name = name.lower().replace(" ", "_")
        joblib.dump({"pipeline": pipe, "feature_columns": feature_columns, "meta": meta}, MODEL_DIR / f"{safe_name}.joblib")

    comparison = pd.DataFrame({
        name: {metric: values[metric] for metric in ("accuracy", "precision", "recall", "f1")}
        for name, values in results.items()
    }).T
    comparison.to_csv(REPORT_DIR / "model_comparison.csv")

    report = {"dataset_meta": meta, "dataset_shape": list(clean.shape), "target_counts": clean["Historical Failure"].value_counts().to_dict(), "models": results}
    (REPORT_DIR / "model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
