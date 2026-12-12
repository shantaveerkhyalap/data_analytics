"""Machine learning pipeline: factor importance, placement classification, salary regression, and prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import ARTIFACTS_DIR, RANDOM_SEED


LEAKAGE_COLUMNS = {"sl_no", "status", "salary"}

FRIENDLY_FEATURE_NAMES = {
    "ssc_p": "10th Grade % (ssc_p)",
    "hsc_p": "12th Grade % (hsc_p)",
    "degree_p": "Degree / CGPA % (degree_p)",
    "mba_p": "MBA % (mba_p)",
    "etest_p": "Skills / Employability Test (etest_p)",
    "workex": "Internships / Work Exp (workex)",
    "degree_t": "Branch / Degree Type (degree_t)",
    "specialisation": "MBA Specialisation (specialisation)",
    "hsc_s": "12th Stream (hsc_s)",
    "ssc_b": "10th Board (ssc_b)",
    "hsc_b": "12th Board (hsc_b)",
    "gender": "Gender (gender)",
}


def _friendly_name(col: str) -> str:
    return FRIENDLY_FEATURE_NAMES.get(col, col)


def _aggregate_feature_importance(feature_names: list[str], importances: np.ndarray, orig_cols: list[str]) -> list[dict[str, Any]]:
    """Aggregate one-hot encoded importances back to original source columns."""
    totals: dict[str, float] = {col: 0.0 for col in orig_cols}
    for fname, imp in zip(feature_names, importances):
        clean_name = fname.split("__", 1)[-1]
        matched = None
        for col in sorted(orig_cols, key=len, reverse=True):
            if clean_name == col or clean_name.startswith(f"{col}_"):
                matched = col
                break
        if matched is not None:
            totals[matched] += float(abs(imp))

    grand_total = sum(totals.values()) or 1.0
    ranked = [
        {
            "feature": col,
            "label": _friendly_name(col),
            "importance": round(val / grand_total, 4),
            "importance_pct": round(val / grand_total * 100, 1),
        }
        for col, val in totals.items()
    ]
    ranked.sort(key=lambda x: x["importance"], reverse=True)
    return ranked


def compute_factor_importance(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Compute statistical correlations and group-spread rankings for placement and salary (FR9)."""
    y_placed = (clean_df["status"] == "Placed").astype(int)

    numeric_candidates = [
        c for c in clean_df.select_dtypes(include=[np.number]).columns
        if c not in LEAKAGE_COLUMNS
    ]

    placement_corrs: list[dict[str, Any]] = []
    for col in numeric_candidates:
        series = pd.to_numeric(clean_df[col], errors="coerce")
        valid = series.notna()
        if valid.sum() >= 5 and series[valid].nunique() > 1:
            r, p_val = stats.pearsonr(series[valid], y_placed[valid])
            placed_mean = float(series[clean_df["status"] == "Placed"].mean())
            unplaced_mean = float(series[clean_df["status"] != "Placed"].mean())
            placement_corrs.append(
                {
                    "feature": col,
                    "label": _friendly_name(col),
                    "type": "numeric",
                    "correlation": round(float(r), 4),
                    "abs_correlation": round(abs(float(r)), 4),
                    "p_value": round(float(p_val), 5),
                    "placed_mean": round(placed_mean, 2),
                    "unplaced_mean": round(unplaced_mean, 2),
                    "direction": "Positive" if r >= 0 else "Negative",
                }
            )

    # Include workex binary correlation as well
    if "workex" in clean_df.columns:
        wx_bin = (clean_df["workex"].astype(str).str.lower() == "yes").astype(int)
        if wx_bin.nunique() > 1:
            r, p_val = stats.pearsonr(wx_bin, y_placed)
            yes_rate = float(y_placed[wx_bin == 1].mean() * 100)
            no_rate = float(y_placed[wx_bin == 0].mean() * 100)
            placement_corrs.append(
                {
                    "feature": "workex",
                    "label": _friendly_name("workex"),
                    "type": "categorical_binary",
                    "correlation": round(float(r), 4),
                    "abs_correlation": round(abs(float(r)), 4),
                    "p_value": round(float(p_val), 5),
                    "placed_mean": round(yes_rate, 1),
                    "unplaced_mean": round(no_rate, 1),
                    "direction": "Positive" if r >= 0 else "Negative",
                }
            )

    # Categorical group placement spread
    categorical_candidates = [
        c for c in ("specialisation", "degree_t", "hsc_s", "gender", "ssc_b", "hsc_b")
        if c in clean_df.columns
    ]
    categorical_placement_spread: list[dict[str, Any]] = []
    for col in categorical_candidates:
        grp = clean_df.groupby(col)["status"].apply(lambda s: (s == "Placed").mean() * 100)
        counts = clean_df[col].value_counts().to_dict()
        if len(grp) >= 2:
            spread = float(grp.max() - grp.min())
            categorical_placement_spread.append(
                {
                    "feature": col,
                    "label": _friendly_name(col),
                    "spread_pct_pts": round(spread, 1),
                    "groups": {
                        str(k): {"placement_rate": round(float(v), 1), "count": int(counts.get(k, 0))}
                        for k, v in grp.items()
                    },
                }
            )
    categorical_placement_spread.sort(key=lambda x: x["spread_pct_pts"], reverse=True)
    placement_corrs.sort(key=lambda x: x["abs_correlation"], reverse=True)

    # Salary correlations strictly on Placed students (Critical Data Rule 4.3)
    placed_df = clean_df[(clean_df["status"] == "Placed") & clean_df["salary"].notna()].copy()
    salary_corrs: list[dict[str, Any]] = []
    if len(placed_df) >= 10:
        for col in numeric_candidates:
            series = pd.to_numeric(placed_df[col], errors="coerce")
            valid = series.notna()
            if valid.sum() >= 5 and series[valid].nunique() > 1:
                r, p_val = stats.pearsonr(series[valid], placed_df.loc[valid, "salary"])
                salary_corrs.append(
                    {
                        "feature": col,
                        "label": _friendly_name(col),
                        "correlation": round(float(r), 4),
                        "abs_correlation": round(abs(float(r)), 4),
                        "p_value": round(float(p_val), 5),
                        "direction": "Positive" if r >= 0 else "Negative",
                    }
                )
        if "workex" in placed_df.columns:
            wx_bin = (placed_df["workex"].astype(str).str.lower() == "yes").astype(int)
            if wx_bin.nunique() > 1:
                r, p_val = stats.pearsonr(wx_bin, placed_df["salary"])
                salary_corrs.append(
                    {
                        "feature": "workex",
                        "label": _friendly_name("workex"),
                        "correlation": round(float(r), 4),
                        "abs_correlation": round(abs(float(r)), 4),
                        "p_value": round(float(p_val), 5),
                        "direction": "Positive" if r >= 0 else "Negative",
                    }
                )
        salary_corrs.sort(key=lambda x: x["abs_correlation"], reverse=True)

    return {
        "placement_correlations": placement_corrs,
        "categorical_placement_spread": categorical_placement_spread,
        "salary_correlations": salary_corrs,
        "placed_sample_size_for_salary": int(len(placed_df)),
        "note": "Correlations measure linear association on this sample and do not imply causation.",
    }


def _build_feature_lists(clean_df: pd.DataFrame, include_gender: bool) -> tuple[list[str], list[str]]:
    excluded = set(LEAKAGE_COLUMNS)
    if not include_gender:
        excluded.add("gender")

    feature_cols = [c for c in clean_df.columns if c not in excluded]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(clean_df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    return num_cols, cat_cols


def train_placement_models(clean_df: pd.DataFrame, include_gender: bool = False) -> dict[str, Any]:
    """Train and compare Logistic Regression, Decision Tree, and Random Forest (FR10, FR11, FR17)."""
    y = (clean_df["status"] == "Placed").astype(int)
    num_cols, cat_cols = _build_feature_lists(clean_df, include_gender=include_gender)
    feature_cols = num_cols + cat_cols
    X = clean_df[feature_cols].copy()

    # Safety assertion: salary must NEVER enter placement features
    assert "salary" not in X.columns, "Data leakage detected: salary must not be in placement features!"

    majority_rate = float(max(y.mean(), 1.0 - y.mean()))
    majority_class = "Placed" if y.mean() >= 0.5 else "Not Placed"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=RANDOM_SEED
        ),
    }

    comparison: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    feature_importance_by_model: dict[str, list[dict[str, Any]]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")

        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else y_pred.astype(float)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        try:
            auc = float(roc_auc_score(y_test, y_prob))
        except Exception:
            auc = 0.0

        # Extract feature importance
        encoded_names = list(pipe.named_steps["prep"].get_feature_names_out())
        model_step = pipe.named_steps["model"]
        if hasattr(model_step, "feature_importances_"):
            raw_imp = model_step.feature_importances_
        elif hasattr(model_step, "coef_"):
            raw_imp = np.abs(model_step.coef_[0])
        else:
            raw_imp = np.ones(len(encoded_names))

        feature_importance_by_model[name] = _aggregate_feature_importance(
            encoded_names, raw_imp, feature_cols
        )

        comparison.append(
            {
                "model_name": name,
                "cv_accuracy_mean": round(float(cv_acc.mean()) * 100, 2),
                "cv_accuracy_std": round(float(cv_acc.std()) * 100, 2),
                "cv_f1_mean": round(float(cv_f1.mean()), 4),
                "test_accuracy": round(acc * 100, 2),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4),
                "confusion_matrix": {
                    "labels": ["Not Placed", "Placed"],
                    "matrix": cm.tolist(),
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                },
                "params": {k: str(v) for k, v in estimator.get_params().items() if k in {"C", "max_iter", "max_depth", "n_estimators", "min_samples_leaf", "random_state"}},
            }
        )

    # Select best model by CV F1, then test accuracy
    comparison.sort(key=lambda m: (m["cv_f1_mean"], m["test_accuracy"]), reverse=True)
    best_summary = comparison[0]
    best_name = best_summary["model_name"]
    best_pipe = fitted_pipelines[best_name]

    # Compute default reference values for prediction UI
    defaults: dict[str, Any] = {}
    for c in num_cols:
        defaults[c] = round(float(clean_df[c].median()), 2)
    for c in cat_cols:
        mode_s = clean_df[c].mode(dropna=True)
        defaults[c] = str(mode_s.iloc[0]) if len(mode_s) else ""

    placed_means = {
        c: round(float(clean_df.loc[clean_df["status"] == "Placed", c].mean()), 2)
        for c in num_cols
    }

    bundle = {
        "pipeline": best_pipe,
        "best_model_name": best_name,
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "defaults": defaults,
        "placed_means": placed_means,
        "gender_excluded": not include_gender,
        "random_seed": RANDOM_SEED,
        "metrics": best_summary,
    }
    model_path = ARTIFACTS_DIR / "placement_model.joblib"
    joblib.dump(bundle, model_path)

    metrics_payload = {
        "random_seed": RANDOM_SEED,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "total_rows": int(len(clean_df)),
        "majority_baseline_accuracy": round(majority_rate * 100, 2),
        "majority_class": majority_class,
        "best_model_name": best_name,
        "best_model": best_summary,
        "comparison": comparison,
        "feature_importance": feature_importance_by_model.get(best_name, []),
        "rf_feature_importance": feature_importance_by_model.get("Random Forest", []),
        "features_used": feature_cols,
        "excluded_for_leakage": sorted(list(LEAKAGE_COLUMNS)),
        "gender_excluded": not include_gender,
        "fairness_note": (
            "Gender is analysed in EDA/SQL for equity visibility but excluded from the predictive model "
            "to prevent demographic bias."
            if not include_gender
            else "Gender is included in the predictor (bias-awareness flag active)."
        ),
        "model_artifact_path": str(model_path),
    }

    with open(ARTIFACTS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def train_salary_model(clean_df: pd.DataFrame, include_gender: bool = False) -> dict[str, Any]:
    """Train salary regression model strictly on Placed students (FR18, Critical Data Rule 4.3)."""
    if "salary" not in clean_df.columns:
        return {"available": False, "reason": "No salary column present in dataset."}

    placed_df = clean_df[(clean_df["status"] == "Placed") & clean_df["salary"].notna()].copy()
    if len(placed_df) < 20:
        return {"available": False, "reason": "Insufficient placed students with salary values for regression."}

    y_sal = placed_df["salary"].astype(float)
    num_cols, cat_cols = _build_feature_lists(placed_df, include_gender=include_gender)
    feature_cols = num_cols + cat_cols
    X = placed_df[feature_cols].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_sal, test_size=0.2, random_state=RANDOM_SEED
    )

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    reg_candidates = {
        "Ridge Regression": Ridge(alpha=10.0, random_state=RANDOM_SEED),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=5, min_samples_leaf=3, random_state=RANDOM_SEED
        ),
    }

    reg_results: list[dict[str, Any]] = []
    fitted_regs: dict[str, Pipeline] = {}
    for name, est in reg_candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        cv_mae = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
        pipe.fit(X_train, y_train)
        fitted_regs[name] = pipe
        preds = pipe.predict(X_test)
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        reg_results.append(
            {
                "model_name": name,
                "r2_score": round(r2, 4),
                "mae": round(mae, 0),
                "cv_mae": round(float(cv_mae.mean()), 0),
            }
        )

    reg_results.sort(key=lambda r: r["mae"])
    best_reg = reg_results[0]
    best_pipe = fitted_regs[best_reg["model_name"]]

    sal_bundle = {
        "pipeline": best_pipe,
        "best_model_name": best_reg["model_name"],
        "feature_cols": feature_cols,
        "mae": best_reg["mae"],
        "r2_score": best_reg["r2_score"],
    }
    joblib.dump(sal_bundle, ARTIFACTS_DIR / "salary_model.joblib")

    return {
        "available": True,
        "sample_size": int(len(placed_df)),
        "mean_salary": round(float(y_sal.mean()), 0),
        "median_salary": round(float(y_sal.median()), 0),
        "best_model_name": best_reg["model_name"],
        "r2_score": best_reg["r2_score"],
        "mae": best_reg["mae"],
        "comparison": reg_results,
        "note": (
            "Salary varies strongly with external company/role factors not captured in campus grades, "
            "so R² on academic scores alone is modest; MAE indicates expected prediction spread."
        ),
    }


def predict_student(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict placement probability and estimated salary for a student profile (FR14, UC3)."""
    model_path = ARTIFACTS_DIR / "placement_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Placement model not trained yet. Run the pipeline first.")

    bundle = joblib.load(model_path)
    pipe: Pipeline = bundle["pipeline"]
    feature_cols: list[str] = bundle["feature_cols"]
    defaults: dict[str, Any] = bundle["defaults"]
    placed_means: dict[str, float] = bundle.get("placed_means", {})

    row: dict[str, Any] = {}
    for col in feature_cols:
        val = payload.get(col)
        if val is None or val == "":
            row[col] = defaults.get(col)
        elif col in bundle["num_cols"]:
            row[col] = float(val)
        else:
            row[col] = str(val).strip()

    X_one = pd.DataFrame([row])[feature_cols]
    prob = float(pipe.predict_proba(X_one)[0, 1])
    pred_label = "Placed" if prob >= 0.5 else "Not Placed"

    # Build personalized factor feedback comparing student inputs vs placed cohort averages
    contributions: list[dict[str, str]] = []
    for col, friendly in (
        ("degree_p", "Degree / CGPA %"),
        ("ssc_p", "10th Grade %"),
        ("hsc_p", "12th Grade %"),
        ("mba_p", "MBA %"),
        ("etest_p", "Employability Test %"),
    ):
        if col in row and col in placed_means:
            diff = float(row[col]) - float(placed_means[col])
            status_txt = "Above placed avg" if diff >= 0 else "Below placed avg"
            contributions.append(
                {
                    "factor": friendly,
                    "student_value": f"{float(row[col]):.1f}%",
                    "placed_avg": f"{float(placed_means[col]):.1f}%",
                    "delta": f"{diff:+.1f}%",
                    "assessment": status_txt,
                }
            )

    if "workex" in row:
        wx = str(row["workex"])
        contributions.append(
            {
                "factor": "Internships / Work Exp",
                "student_value": wx,
                "placed_avg": "Yes (higher placement rate)",
                "delta": "Boost" if wx.lower() == "yes" else "Neutral/Lower",
                "assessment": "Positive signal" if wx.lower() == "yes" else "Opportunity to improve",
            }
        )

    salary_estimate = None
    sal_path = ARTIFACTS_DIR / "salary_model.joblib"
    if pred_label == "Placed" and sal_path.exists():
        sal_bundle = joblib.load(sal_path)
        sal_pipe: Pipeline = sal_bundle["pipeline"]
        sal_cols: list[str] = sal_bundle["feature_cols"]
        X_sal = pd.DataFrame([{c: row.get(c, defaults.get(c)) for c in sal_cols}])[sal_cols]
        est = float(sal_pipe.predict(X_sal)[0])
        mae = float(sal_bundle.get("mae", 45000))
        salary_estimate = {
            "predicted_salary": round(est, -2),
            "range_low": round(max(150000.0, est - mae), -2),
            "range_high": round(est + mae, -2),
            "mae": round(mae, 0),
        }

    return {
        "prediction": pred_label,
        "placement_probability": round(prob * 100, 1),
        "confidence_band": "High" if abs(prob - 0.5) >= 0.25 else "Moderate",
        "model_used": bundle["best_model_name"],
        "gender_excluded": bundle["gender_excluded"],
        "factor_comparison": contributions,
        "salary_estimate": salary_estimate,
    }
