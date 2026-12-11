"""
Helpers shared by the regression and classification notebooks:
preprocessing builders, metrics and small plotting functions.
The pipelines use only scikit-learn classes, so the saved .joblib models
can be loaded by the Flask app without importing this file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric: list[str], categorical: list[str],
                       scale: bool = True, min_frequency: int = 10) -> ColumnTransformer:
    """Numeric: median imputation (+ a 0/1 'was missing' column) then scaling.
    Categorical: missing -> 'Missing', then one-hot encoding. Categories seen fewer
    than `min_frequency` times in the TRAINING data are grouped into one
    'infrequent' column; unseen categories at prediction time go there too."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline(cat_steps), categorical),
    ])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": r2_score(y_true, y_pred),
            "MAPE_%": float(np.mean(np.abs((np.asarray(y_true) - y_pred) / np.asarray(y_true))) * 100)}


def classification_metrics(y_true, y_pred) -> dict:
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "Recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "F1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "F1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0)}


# --------------------------------------------------------------------------
# Association measures used in the EDA
# --------------------------------------------------------------------------
def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramer's V between two categorical columns (0 = no link, 1 = perfect)."""
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else np.nan


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Correlation ratio (eta) between a categorical and a numeric column.
    eta^2 = share of the numeric variance explained by the categories."""
    mask = categories.notna() & values.notna()
    cats, vals = categories[mask], values[mask].astype(float)
    if cats.nunique() < 2:
        return np.nan
    grand = vals.mean()
    groups = vals.groupby(cats)
    between = (groups.count() * (groups.mean() - grand) ** 2).sum()
    total = ((vals - grand) ** 2).sum()
    return float(np.sqrt(between / total)) if total > 0 else np.nan
