"""
Shared data helpers for the AI305 Saudi Arabia Used Cars project.

Everything here is *rule based* (no statistics are learned from the data),
so it is safe to run BEFORE the train/test split. Anything that learns from
data (imputation values, scaling, encoding) lives inside sklearn Pipelines
and is fitted on the training set only.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
KAGGLE_HANDLE = "turkibintalib/saudi-arabia-used-cars-dataset"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Cleaning thresholds (explained in the EDA notebook and the report)
MIN_PLAUSIBLE_PRICE = 5_000        # SAR. Lower values are monthly installments / down payments
MAX_PLAUSIBLE_MILEAGE = 1_000_000  # km. Higher values are typing errors (e.g. 20,000,000 km)
SMALL_MILEAGE = 1_000              # km. Old cars with < 1,000 km were typed in thousands
LAST_YEAR_FOR_KM_FIX = 2019        # only cars from 2019 or older get the x1000 fix

CATEGORICAL_COLUMNS = ["Make", "Type", "Origin", "Color", "Options",
                       "Fuel_Type", "Gear_Type", "Condition", "Region", "Negotiable"]
NUMERICAL_COLUMNS = ["Year", "Engine_Size", "Mileage", "Price"]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _pick_csv(folder: str) -> str | None:
    """Return the English CSV that holds all 8,248 records (the 'Unclean' file).
    Falls back to the largest English CSV that has a Price column."""
    csvs = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
    if not csvs:
        return None
    best, best_rows = None, -1
    for path in csvs:
        try:
            head = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        if "Price" not in head.columns or "Make" not in head.columns:
            continue
        n_rows = sum(1 for _ in open(path, encoding="utf-8", errors="ignore")) - 1
        if n_rows > best_rows:
            best, best_rows = path, n_rows
    return best


def load_raw_data(verbose: bool = True) -> pd.DataFrame:
    """Download the dataset with kagglehub (as required by the project).
    If there is no internet / Kaggle access, use the copy in data/raw/."""
    path = None
    try:
        import kagglehub
        folder = kagglehub.dataset_download(KAGGLE_HANDLE)
        path = _pick_csv(folder)
    except Exception:
        path = None
    if path is None:
        path = _pick_csv(LOCAL_DATA_DIR)
    if path is None:
        raise FileNotFoundError("Dataset not found. Download it from Kaggle into data/raw/.")
    df = pd.read_csv(path)
    if verbose:
        print(f"Loaded {os.path.basename(path)} -> {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# --------------------------------------------------------------------------
# Rule-based cleaning
# --------------------------------------------------------------------------
def clean_data(raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply the fixed cleaning rules decided in the EDA.

    Returns a new DataFrame with these columns:
      Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type,
      Gear_Type, Condition, Mileage, Region, Price, Negotiable, Price_Status
    Price_Status is 'listed', 'zero' (no price shown: negotiable ad) or 'implausible'.
    """
    df = raw.copy()
    log = []

    # 1) Price: the text 'Negotiable' means the seller did not write a price.
    #    In the cleaned Kaggle file these rows are stored as Price = 0, so we do the same.
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0).astype(float)

    # 2) Duplicates: the same ad posted twice (all columns equal except the URL)
    before = len(df)
    subset = [c for c in df.columns if c != "Link"]
    df = df.drop_duplicates(subset=subset, keep="first")
    log.append(f"removed {before - len(df)} duplicated ads")

    # 3) The URL is only an ID -> not a feature
    if "Link" in df.columns:
        df = df.drop(columns="Link")

    # 4) Mileage typed in thousands: an old car cannot have < 1,000 km
    fix = (df["Mileage"] < SMALL_MILEAGE) & (df["Year"] <= LAST_YEAR_FOR_KM_FIX)
    df.loc[fix, "Mileage"] = df.loc[fix, "Mileage"] * 1000
    log.append(f"multiplied mileage by 1000 for {int(fix.sum())} old cars with < {SMALL_MILEAGE} km")

    # 5) Impossible mileage -> missing (will be imputed inside the pipeline)
    too_big = df["Mileage"] > MAX_PLAUSIBLE_MILEAGE
    df["Mileage"] = df["Mileage"].astype(float)
    df.loc[too_big, "Mileage"] = np.nan
    log.append(f"set mileage to missing for {int(too_big.sum())} cars with > {MAX_PLAUSIBLE_MILEAGE:,} km")

    # 6) Price status
    status = np.where(df["Price"] == 0, "zero",
             np.where(df["Price"] < MIN_PLAUSIBLE_PRICE, "implausible", "listed"))
    df["Price_Status"] = status
    log.append(f"price = 0 (no price shown): {int((status == 'zero').sum())} ads")
    log.append(f"price above 0 but below {MIN_PLAUSIBLE_PRICE:,} SAR (installment, not a full price): "
               f"{int((status == 'implausible').sum())} ads")

    df = df.reset_index(drop=True)
    if verbose:
        print("Cleaning steps:")
        for line in log:
            print("  -", line)
        print(f"Rows after cleaning: {len(df):,}")
    return df


def regression_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for price prediction: only ads with a real listed price."""
    return df[df["Price_Status"] == "listed"].reset_index(drop=True)


def classification_frame(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows usable for classifying `target`: the target must be known.
    A price of 0 or an implausible price becomes missing (NaN) so it can be imputed."""
    out = df[df[target].notna()].copy()
    out.loc[out["Price_Status"] != "listed", "Price"] = np.nan
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Train / test split (always done BEFORE fitting any preprocessing)
# --------------------------------------------------------------------------
def split_regression(df: pd.DataFrame, features: list[str], target: str = "Price"):
    """80/20 split, stratified on price quintiles so cheap and expensive cars
    appear in both sets in the same proportion."""
    bins = pd.qcut(df[target], q=5, labels=False, duplicates="drop")
    return train_test_split(df[features], df[target], test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=bins)


def split_classification(df: pd.DataFrame, features: list[str], target: str):
    """80/20 split, stratified on the class so rare classes appear in both sets."""
    return train_test_split(df[features], df[target], test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=df[target])
