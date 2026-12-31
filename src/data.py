"""Load a fixed UCI snapshot and keep identical feature profiles together."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "churn.csv"
MODEL = ROOT / "artifacts" / "model.joblib"
REPORTS = ROOT / "reports"
URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
DIGEST = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
SEED = 42
FEATURES = [
    "call_failure",
    "complains",
    "subscription_length",
    "charge_amount",
    "seconds_of_use",
    "frequency_of_use",
    "frequency_of_sms",
    "distinct_called_numbers",
    "age_group",
    "tariff_plan",
    "status",
    "customer_value",
]
CODES = {
    "complains": [0, 1],
    "tariff_plan": [1, 2],
    "status": [1, 2],
    "age_group": list(range(1, 6)),
    "charge_amount": list(range(11)),
}


def load():
    """Cache the original CSV locally. Fail visibly if the source changes."""
    if DATA.exists():
        raw = DATA.read_bytes()
    else:
        with (
            urlopen(URL, timeout=45) as response,
            ZipFile(BytesIO(response.read())) as archive,
        ):
            raw = archive.read("Customer Churn.csv")
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError(
            "Unexpected CSV checksum. Check the UCI snapshot before training."
        )
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(raw)
    return normalize(pd.read_csv(BytesIO(raw)))


def normalize(frame):
    frame = frame.copy()
    frame.columns = (
        frame.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    )
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names after normalization.")
    return frame


def validate(frame):
    """Accept the original UCI headers or the normalized sample CSV headers."""
    frame = normalize(frame)
    if frame.empty:
        raise ValueError("Supply one or more profiles.")
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    X = frame[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(X.values).all() or (X < 0).any().any():
        raise ValueError("Expected finite, nonnegative numbers in all input fields.")
    if (X.drop(columns="customer_value") % 1 != 0).any().any():
        raise ValueError("Only customer_value may contain decimals.")
    for col, codes in CODES.items():
        if not X[col].isin(codes).all():
            raise ValueError(f"Invalid {col}. Allowed codes are {codes}.")
    return X


def split(frame):
    """The label informs stratification only. It never defines a group."""
    pairs = frame[["age_group", "age"]].drop_duplicates()
    if pairs.age.duplicated().any() or pairs.age_group.duplicated().any():
        raise ValueError("Review the age mapping before discarding age.")
    X, y = validate(frame), frame["churn"].astype(int)
    groups = X.groupby(FEATURES, sort=True).ngroup()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(cv.split(X, y, groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise RuntimeError("A feature profile crossed the holdout boundary.")
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test], groups.iloc[train]


def engineer(X):
    """Compute ratios row by row so training and inference share one definition."""
    out = X.copy()
    calls = X.frequency_of_use.replace(0, np.nan)
    out["seconds_per_call"] = (X.seconds_of_use / calls).fillna(0)
    out["failures_per_call"] = (X.call_failure / calls).fillna(0)
    out["contacts_per_call"] = (X.distinct_called_numbers / calls).fillna(0)
    out["total_interactions"] = X.frequency_of_use + X.frequency_of_sms
    out["no_calls"] = X.frequency_of_use.eq(0).astype(int)
    return out
