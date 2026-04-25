"""Shared data loading and cleaning for the churn project.
"""
import os

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split


ID_COLS = {"customer id", "customerid"}
GEOGRAPHY = {"country", "state", "city", "zip code", "latitude", "longitude"}
NEAR_CONSTANT = {"quarter"}
LEAKY = {
    "customer status",     # Churned/Stayed/Joined — the label restated
    "satisfaction score",  # post-outcome survey
    "cltv",                # customer lifetime value, outcome-derived
}
REDUNDANT = {
    "under 30",          # == (Age < 30)
    "senior citizen",    # == (Age >= 65)
    "dependents",        # == (Number of Dependents > 0)
    "referred a friend", # == (Number of Referrals > 0)
    "total revenue",     # ~0.9 correlation with Total Charges
}

DROP_SET = ID_COLS | GEOGRAPHY | NEAR_CONSTANT | LEAKY | REDUNDANT


def load_raw():
    """Return the full raw Telco dataframe as-is from kagglehub."""
    path = kagglehub.dataset_download("alfathterry/telco-customer-churn-11-1-3")
    csv = [f for f in os.listdir(path) if f.endswith(".csv")][0]
    return pd.read_csv(os.path.join(path, csv))


def load_churn():
    """Return cleaned (X, y, numeric_cols, categorical_cols).

    X has leaky, redundant, ID-like, and high-cardinality geography columns
    removed. Stringy numeric columns (e.g. 'Total Charges' with blank cells)
    are coerced to floats. y is 0/1.
    """
    df = load_raw()

    target_col = "Churn Label" if "Churn Label" in df.columns else "Churn"
    y = df[target_col].map({"Yes": 1, "No": 0}).astype(int)

    drop_cols = [
        c for c in df.columns
        if "churn" in c.lower() or c.lower() in DROP_SET
    ]
    X = df.drop(columns=drop_cols)

    for col in X.select_dtypes(include="object").columns:
        coerced = pd.to_numeric(X[col], errors="coerce")
        if coerced.notna().mean() > 0.9:
            X[col] = coerced

    # Structural NaNs: Offer is null when the customer wasn't offered one,
    # Internet Type is null when they have no internet service. Encode as
    # explicit categories so OneHotEncoder treats "no offer" / "no internet"
    # as their own levels instead of getting filled with the modal category.
    if "Offer" in X.columns:
        X["Offer"] = X["Offer"].fillna("No Offer")
    if "Internet Type" in X.columns:
        X["Internet Type"] = X["Internet Type"].fillna("No Internet")

    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    return X, y, numeric_cols, categorical_cols


def load_split(test_size=0.15, random_state=10):
    """Return the canonical train/test split used across all model notebooks.

    Every model file should call this so the final three-way comparison is
    apples-to-apples.
    """
    X, y, numeric_cols, categorical_cols = load_churn()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, numeric_cols, categorical_cols
