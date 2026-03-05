"""
Preprocessing Pipeline for Government Service Request Data.

Handles encoding of categorical features and train/test splitting
to prepare data for model training and evaluation.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def preprocess(
    df: pd.DataFrame,
    target_col: str = "resolved_within_SLA",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Encode categorical features and split data into train/test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.
    target_col : str
        Name of the binary target column.
    test_size : float
        Proportion of data reserved for testing.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test : array-like
        Processed feature matrices and target vectors.
    feature_names : list[str]
        Ordered list of feature names after encoding.
    encoders : dict
        Mapping of column name → fitted LabelEncoder (for interpretability).
    """
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, feature_names, encoders
