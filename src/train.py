"""
Model Training & Evaluation Module.

Trains a Random Forest classifier on preprocessed government service
request data and produces evaluation metrics.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def train_model(
    X_train,
    y_train,
    n_estimators: int = 200,
    max_depth: int | None = 12,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.

    Parameters
    ----------
    X_train : array-like
        Training feature matrix.
    y_train : array-like
        Training target vector.
    n_estimators : int
        Number of trees in the forest.
    max_depth : int or None
        Maximum depth of each tree.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    RandomForestClassifier
        Fitted model.
    """
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_model(clf, X_test, y_test, feature_names: list[str]) -> dict:
    """
    Evaluate the trained classifier and return a results dictionary.

    Parameters
    ----------
    clf : RandomForestClassifier
        Fitted model.
    X_test : array-like
        Test feature matrix.
    y_test : array-like
        Test target vector.
    feature_names : list[str]
        Feature names for importance mapping.

    Returns
    -------
    dict
        Keys: accuracy, precision, recall, f1, confusion_matrix,
        classification_report, feature_importances.
    """
    y_pred = clf.predict(X_test)

    importances = clf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    feature_importances = {
        feature_names[i]: round(float(importances[i]), 4) for i in sorted_idx
    }

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
        "feature_importances": feature_importances,
    }
