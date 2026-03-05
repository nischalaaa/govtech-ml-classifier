"""
GovTech ML Classifier — Main Pipeline
======================================
End-to-end pipeline for predicting SLA compliance of government service
requests using a Random Forest classifier trained on synthetic data.

Usage:
    python main.py
"""

import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from src.generate_data import generate_dataset
from src.preprocess import preprocess
from src.train import evaluate_model, train_model
from src.visualize import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main() -> None:
    print("=" * 60)
    print("  GovTech ML Classifier — Pipeline Execution")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Data Generation
    # ------------------------------------------------------------------
    print("\n[1/5] Generating synthetic dataset …")
    df = generate_dataset(n_samples=1000, random_state=42)
    print(f"      → {len(df)} records generated")
    print(f"      → Target distribution:\n{df['resolved_within_SLA'].value_counts().to_string()}")

    # ------------------------------------------------------------------
    # 2. Preprocessing
    # ------------------------------------------------------------------
    print("\n[2/5] Preprocessing & encoding …")
    X_train, X_test, y_train, y_test, feature_names, encoders = preprocess(df)
    print(f"      → Train set: {X_train.shape[0]} samples")
    print(f"      → Test set : {X_test.shape[0]} samples")
    print(f"      → Features : {feature_names}")

    # ------------------------------------------------------------------
    # 3. Model Training
    # ------------------------------------------------------------------
    print("\n[3/5] Training Random Forest classifier …")
    clf = train_model(X_train, y_train)
    print(f"      → Trees: {clf.n_estimators}  |  Max depth: {clf.max_depth}")

    # ------------------------------------------------------------------
    # 4. Evaluation
    # ------------------------------------------------------------------
    print("\n[4/5] Evaluating model …")
    results = evaluate_model(clf, X_test, y_test, feature_names)

    print(f"\n      Accuracy  : {results['accuracy']}")
    print(f"      Precision : {results['precision']}")
    print(f"      Recall    : {results['recall']}")
    print(f"      F1 Score  : {results['f1']}")
    print(f"\n      Confusion Matrix:\n{results['confusion_matrix']}")
    print(f"\n      Classification Report:\n{results['classification_report']}")
    print(f"      Feature Importances:")
    for feat, imp in results["feature_importances"].items():
        print(f"        {feat:>20s} : {imp:.4f}")

    # ------------------------------------------------------------------
    # 5. Visualization
    # ------------------------------------------------------------------
    print("\n[5/5] Generating visualizations …")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    p1 = plot_confusion_matrix(results["confusion_matrix"], OUTPUT_DIR)
    print(f"      → Saved: {p1}")

    p2 = plot_feature_importance(results["feature_importances"], OUTPUT_DIR)
    print(f"      → Saved: {p2}")

    p3 = plot_class_distribution(df["resolved_within_SLA"].values, OUTPUT_DIR)
    print(f"      → Saved: {p3}")

    print("\n" + "=" * 60)
    print("  Pipeline complete. All outputs saved to ./outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
