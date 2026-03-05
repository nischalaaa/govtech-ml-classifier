# GovTech ML Classifier

**A machine learning pipeline for predicting SLA compliance in government service requests using Random Forest classification on synthetic operational data.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Problem Statement

Government agencies process thousands of service requests daily — from license renewals to complaint filings — each subject to Service Level Agreement (SLA) deadlines. Late resolutions erode public trust, increase operational costs, and create cascading backlogs.

This project investigates **whether operational characteristics of a service request — its type, geographic zone, urgency, staffing allocation, and age — can predict SLA compliance** before the deadline passes. Accurate early prediction enables proactive intervention: managers can reallocate resources, escalate at-risk requests, and measurably improve resolution rates.

The classifier is trained on a **synthetic dataset of 1,000 government service requests** with controlled feature-target correlations that mirror real-world operational dynamics.

## Approach & Methodology

### Data Generation

A synthetic dataset is constructed with six fields, embedding domain-realistic correlations:

| Feature                   | Type                    | Description                                                                                      |
| ------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------ |
| `request_type`            | Categorical (5 classes) | License Renewal, Permit Application, Complaint Filing, Information Request, Service Registration |
| `location_zone`           | Categorical (A–E)       | Geographic service zone with varying administrative efficiency                                   |
| `priority_level`          | Ordinal (1–3)           | Urgency tier — higher urgency correlates with tighter (harder) SLA windows                       |
| `assigned_staff`          | Integer (1–10)          | Number of personnel assigned to the request                                                      |
| `days_open`               | Integer (1–60)          | Calendar days the request has been open                                                          |
| **`resolved_within_SLA`** | **Binary (0/1)**        | **Target — whether the request was resolved before the SLA deadline**                            |

The target variable is generated via a **logistic probability function** incorporating:

- Zone-level efficiency multipliers (Zone A outperforms Zone E)
- Request-type difficulty offsets (Information Requests resolve faster than Complaints)
- Staff count positive effect and days-open negative effect
- Gaussian noise for stochastic realism

### Classification Pipeline

1. **Preprocessing** — Label encoding of categorical features; stratified 80/20 train-test split preserving target class ratios
2. **Model** — Random Forest with 200 estimators, max depth 12, balanced class weighting, trained with parallelized fitting
3. **Evaluation** — Accuracy, precision, recall, F1-score, confusion matrix, and Gini-based feature importance ranking

### Key Results

| Metric    | Value |
| --------- | ----- |
| Accuracy  | 58.5% |
| Precision | 57.0% |
| Recall    | 51.6% |
| F1 Score  | 54.1% |

**Feature Importance Ranking:**

| Rank | Feature          | Importance |
| ---- | ---------------- | ---------- |
| 1    | `days_open`      | 0.4074     |
| 2    | `assigned_staff` | 0.2252     |
| 3    | `location_zone`  | 0.1436     |
| 4    | `request_type`   | 0.1368     |
| 5    | `priority_level` | 0.0871     |

> **Interpretation:** `days_open` dominates predictive power — the longer a request remains open, the less likely it resolves within SLA. `assigned_staff` is the second strongest signal, suggesting that staffing levels are a meaningful lever for SLA compliance. The moderate overall accuracy (~58.5%) reflects the intentional noise injected during data generation, demonstrating realistic uncertainty in operational prediction tasks.

## Tech Stack

| Component        | Technology                            |
| ---------------- | ------------------------------------- |
| Language         | Python 3.10+                          |
| Data Handling    | pandas, NumPy                         |
| Machine Learning | scikit-learn (RandomForestClassifier) |
| Visualization    | matplotlib, seaborn                   |
| Data Source      | Synthetic (generated in-pipeline)     |

## Project Structure

```
govtech-ml-classifier/
├── main.py                     # Entry point — runs full pipeline
├── requirements.txt            # Python dependencies
├── README.md
├── src/
│   ├── __init__.py
│   ├── generate_data.py        # Synthetic dataset generation
│   ├── preprocess.py           # Feature encoding & train-test split
│   ├── train.py                # Model training & evaluation
│   └── visualize.py            # Plot generation (confusion matrix, importance, distribution)
└── outputs/
    ├── confusion_matrix.png    # Confusion matrix heatmap
    ├── feature_importance.png  # Feature importance bar chart
    └── class_distribution.png  # Target variable distribution
```

## How to Run

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup & Execution

```bash
# Clone the repository
git clone https://github.com/nischalaaa/govtech-ml-classifier.git
cd govtech-ml-classifier

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python main.py
```

All outputs are saved to the `outputs/` directory automatically.

## Sample Output

### Confusion Matrix

The confusion matrix shows the distribution of correct and incorrect predictions across both classes. The model correctly identifies 68 non-resolved and 49 resolved cases, with 37 false positives and 46 false negatives.

![Confusion Matrix](outputs/confusion_matrix.png)

### Feature Importance

Gini-based feature importance reveals `days_open` as the dominant predictor (0.41), followed by `assigned_staff` (0.23). This aligns with operational intuition — aging requests and understaffing are primary SLA risk factors.

![Feature Importance](outputs/feature_importance.png)

### Target Distribution

The dataset maintains a near-balanced class distribution (52.7% not resolved vs. 47.3% resolved), ensuring the classifier is not biased by class imbalance.

![Class Distribution](outputs/class_distribution.png)

---

## License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).
