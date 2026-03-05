"""
Synthetic Data Generator for Government Service Requests.

Generates a structured dataset of 1,000 government service requests
with realistic correlations between features and the SLA resolution target.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REQUEST_TYPES = [
    "License Renewal",
    "Permit Application",
    "Complaint Filing",
    "Information Request",
    "Service Registration",
]

LOCATION_ZONES = ["A", "B", "C", "D", "E"]

# Zone-level efficiency multipliers (simulates regional performance variance)
ZONE_EFFICIENCY = {"A": 0.08, "B": 0.04, "C": 0.00, "D": -0.04, "E": -0.08}

# Request-type difficulty offsets
REQUEST_DIFFICULTY = {
    "License Renewal": 0.06,
    "Information Request": 0.10,
    "Service Registration": 0.02,
    "Permit Application": -0.04,
    "Complaint Filing": -0.10,
}


def generate_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic government service-request dataset.

    Parameters
    ----------
    n_samples : int
        Number of records to generate.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: request_type, location_zone, priority_level,
        assigned_staff, days_open, resolved_within_SLA.
    """
    rng = np.random.default_rng(random_state)

    request_type = rng.choice(REQUEST_TYPES, n_samples)
    location_zone = rng.choice(LOCATION_ZONES, n_samples)
    priority_level = rng.choice([1, 2, 3], n_samples, p=[0.25, 0.50, 0.25])
    assigned_staff = rng.integers(1, 11, size=n_samples)
    days_open = rng.integers(1, 61, size=n_samples)

    # --- Correlated target variable -------------------------------------------
    zone_effect = np.array([ZONE_EFFICIENCY[z] for z in location_zone])
    request_effect = np.array([REQUEST_DIFFICULTY[r] for r in request_type])

    sla_prob = (
        0.50
        + zone_effect
        + request_effect
        - 0.08 * (priority_level - 2)       # higher urgency (1) → harder SLA
        + 0.025 * assigned_staff             # more staff → better chance
        - 0.006 * days_open                  # longer open → worse chance
        + rng.normal(0, 0.12, n_samples)     # stochastic noise
    )
    sla_prob = np.clip(sla_prob, 0.05, 0.95)
    resolved_within_sla = (rng.random(n_samples) < sla_prob).astype(int)

    df = pd.DataFrame(
        {
            "request_type": request_type,
            "location_zone": location_zone,
            "priority_level": priority_level,
            "assigned_staff": assigned_staff,
            "days_open": days_open,
            "resolved_within_SLA": resolved_within_sla,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"Generated {len(df)} records")
    print(df.head(10))
    print(f"\nTarget distribution:\n{df['resolved_within_SLA'].value_counts(normalize=True)}")
