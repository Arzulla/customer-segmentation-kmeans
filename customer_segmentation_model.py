"""
Customer Segmentation Pipeline
================================
Loads customer data, engineers features, finds the optimal number of KMeans
clusters via the elbow method, fits the final model, and persists artefacts.

Usage:
    python customer_segmentation_refactored.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH       = Path("customer_segmentation.csv")
MODEL_OUT       = Path("customer_segmentation_kmeans_model.pkl")
SCALER_OUT      = Path("customer_segmentation_scaler.pkl")
ELBOW_PLOT_OUT  = Path("elbow_plot.png")

REFERENCE_YEAR  = 2026
TODAY           = pd.Timestamp.today().normalize()

SPEND_COLS = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
CAMPAIGN_COLS = [
    "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
    "AcceptedCmp4", "AcceptedCmp5", "Response",
]
FEATURE_COLS = [
    "Age", "Income", "Total_Spending",
    "NumWebPurchases", "NumStorePurchases",
    "NumWebVisitsMonth", "Recency",
]

CLUSTER_RANGE   = range(2, 11)   # inclusive of 10
N_CLUSTERS      = 6
RANDOM_STATE    = 42

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    """Load CSV and perform basic validation."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    log.info("Loaded %d rows, %d columns from %s", *df.shape, path)

    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)
    if dropped:
        log.warning("Dropped %d rows with missing values", dropped)

    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with all derived columns added."""
    df = df.copy()

    # Temporal
    df["Dt_Customer"]    = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    df["Customer_Since"] = (TODAY - df["Dt_Customer"]).dt.days

    # Demographics
    df["Age"]            = REFERENCE_YEAR - df["Year_Birth"]
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]

    # Spend
    df["Total_Spending"]  = df[SPEND_COLS].sum(axis=1)

    # Campaign response (binary: accepted any campaign?)
    df["AcceptedAny"] = df[CAMPAIGN_COLS].any(axis=1).astype(int)

    return df


# ---------------------------------------------------------------------------
# Elbow method
# ---------------------------------------------------------------------------

def compute_inertias(X_scaled: np.ndarray, cluster_range: range) -> dict[int, float]:
    """Fit KMeans for each k and return {k: inertia}."""
    inertias: dict[int, float] = {}
    for k in cluster_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        km.fit(X_scaled)
        inertias[k] = km.inertia_
        log.info("  k=%d → inertia=%.2f", k, km.inertia_)
    return inertias


def plot_elbow(inertias: dict[int, float], out_path: Path) -> None:
    """Save an elbow-method plot."""
    ks      = list(inertias.keys())
    values  = list(inertias.values())

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, values, marker="o", linewidth=2, markersize=6)
    ax.axvline(x=N_CLUSTERS, color="red", linestyle="--",
               label=f"Chosen k={N_CLUSTERS}")
    ax.set_title("Elbow Method – KMeans Inertia")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (Within-cluster SSE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Elbow plot saved to %s", out_path)


# ---------------------------------------------------------------------------
# Model training & persistence
# ---------------------------------------------------------------------------

def fit_final_model(X_scaled: np.ndarray, n_clusters: int) -> KMeans:
    """Fit and return the final KMeans model."""
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init="auto")
    model.fit(X_scaled)
    log.info("Final model fitted with k=%d", n_clusters)
    return model


def save_artefacts(model: KMeans, scaler: StandardScaler) -> None:
    """Persist model and scaler to disk."""
    joblib.dump(model,  MODEL_OUT)
    joblib.dump(scaler, SCALER_OUT)
    log.info("Model  → %s", MODEL_OUT)
    log.info("Scaler → %s", SCALER_OUT)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Feature engineering
    df = engineer_features(df)

    # 3. Prepare feature matrix
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    X = df[FEATURE_COLS].copy()

    # 4. Scale
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    log.info("Feature matrix shape after scaling: %s", X_scaled.shape)

    # 5. Elbow analysis
    log.info("Running elbow analysis over k=%s…", list(CLUSTER_RANGE))
    inertias = compute_inertias(X_scaled, CLUSTER_RANGE)
    plot_elbow(inertias, ELBOW_PLOT_OUT)

    # 6. Fit final model & assign clusters
    model         = fit_final_model(X_scaled, N_CLUSTERS)
    df["Cluster"] = model.labels_

    log.info("Cluster distribution:\n%s", df["Cluster"].value_counts().sort_index())

    # 7. Persist
    save_artefacts(model, scaler)


if __name__ == "__main__":
    main()