"""
clustering.py

Standardizes engineered per-90 features (goals, assists, cards, minutes —
the real metrics available in the Transfermarkt dataset) and runs K-Means
to assign each player a "playing style" cluster. Includes elbow-method and
silhouette-score helpers to choose a sensible k, plus PCA for 2D visualization.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from feature_engineering import build_player_features, FEATURE_COLUMNS_FOR_CLUSTERING


def scale_features(df: pd.DataFrame, feature_cols=FEATURE_COLUMNS_FOR_CLUSTERING):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])
    return X, scaler


def elbow_and_silhouette(X, k_range=range(2, 11)):
    """Return (inertias, silhouette_scores) for each k in k_range, to help
    pick the optimal number of clusters."""
    inertias = []
    sil_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X, labels))
    return list(k_range), inertias, sil_scores


def run_kmeans(df: pd.DataFrame, k: int, feature_cols=FEATURE_COLUMNS_FOR_CLUSTERING):
    """Fit K-Means with a chosen k and return the dataframe with cluster
    labels attached, plus 2D PCA coordinates for plotting."""
    X, scaler = scale_features(df, feature_cols)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    result = df.copy()
    result["cluster"] = labels
    result["pca_x"] = coords[:, 0]
    result["pca_y"] = coords[:, 1]

    return result, km, scaler, pca


def label_clusters(df: pd.DataFrame, feature_cols=FEATURE_COLUMNS_FOR_CLUSTERING) -> dict:
    """Generate a human-readable style label for each cluster based on which
    features are most above/below average relative to the whole population."""
    overall_mean = df[feature_cols].mean()
    overall_std = df[feature_cols].std().replace(0, 1)

    labels = {}
    for cluster_id, group in df.groupby("cluster"):
        cluster_mean = group[feature_cols].mean()
        z = (cluster_mean - overall_mean) / overall_std
        top_features = z.sort_values(ascending=False).head(2)

        descriptors = []
        for feat, val in top_features.items():
            if val > 0.3:
                nice_name = feat.replace("_per90", "").replace("_", " ")
                descriptors.append(nice_name)

        if descriptors:
            labels[cluster_id] = "High " + " & ".join(descriptors)
        else:
            labels[cluster_id] = "Balanced / Low-output profile"

    return labels


if __name__ == "__main__":
    df = build_player_features()
    X, _ = scale_features(df)

    ks, inertias, sils = elbow_and_silhouette(X)
    print("k, inertia, silhouette")
    for k, i, s in zip(ks, inertias, sils):
        print(f"{k}: inertia={i:.1f}, silhouette={s:.3f}")

    result, km, scaler, pca = run_kmeans(df, k=5)
    style_labels = label_clusters(result)
    print("\nCluster style labels:")
    for cid, label in style_labels.items():
        print(f"  Cluster {cid}: {label} (n={sum(result['cluster'] == cid)})")
