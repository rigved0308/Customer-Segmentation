import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def load_and_clean(df: pd.DataFrame, features: list):
    X = df[features].dropna().copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled

def run_elbow(X_scaled, k_range=range(2, 11)):
    result = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        result[k] = km.inertia_
    return result

def run_kmeans(X_scaled, k: int):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    return labels, score, km

def get_cluster_summary(X: pd.DataFrame, labels, features: list):
    df2 = X.copy()
    df2["Cluster"] = labels
    summary = df2.groupby("Cluster")[features].mean().round(2)
    summary["Customers"] = df2["Cluster"].value_counts().sort_index()
    return summary.reset_index()

def get_pca_coords(X_scaled):
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    return pd.DataFrame(coords, columns=["PC1", "PC2"])

def get_business_label(row, summary_df: pd.DataFrame, features: list):
    parts = []
    for feat in features:
        vals = summary_df[feat]
        if row[feat] >= vals.quantile(0.67):
            parts.append(f"high {feat.lower()}")
        elif row[feat] <= vals.quantile(0.33):
            parts.append(f"low {feat.lower()}")
        else:
            parts.append(f"medium {feat.lower()}")
    return ", ".join(parts)

def get_marketing_advice(row, summary_df: pd.DataFrame):
    inc_col = "Annual Income (k$)"
    spd_col = "Spending Score (1-100)"
    if inc_col not in summary_df.columns or spd_col not in summary_df.columns:
        return "Use differentiated campaigns based on the dominant feature levels."

    hi_inc = summary_df[inc_col].quantile(0.67)
    lo_inc = summary_df[inc_col].quantile(0.33)
    hi_spd = summary_df[spd_col].quantile(0.67)
    lo_spd = summary_df[spd_col].quantile(0.33)

    inc = row.get(inc_col, 0)
    spd = row.get(spd_col, 0)

    if inc >= hi_inc and spd >= hi_spd:
        return "Premium customers. Target with loyalty rewards, VIP offers, and early product access."
    elif inc >= hi_inc and spd <= lo_spd:
        return "High earners with low spending. Target with product education, upselling, and conversion campaigns."
    elif inc <= lo_inc and spd >= hi_spd:
        return "Budget-conscious but highly engaged. Target with discounts, referral programs, and bundle deals."
    elif inc <= lo_inc and spd <= lo_spd:
        return "Low engagement segment. Re-activate with email campaigns and limited-time offers."
    else:
        return "Mainstream stable segment. Target with seasonal promotions and broad awareness campaigns."

def get_primary_target(summary_df: pd.DataFrame):
    df = summary_df.copy()
    inc = "Annual Income (k$)"
    spd = "Spending Score (1-100)"
    if inc in df.columns and spd in df.columns:
        df["_score"] = 0.55 * df[spd] + 0.45 * df[inc]
    else:
        df["_score"] = df.iloc[:, 1]
    return int(df.sort_values("_score", ascending=False).iloc[0]["Cluster"])