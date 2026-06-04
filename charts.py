import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_elbow(elbow_data: dict):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(elbow_data.keys()), list(elbow_data.values()), marker="o", color="#01696f")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_title("Elbow Method")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig

def plot_clusters_pca(pca_df: pd.DataFrame, labels):
    pca_df = pca_df.copy()
    pca_df["Cluster"] = labels
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        s=80,
        edgecolor="white",
        linewidth=0.4,
        ax=ax
    )
    ax.set_title("Customer Segments – PCA Projection")
    fig.tight_layout()
    return fig

def plot_cluster_bar(summary_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(summary_df["Cluster"].astype(str), summary_df["Customers"], color="#01696f")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Count per Cluster")
    fig.tight_layout()
    return fig

def plot_feature_heatmap(summary_df: pd.DataFrame, features: list):
    heat_data = summary_df.set_index("Cluster")[features]
    fig, ax = plt.subplots(figsize=(8, max(3, len(summary_df) * 0.8)))
    sns.heatmap(heat_data, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, linewidths=0.5)
    ax.set_title("Cluster Feature Averages")
    fig.tight_layout()
    return fig