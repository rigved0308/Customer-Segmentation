import numpy as np
import pandas as pd
import streamlit as st

from model import (
    load_and_clean,
    run_elbow,
    run_kmeans,
    get_cluster_summary,
    get_pca_coords,
    get_business_label,
    get_marketing_advice,
    get_primary_target,
)
from charts import (
    plot_elbow,
    plot_clusters_pca,
    plot_cluster_bar,
    plot_feature_heatmap,
)
from report import build_pdf

st.set_page_config(page_title="Customer Segmentation", layout="wide", page_icon="🛍️")

with st.sidebar:
    st.title("🛍️ Customer Segmentation")
    uploaded = st.file_uploader("Upload your CSV", type=["csv"])
    st.markdown("Or use the default Mall Customers dataset.")
    st.markdown("---")
    st.markdown("Built with Scikit-learn, Streamlit, and fpdf2.")

@st.cache_data
def load_default():
    return pd.read_csv("sample_mall_customers.csv")

if uploaded:
    df_raw = pd.read_csv(uploaded)
    st.success("Custom dataset loaded.")
else:
    df_raw = load_default()
    st.info("Using default Mall Customers dataset.")

st.title("📊 Customer Segmentation Dashboard")
st.markdown("Segment customers with K-Means Clustering and generate a PDF report.")
st.markdown("---")

with st.expander("Step 1: Raw Data Overview", expanded=True):
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df_raw.shape[0])
    c2.metric("Columns", df_raw.shape[1])
    c3.metric("Missing values", int(df_raw.isnull().sum().sum()))
    st.dataframe(df_raw.head(20), use_container_width=True)

st.markdown("### Step 2: Configure Clustering")
numeric_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
default_candidates = [c for c in ["Age", "Annual Income (k$)", "Spending Score (1-100)"] if c in numeric_cols]
default_features = default_candidates if len(default_candidates) >= 2 else numeric_cols[:3]

col_a, col_b = st.columns([2, 1])
with col_a:
    features = st.multiselect(
        "Select features for clustering (choose 2–4):",
        numeric_cols,
        default=default_features
    )
with col_b:
    k_choice = st.slider("Number of clusters (k)", min_value=2, max_value=10, value=4)

if len(features) < 2:
    st.warning("Please select at least 2 features.")
    st.stop()

X, X_scaled = load_and_clean(df_raw, features)

with st.expander("Step 3: Elbow Method", expanded=True):
    elbow_data = run_elbow(X_scaled)
    fig_elbow = plot_elbow(elbow_data)
    st.pyplot(fig_elbow)
    st.markdown(
        "Look for the elbow point where the curve bends sharply. "
        "That is usually a good value of k."
    )

labels, sil_score, km_model = run_kmeans(X_scaled, k_choice)
summary_df = get_cluster_summary(X, labels, features)
pca_df = get_pca_coords(X_scaled)

st.markdown("### Step 4: Clustering Results")
c1, c2, c3 = st.columns(3)
c1.metric("Clusters", k_choice)
c2.metric("Silhouette Score", f"{sil_score:.3f}")
c3.metric("Total Customers", int(X.shape[0]))

tab1, tab2, tab3 = st.tabs(["Cluster Summary", "PCA Scatter Plot", "Feature Heatmap"])

with tab1:
    st.dataframe(summary_df, use_container_width=True)
    fig_bar = plot_cluster_bar(summary_df)
    st.pyplot(fig_bar)

with tab2:
    fig_pca = plot_clusters_pca(pca_df, labels)
    st.pyplot(fig_pca)

with tab3:
    fig_heatmap = plot_feature_heatmap(summary_df, features)
    st.pyplot(fig_heatmap)

st.markdown("### Step 5: Business Interpretation per Cluster")
business_rows = []
for _, row in summary_df.iterrows():
    cid = int(row["Cluster"])
    label = get_business_label(row, summary_df, features)
    advice = get_marketing_advice(row, summary_df)
    business_rows.append((cid, label, advice))
    st.markdown(f"**Cluster {cid}** — {label}")
    st.write(advice)
    st.markdown("---")

st.markdown("### Step 6: Which Customer Group Should Marketing Target?")
target_cluster = get_primary_target(summary_df)
target_row = summary_df[summary_df["Cluster"] == target_cluster].iloc[0]
target_label = get_business_label(target_row, summary_df, features)
target_advice = get_marketing_advice(target_row, summary_df)

st.success(
    f"Primary Target: Cluster {target_cluster} — {target_label}\n\n"
    f"Action: {target_advice}"
)

with st.expander("All clusters ranked by targeting priority"):
    rank_df = summary_df.copy()
    inc = "Annual Income (k$)"
    spd = "Spending Score (1-100)"
    if inc in rank_df.columns and spd in rank_df.columns:
        rank_df["Priority Score"] = (0.55 * rank_df[spd] + 0.45 * rank_df[inc]).round(2)
    else:
        rank_df["Priority Score"] = rank_df.iloc[:, 1].round(2)

    ordered_cols = ["Cluster", "Customers", "Priority Score"] + [c for c in features if c in rank_df.columns]
    st.dataframe(
        rank_df[ordered_cols].sort_values("Priority Score", ascending=False).reset_index(drop=True),
        use_container_width=True
    )

st.markdown("### Step 7: Export Results")
df_export = df_raw.copy().iloc[:X.shape[0]]
df_export["Cluster"] = labels
csv_bytes = df_export.to_csv(index=False).encode("utf-8")

fig_bar_export = plot_cluster_bar(summary_df)
fig_heatmap_export = plot_feature_heatmap(summary_df, features)

pdf_bytes = build_pdf(
    summary_df=summary_df,
    silhouette=sil_score,
    features=features,
    target_cluster=target_cluster,
    business_rows=business_rows,
    fig_elbow=fig_elbow,
    fig_pca=plot_clusters_pca(pca_df, labels),
    fig_bar=fig_bar_export,
    fig_heatmap=fig_heatmap_export,
)

d1, d2 = st.columns(2)
with d1:
    st.download_button(
        label="Download Segmented CSV",
        data=csv_bytes,
        file_name="customer_segments.csv",
        mime="text/csv",
        use_container_width=True,
    )

with d2:
    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name="customer_segmentation_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )