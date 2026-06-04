import tempfile
from fpdf import FPDF

def _save_fig(fig):
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, bbox_inches="tight", dpi=150)
    tmp.close()
    return tmp.name

def build_pdf(
    summary_df,
    silhouette,
    features,
    target_cluster,
    business_rows,
    fig_elbow,
    fig_pca,
    fig_bar,
    fig_heatmap,
):
    elbow_path = _save_fig(fig_elbow)
    pca_path = _save_fig(fig_pca)
    bar_path = _save_fig(fig_bar)
    heatmap_path = _save_fig(fig_heatmap)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)

    pdf.cell(190, 10, "Customer Segmentation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)

    pdf.set_x(10)
    pdf.multi_cell(190, 7, f"Features used: {', '.join(features)}")

    pdf.set_x(10)
    pdf.multi_cell(190, 7, f"Silhouette Score: {silhouette:.3f}")

    pdf.set_x(10)
    pdf.multi_cell(190, 7, f"Primary Marketing Target: Cluster {target_cluster}")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(190, 8, "Cluster Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)

    for _, row in summary_df.iterrows():
        line = " | ".join([f"{col}={row[col]}" for col in summary_df.columns])
        pdf.set_x(10)
        pdf.multi_cell(190, 6, line)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(190, 8, "Business Interpretation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)

    for cid, label, advice in business_rows:
        pdf.set_x(10)
        pdf.multi_cell(190, 6, f"Cluster {cid}: {label}")
        pdf.set_x(10)
        pdf.multi_cell(190, 6, f"Advice: {advice}")
        pdf.ln(1)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(190, 8, "Elbow Chart", new_x="LMARGIN", new_y="NEXT")
    pdf.image(elbow_path, x=10, w=170)

    pdf.ln(95)
    pdf.cell(190, 8, "Customer Count per Cluster", new_x="LMARGIN", new_y="NEXT")
    pdf.image(bar_path, x=30, w=140)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(190, 8, "PCA Cluster Plot", new_x="LMARGIN", new_y="NEXT")
    pdf.image(pca_path, x=10, w=170)

    pdf.ln(95)
    pdf.cell(190, 8, "Feature Heatmap", new_x="LMARGIN", new_y="NEXT")
    pdf.image(heatmap_path, x=10, w=170)

    return bytes(pdf.output())