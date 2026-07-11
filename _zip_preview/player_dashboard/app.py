"""
app.py

Streamlit dashboard: Football Player Performance & Playing-Style Clustering
Built on the real Kaggle "Football Data from Transfermarkt" dataset.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

from feature_engineering import build_player_features, FEATURE_COLUMNS_FOR_CLUSTERING
from clustering import scale_features, run_kmeans, label_clusters, elbow_and_silhouette

st.set_page_config(
    page_title="Player Style Dashboard",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Visual theme constants
# ----------------------------------------------------------------------
ACCENT = "#22D3B8"      # teal
ACCENT_2 = "#F5A623"    # amber
BG_CARD = "#161B27"
TEXT_MUTED = "#8E96A8"

CLUSTER_PALETTE = ["#22D3B8", "#F5A623", "#EF6C6C", "#7C9CF5", "#C77DFF", "#66D97C", "#F2E86D"]

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color="#E6E9EF"),
        colorway=CLUSTER_PALETTE,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#242C3D", zerolinecolor="#242C3D"),
        yaxis=dict(gridcolor="#242C3D", zerolinecolor="#242C3D"),
    )
)

# ----------------------------------------------------------------------
# Custom CSS
# ----------------------------------------------------------------------
st.markdown(f"""
<style>
    .stApp {{
        background: radial-gradient(circle at 15% 0%, #16283A 0%, #0E1117 45%);
    }}
    h1, h2, h3 {{
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }}
    .hero {{
        padding: 1.6rem 2rem;
        border-radius: 16px;
        background: linear-gradient(120deg, rgba(34,211,184,0.15), rgba(124,156,245,0.08));
        border: 1px solid rgba(34,211,184,0.25);
        margin-bottom: 1.4rem;
    }}
    .hero h1 {{
        margin: 0;
        font-size: 2.1rem;
    }}
    .hero p {{
        color: {TEXT_MUTED};
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
    }}
    .kpi-card {{
        background: {BG_CARD};
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        text-align: left;
    }}
    .kpi-label {{
        color: {TEXT_MUTED};
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.2rem;
    }}
    .kpi-value {{
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF;
    }}
    .style-pill {{
        display: inline-block;
        padding: 0.15rem 0.7rem;
        border-radius: 999px;
        background: rgba(34,211,184,0.15);
        border: 1px solid rgba(34,211,184,0.4);
        color: {ACCENT};
        font-size: 0.82rem;
        font-weight: 600;
    }}
    section[data-testid="stSidebar"] {{
        background-color: #10141C;
        border-right: 1px solid rgba(255,255,255,0.06);
    }}
    div[data-testid="stMetric"] {{
        background: {BG_CARD};
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: {BG_CARD};
        border-radius: 10px 10px 0 0;
        padding: 0.5rem 1.1rem;
    }}
</style>
""", unsafe_allow_html=True)


def kpi_card(label, value, col):
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Data loading (cached so CSV read + feature engineering runs once)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_features():
    return build_player_features()


# ----------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>⚽ Player Performance &amp; Playing-Style Dashboard</h1>
    <p>Real Transfermarkt data · per-90 metrics · K-Means playing-style clustering</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading and engineering features from real Transfermarkt CSVs..."):
    df_full = load_features()

# ----------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------
st.sidebar.markdown("### 🎛️ Filters")

leagues = sorted(df_full["league_name"].dropna().unique())
selected_leagues = st.sidebar.multiselect("League", leagues, default=leagues[:10] if len(leagues) > 10 else leagues)

positions = sorted(df_full["position"].dropna().unique())
selected_positions = st.sidebar.multiselect("Position group", positions, default=[])

sub_positions = sorted(df_full["sub_position"].dropna().unique())
selected_sub_positions = st.sidebar.multiselect("Detailed position", sub_positions, default=[])

age_min, age_max = int(df_full["age"].min()), int(df_full["age"].max())
age_range = st.sidebar.slider("Age range", age_min, age_max, (age_min, min(age_max, 40)))

min_minutes_filter = st.sidebar.slider(
    "Minimum minutes played (recent seasons)", 0, int(df_full["total_minutes"].max()), 900, step=90
)

st.sidebar.markdown("### 🧬 Clustering")
k = st.sidebar.slider("Number of clusters (k)", 2, 10, 5)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: Transfermarkt via Kaggle. Per-90 metrics computed from appearances "
    "since 2023-07-01 to reflect current form."
)

# Apply filters
df = df_full[
    df_full["league_name"].isin(selected_leagues)
    & df_full["age"].between(age_range[0], age_range[1])
    & (df_full["total_minutes"] >= min_minutes_filter)
].copy()

if selected_positions:
    df = df[df["position"].isin(selected_positions)]
if selected_sub_positions:
    df = df[df["sub_position"].isin(selected_sub_positions)]

if len(df) < k:
    st.warning(f"Only {len(df)} players match your filters — not enough to form {k} clusters. Loosen the filters.")
    st.stop()

# ----------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------
kc1, kc2, kc3, kc4 = st.columns(4)
kpi_card("Players in view", f"{len(df):,}", kc1)
kpi_card("Avg goals / 90", f"{df['goals_per90'].mean():.2f}", kc2)
kpi_card("Avg assists / 90", f"{df['assists_per90'].mean():.2f}", kc3)
kpi_card("Avg market value", f"€{df['market_value_millions'].mean():.1f}M", kc4)

st.write("")

# ----------------------------------------------------------------------
# Clustering (recomputed on filtered data)
# ----------------------------------------------------------------------
result, km_model, scaler, pca = run_kmeans(df, k=k)
style_labels = label_clusters(result)
result["style_label"] = result["cluster"].map(style_labels)

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Cluster Overview", "🔎 Player Explorer", "🆚 Player Comparison", "📈 Diagnostics"]
)

# --- Tab 1: Cluster overview ---------------------------------------------------
with tab1:
    col1, col2 = st.columns([2, 1])

    with col1:
        fig = px.scatter(
            result,
            x="pca_x",
            y="pca_y",
            color="style_label",
            hover_data=["name", "position", "current_club_name",
                        "goals_per90", "assists_per90", "cards_per90"],
            title="Player Clusters (PCA-reduced 2D view)",
            labels={"pca_x": "PCA Component 1", "pca_y": "PCA Component 2", "style_label": "Style"},
        )
        fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(width=0)))
        fig.update_layout(PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Cluster sizes**")
        counts = result["style_label"].value_counts().reset_index()
        counts.columns = ["Style", "Players"]
        fig2 = px.bar(counts, x="Players", y="Style", orientation="h", color="Style")
        fig2.update_layout(PLOTLY_TEMPLATE["layout"], showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("**Cluster profiles** (average per-90 stats)")
    profile = result.groupby("style_label")[FEATURE_COLUMNS_FOR_CLUSTERING].mean().round(2)
    st.dataframe(profile, use_container_width=True)

    st.markdown("**Goals/90 vs Assists/90 by style**")
    fig3 = px.scatter(
        result, x="goals_per90", y="assists_per90", color="style_label",
        hover_data=["name", "current_club_name"], size="avg_minutes_per_match",
        labels={"style_label": "Style"},
    )
    fig3.update_layout(PLOTLY_TEMPLATE["layout"])
    st.plotly_chart(fig3, use_container_width=True)

# --- Tab 2: Player explorer ------------------------------------------------
with tab2:
    st.markdown("**Filtered player table**")
    display_cols = ["name", "position", "sub_position", "current_club_name", "league_name", "age",
                     "market_value_millions", "style_label"] + FEATURE_COLUMNS_FOR_CLUSTERING
    st.dataframe(
        result[display_cols].sort_values("goals_per90", ascending=False).round(2),
        use_container_width=True,
        height=460,
    )

    st.markdown("**Correlation heatmap of per-90 metrics**")
    sns.set_style("darkgrid")
    fig4, ax = plt.subplots(figsize=(6.5, 4.5))
    fig4.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    sns.heatmap(
        result[FEATURE_COLUMNS_FOR_CLUSTERING].corr(),
        annot=True, cmap="mako", ax=ax, cbar_kws={"label": "correlation"},
        linewidths=0.5, linecolor="#0E1117",
    )
    ax.tick_params(colors="#E6E9EF")
    ax.set_title("Metric correlations", color="#E6E9EF")
    st.pyplot(fig4)

# --- Tab 3: Player comparison ------------------------------------------------
with tab3:
    st.markdown("**Compare a player against their cluster average**")
    player_name = st.selectbox("Choose a player", sorted(result["name"].unique()))
    player_row = result[result["name"] == player_name].iloc[0]
    cluster_avg = result[result["cluster"] == player_row["cluster"]][FEATURE_COLUMNS_FOR_CLUSTERING].mean()

    st.markdown(
        f"<span class='style-pill'>{player_row['style_label']}</span> &nbsp; "
        f"**{player_name}** — {player_row['current_club_name']} · {player_row['sub_position']} · "
        f"age {int(player_row['age'])} · €{player_row['market_value_millions']:.1f}M",
        unsafe_allow_html=True,
    )

    radar_df = pd.DataFrame({
        "metric": FEATURE_COLUMNS_FOR_CLUSTERING * 2,
        "value": list(player_row[FEATURE_COLUMNS_FOR_CLUSTERING]) + list(cluster_avg),
        "who": [player_name] * len(FEATURE_COLUMNS_FOR_CLUSTERING) + ["Cluster average"] * len(FEATURE_COLUMNS_FOR_CLUSTERING),
    })
    fig5 = px.line_polar(radar_df, r="value", theta="metric", color="who", line_close=True)
    fig5.update_traces(fill="toself", opacity=0.55)
    fig5.update_layout(PLOTLY_TEMPLATE["layout"])
    st.plotly_chart(fig5, use_container_width=True)

# --- Tab 4: Diagnostics (elbow / silhouette) ------------------------------------------------
with tab4:
    st.markdown("**Choosing k: Elbow method & Silhouette score**")
    X, _ = scale_features(df)
    ks, inertias, sils = elbow_and_silhouette(X, k_range=range(2, min(11, len(df))))

    diag_col1, diag_col2 = st.columns(2)
    with diag_col1:
        fig6 = px.line(x=ks, y=inertias, markers=True, labels={"x": "k", "y": "Inertia"}, title="Elbow method")
        fig6.update_traces(line_color=ACCENT)
        fig6.update_layout(PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig6, use_container_width=True)
    with diag_col2:
        fig7 = px.line(x=ks, y=sils, markers=True, labels={"x": "k", "y": "Silhouette score"}, title="Silhouette score by k")
        fig7.update_traces(line_color=ACCENT_2)
        fig7.update_layout(PLOTLY_TEMPLATE["layout"])
        st.plotly_chart(fig7, use_container_width=True)

    st.info(
        "Elbow method: pick k where inertia stops dropping sharply (the 'elbow'). "
        "Silhouette score: higher is better (closer to 1 = well-separated clusters)."
    )
