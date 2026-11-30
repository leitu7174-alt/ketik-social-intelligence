"""Integrated Social Media Content Intelligence System (Instagram & TikTok Edition).

Fitur Utama:
1. Cross-Platform Hub (Executive Bento Overview, Standardized Clustering PCA, Unified Hashtag Network, Integrated Report)
2. Instagram Studio (IG Overview & Reels Analytics, IG ML Predictor & Simulator, Audience Sentiment + Manual Validation, TF-IDF & NMF Topics)
3. TikTok Studio (TT Overview & Viral Velocity, TT ML Predictor & Simulator, Virality & Share Mechanics, TT Hashtag & Hook Analyzer)
4. Data, SQLite & API Pipeline (SQLite Audit & Model Retraining, Pre-Save CSV Validator, Instagram/TikTok/Apify API Connector + Uji Koneksi)
"""
from __future__ import annotations

import html as html_lib
import math
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import etl
import train

# ---------------------------------------------------------------------------
# Page Config & Dark Obsidian Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Ketik Content Intelligence | IG & TikTok Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG_CANVAS = "#0F111A"
BG_SIDEBAR = "#161926"
BG_CARD = "#1A1E32"
BG_CARD_ALT = "#21263E"
BORDER_SUBTLE = "#262B44"
TEXT_PRIMARY = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
TEXT_DIM = "#6B7280"

NEON_MAGENTA = "#E879F9"
NEON_VIOLET = "#8B5CF6"
NEON_CYAN = "#22D3EE"
NEON_BLUE = "#3B82F6"
NEON_EMERALD = "#10B981"
NEON_AMBER = "#F59E0B"
NEON_ROSE = "#F43F5E"

SENTIMENT_COLORS = {"Positif": NEON_EMERALD, "Netral": "#94A3B8", "Negatif": NEON_ROSE}
FEATURE_LABELS = {
    "format": "Format konten",
    "duration_sec": "Durasi video",
    "caption_length": "Panjang caption",
    "hashtag_count": "Jumlah hashtag",
    "publish_hour": "Jam publikasi",
    "publish_day": "Hari tayang",
    "is_weekend": "Akhir pekan",
    "has_question": "Tanda tanya pada caption",
    "has_number": "Angka pada caption",
}
CAUSAL_NOTE = "Seluruh temuan bersifat asosiatif berdasarkan pola historis dan tidak membuktikan hubungan sebab-akibat."

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: {BG_CANVAS};
    color: {TEXT_PRIMARY};
}}
.stApp {{
    background-color: {BG_CANVAS};
}}
section[data-testid="stSidebar"] {{
    background-color: {BG_SIDEBAR};
    border-right: 1px solid {BORDER_SUBTLE};
}}
section[data-testid="stSidebar"] .stRadio > div {{
    gap: 0.35rem;
}}
section[data-testid="stSidebar"] .stRadio label {{
    background: transparent;
    border-radius: 10px;
    padding: 0.55rem 0.85rem;
    border-left: 3px solid transparent;
    transition: all 0.2s ease;
}}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {{
    background: linear-gradient(90deg, rgba(232,121,249,0.14) 0%, rgba(139,92,246,0.05) 100%);
    border-left: 3px solid {NEON_MAGENTA};
    color: #FFFFFF !important;
    font-weight: 700;
}}
/* Horizontal Sub-Tab Pills */
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] {{
    background: {BG_CARD};
    padding: 6px;
    border-radius: 12px;
    border: 1px solid {BORDER_SUBTLE};
    gap: 6px;
    flex-wrap: wrap;
}}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label {{
    background: transparent;
    border-radius: 8px;
    padding: 6px 14px;
    border: 1px solid transparent;
    font-size: 0.86rem;
    font-weight: 600;
}}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(135deg, rgba(232,121,249,0.22), rgba(34,211,238,0.16));
    border: 1px solid rgba(232,121,249,0.5);
    color: #FFFFFF !important;
}}
/* Bento KPI Cards */
.bento-hero-magenta {{
    background: linear-gradient(135deg, #D946EF 0%, #8B5CF6 100%);
    border-radius: 16px;
    padding: 20px 22px;
    color: #FFFFFF;
    box-shadow: 0 10px 28px rgba(217, 70, 239, 0.22);
    height: 100%;
}}
.bento-hero-cyan {{
    background: linear-gradient(135deg, #06B6D4 0%, #3B82F6 100%);
    border-radius: 16px;
    padding: 20px 22px;
    color: #FFFFFF;
    box-shadow: 0 10px 28px rgba(6, 182, 212, 0.22);
    height: 100%;
}}
.bento-card {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 16px;
    padding: 18px 20px;
    height: 100%;
}}
.bento-micro {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 14px;
    padding: 13px 16px;
    margin-bottom: 10px;
}}
.kpi-eyebrow {{
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.88;
    margin-bottom: 6px;
}}
.kpi-val {{
    font-size: 1.95rem;
    font-weight: 800;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}}
.kpi-sub {{
    font-size: 0.79rem;
    opacity: 0.88;
    margin-top: 6px;
}}
.ring-dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    border: 2.5px solid;
    margin-right: 7px;
    vertical-align: middle;
}}
.section-badge {{
    display: inline-block;
    background: rgba(232,121,249,0.14);
    color: {NEON_MAGENTA};
    border: 1px solid rgba(232,121,249,0.35);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 6px;
}}
[data-testid="stMetric"] {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 14px;
    padding: 14px 16px;
}}
[data-testid="stMetricLabel"] p {{
    color: {TEXT_MUTED} !important;
    font-size: 0.76rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
[data-testid="stMetricValue"] {{
    color: {TEXT_PRIMARY} !important;
    font-variant-numeric: tabular-nums;
}}
</style>
"""


# ---------------------------------------------------------------------------
# Formatting Helpers (Indonesian Locale: 1.250 & 14,8%)
# ---------------------------------------------------------------------------
def _swap(text: str) -> str:
    return text.replace(",", "__COMMA__").replace(".", ",").replace("__COMMA__", ".")


def _missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def fmt_int(x) -> str:
    return "-" if _missing(x) else _swap(f"{int(round(float(x))):,}")


def fmt_dec(x, digits: int = 1) -> str:
    return "-" if _missing(x) else _swap(f"{float(x):,.{digits}f}")


def fmt_pct(x, digits: int = 1) -> str:
    return "-" if _missing(x) else fmt_dec(x, digits) + "%"


def fmt_signed_pct(x, digits: int = 1) -> str:
    return "-" if _missing(x) else ("+" if x >= 0 else "") + fmt_dec(x, digits) + "%"


def fmt_cell(v) -> str:
    if _missing(v):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "Ya" if v else "Tidak"
    if isinstance(v, (int, np.integer)):
        return fmt_int(v)
    if isinstance(v, (float, np.floating)):
        return fmt_int(v) if abs(v) >= 1000 else fmt_dec(v, 3 if abs(v) < 1 else 2)
    return str(v)


def style_dark_fig(fig, title: str = "", height: int = 380):
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=TEXT_PRIMARY, family="Plus Jakarta Sans")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MUTED, family="Plus Jakarta Sans", size=12),
        margin=dict(l=16, r=16, t=46 if title else 20, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11, color=TEXT_PRIMARY)),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER_SUBTLE, tickfont=dict(color=TEXT_MUTED))
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", zeroline=False, tickfont=dict(color=TEXT_MUTED))
    return fig


def show_fig(fig):
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def show_table(df: pd.DataFrame, format_cols=None, max_rows: int = 100):
    if df is None or df.empty:
        st.info("Tidak ada baris data untuk ditampilkan.")
        return
    view = df.head(max_rows).copy()
    cols = set(format_cols) if format_cols else set(view.columns)
    for col in view.columns:
        if col in cols and pd.api.types.is_numeric_dtype(view[col]):
            view[col] = view[col].map(fmt_cell)
    st.dataframe(view, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Cached Data & Bundle Loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60)
def get_data_cached(db_sig: tuple):
    return etl.load_contents(), etl.load_comments()


@st.cache_resource
def get_bundle_cached(b_sig: tuple):
    return train.load_bundle()


def db_signature() -> tuple:
    p = etl.DB_PATH
    if not p.exists():
        return (0, 0)
    s = p.stat()
    return (s.st_mtime_ns, s.st_size)


def resolve_api_token(secret_key: str, session_key: str) -> tuple[str | None, str]:
    """Resolusi kunci API berurutan: st.secrets -> os.environ -> st.session_state (tidak pernah ditulis ke disk)."""
    try:
        val = st.secrets.get(secret_key, None)
        if val and str(val).strip():
            return str(val).strip(), "st.secrets"
    except Exception:
        pass
    env_val = os.environ.get(secret_key, "").strip()
    if env_val:
        return env_val, "Environment Variable"
    sess_val = (st.session_state.get(session_key) or "").strip()
    if sess_val:
        return sess_val, "Input Sesi Sementara"
    return None, "Belum terkonfigurasi"


def ensure_initialized():
    etl.init_db()
    etl.write_templates()


def check_empty_guard(contents: pd.DataFrame) -> bool:
    if contents.empty:
        st.warning(
            "Database SQLite saat ini kosong (0 konten). Buka workspace **Data, SQLite & API Pipeline** "
            "untuk mengunggah CSV, menarik data via API, atau memuat ulang dataset bawaan."
        )
        return True
    return False


# ---------------------------------------------------------------------------
# WORKSPACE 1: CROSS-PLATFORM HUB (IG + TIKTOK)
# ---------------------------------------------------------------------------
def render_cross_platform_hub(contents: pd.DataFrame, comments: pd.DataFrame, bundle: dict | None):
    st.markdown('<span class="section-badge">Unified Cross-Platform Hub</span>', unsafe_allow_html=True)
    st.title("Cross-Platform Intelligence: Instagram & TikTok")
    st.caption(
        "Sintesis performa gabungan Instagram & TikTok berbasis standar Z-score intra-platform, "
        "klasterisasi segmen PCA, topologi jaringan hashtag, dan ekspor laporan terpadu."
    )

    subtab = st.radio(
        "Sub-Navigasi Cross-Platform",
        [
            "Executive Bento Overview",
            "Cross-Platform Clustering (PCA)",
            "Unified Hashtag Network",
            "Integrated Report & Export",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="sub_cross",
    )
    st.markdown("---")

    if check_empty_guard(contents):
        return

    df_ig = contents[contents["platform"] == "Instagram"]
    df_tt = contents[contents["platform"] == "TikTok"]

    # -----------------------------------------------------------------------
    # SUB-TAB 1.1: EXECUTIVE BENTO OVERVIEW
    # -----------------------------------------------------------------------
    if subtab == "Executive Bento Overview":
        med_views_all = contents["primary_value"].median()
        med_er_all = contents["engagement_rate"].median()
        tot_views_all = contents["primary_value"].sum()
        tot_inter_all = contents["interactions_total"].sum()

        med_views_ig = df_ig["primary_value"].median() if len(df_ig) else np.nan
        med_views_tt = df_tt["primary_value"].median() if len(df_tt) else np.nan
        med_er_ig = df_ig["engagement_rate"].median() if len(df_ig) else np.nan
        med_er_tt = df_tt["engagement_rate"].median() if len(df_tt) else np.nan

        # 4-Column Bento KPI Row
        c1, c2, c3, c4 = st.columns([1.15, 1.15, 1.1, 1.2])
        with c1:
            st.markdown(
                f"""
                <div class="bento-hero-magenta">
                    <div class="kpi-eyebrow">Median Views Lintas Platform</div>
                    <div class="kpi-val">{fmt_int(med_views_all)}</div>
                    <div class="kpi-sub">Total Tayangan: {fmt_int(tot_views_all)} ({fmt_int(len(contents))} konten)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="bento-hero-cyan">
                    <div class="kpi-eyebrow">Median Engagement Rate</div>
                    <div class="kpi-val">{fmt_pct(med_er_all, 2)}</div>
                    <div class="kpi-sub">Total Interaksi: {fmt_int(tot_inter_all)} (Likes + Komentar + Shares)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="bento-micro">
                    <div style="font-size:0.76rem;color:{TEXT_MUTED};font-weight:700;">
                        <span class="ring-dot" style="border-color:{NEON_MAGENTA};"></span>INSTAGRAM ({fmt_int(len(df_ig))} Konten)
                    </div>
                    <div style="font-size:1.22rem;font-weight:800;margin-top:3px;">
                        {fmt_int(med_views_ig)} <span style="font-size:0.78rem;font-weight:500;color:{TEXT_MUTED};">med. views</span>
                        &nbsp;·&nbsp; <span style="color:{NEON_MAGENTA};">{fmt_pct(med_er_ig, 2)}</span>
                    </div>
                </div>
                <div class="bento-micro" style="margin-bottom:0;">
                    <div style="font-size:0.76rem;color:{TEXT_MUTED};font-weight:700;">
                        <span class="ring-dot" style="border-color:{NEON_CYAN};"></span>TIKTOK ({fmt_int(len(df_tt))} Konten)
                    </div>
                    <div style="font-size:1.22rem;font-weight:800;margin-top:3px;">
                        {fmt_int(med_views_tt)} <span style="font-size:0.78rem;font-weight:500;color:{TEXT_MUTED};">med. views</span>
                        &nbsp;·&nbsp; <span style="color:{NEON_CYAN};">{fmt_pct(med_er_tt, 2)}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            # Weekly velocity mini-sparkline
            wk = contents.set_index("published_at").resample("W")["primary_value"].sum().reset_index()
            peak_row = wk.loc[wk["primary_value"].idxmax()] if len(wk) else None
            peak_label = (
                f"Puncak: {fmt_int(peak_row['primary_value'])} ({peak_row['published_at'].strftime('%d %b %Y')})"
                if peak_row is not None
                else "-"
            )
            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Velositas Tayangan Mingguan</div>
                    <div style="font-size:1.15rem;font-weight:800;color:{NEON_EMERALD};">{peak_label}</div>
                    <div class="kpi-sub" style="color:{TEXT_MUTED};">Komentar tersimpan di SQLite: {fmt_int(len(comments))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        # Row 2: Dual-Spline Trend & Weekly Cadence
        left, right = st.columns([1.45, 1.0])
        with left:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            weekly_plat = (
                contents.assign(minggu=contents["published_at"].dt.to_period("W").dt.start_time)
                .groupby(["minggu", "platform"])["primary_value"]
                .median()
                .reset_index()
            )
            fig_trend = go.Figure()
            for plat, color, dash in [("TikTok", NEON_CYAN, "solid"), ("Instagram", NEON_MAGENTA, "dot")]:
                sub = weekly_plat[weekly_plat["platform"] == plat]
                if not sub.empty:
                    fig_trend.add_trace(
                        go.Scatter(
                            x=sub["minggu"],
                            y=sub["primary_value"],
                            mode="lines+markers",
                            name=plat,
                            line=dict(color=color, width=3, dash=dash, shape="spline"),
                            marker=dict(size=6, color=color),
                        )
                    )
                    pk = sub.loc[sub["primary_value"].idxmax()]
                    fig_trend.add_annotation(
                        x=pk["minggu"],
                        y=pk["primary_value"],
                        text=f"Peak {plat}: {fmt_int(pk['primary_value'])}",
                        showarrow=True,
                        arrowhead=2,
                        arrowcolor=color,
                        bgcolor=BG_CARD_ALT,
                        bordercolor=color,
                        font=dict(color="#FFFFFF", size=11),
                    )
            style_dark_fig(fig_trend, "Tren Median Tayangan Mingguan: TikTok vs Instagram", height=360)
            show_fig(fig_trend)
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            cadence = (
                contents.assign(hari=contents["publish_day"].map(lambda d: train.DAY_NAMES[int(d)]))
                .groupby(["publish_day", "hari", "platform"])
                .size()
                .reset_index(name="jumlah")
                .sort_values("publish_day")
            )
            fig_cad = px.bar(
                cadence,
                x="hari",
                y="jumlah",
                color="platform",
                barmode="group",
                color_discrete_map={"Instagram": NEON_MAGENTA, "TikTok": NEON_CYAN},
            )
            style_dark_fig(fig_cad, "Kadensi Publikasi per Hari Tayang", height=360)
            show_fig(fig_cad)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        # Row 3: Format Donut, Interaction Share Donut, & Top Cross-Platform Leaderboard
        d1, d2, d3 = st.columns([0.9, 0.9, 1.4])
        with d1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            fmt_counts = contents["format_model"].value_counts().reset_index()
            fmt_counts.columns = ["Format", "Jumlah"]
            fig_fmt = go.Figure(
                go.Pie(
                    labels=fmt_counts["Format"],
                    values=fmt_counts["Jumlah"],
                    hole=0.64,
                    marker=dict(colors=[NEON_MAGENTA, NEON_CYAN, NEON_VIOLET, NEON_AMBER, NEON_EMERALD]),
                    textinfo="percent",
                )
            )
            style_dark_fig(fig_fmt, "Distribusi Format Konten", height=330)
            fig_fmt.update_layout(showlegend=True)
            show_fig(fig_fmt)
            st.markdown("</div>", unsafe_allow_html=True)

        with d2:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            inter_totals = {
                "Likes": float(contents["likes"].fillna(0).sum()),
                "Comments": float(contents["comments_count"].fillna(0).sum()),
                "Shares (TT)": float(contents["shares"].fillna(0).sum()),
            }
            fig_int = go.Figure(
                go.Pie(
                    labels=list(inter_totals.keys()),
                    values=list(inter_totals.values()),
                    hole=0.64,
                    marker=dict(colors=[NEON_CYAN, NEON_MAGENTA, NEON_AMBER]),
                    textinfo="percent",
                )
            )
            style_dark_fig(fig_int, "Komposisi Total Interaksi", height=330)
            fig_int.update_layout(showlegend=True)
            show_fig(fig_int)
            st.markdown("</div>", unsafe_allow_html=True)

        with d3:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown("**Top 10 Konten Lintas Platform (Berdasarkan Z-Score Intra-Platform)**")
            top_z = (
                contents.dropna(subset=["zscore"])
                .sort_values("zscore", ascending=False)
                .head(10)[["platform", "format_model", "primary_value", "engagement_rate", "zscore", "caption"]]
                .copy()
            )
            top_z["caption"] = top_z["caption"].str.slice(0, 58) + "..."
            top_z.columns = ["Platform", "Format", "Views", "ER (%)", "Z-Score", "Caption"]
            show_table(top_z, format_cols={"Views", "ER (%)", "Z-Score"})
            st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 1.2: CROSS-PLATFORM CLUSTERING (PCA)
    # -----------------------------------------------------------------------
    elif subtab == "Cross-Platform Clustering (PCA)":
        clu = bundle.get("clustering") if bundle else None
        if not clu or clu.get("status") != "ok":
            st.info(
                f"Model klasterisasi belum tersedia atau jumlah data valid kurang dari syarat minimum "
                f"({train.MIN_ROWS_CLUSTER} konten). Jalankan pelatihan model di workspace Data, SQLite & API Pipeline."
            )
            return

        assigned, excluded = train.assign_clusters(contents, clu)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Segmen (k)", fmt_int(clu["k"]))
        m2.metric("Silhouette Score", fmt_dec(clu["silhouette"], 3))
        m3.metric("Konten Terklaster", fmt_int(len(assigned)))
        m4.metric("Varians PCA (PC1+PC2)", fmt_pct(sum(clu["explained_variance"]) * 100, 1))

        col_pca, col_prof = st.columns([1.25, 1.0])
        with col_pca:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            fig_pca = px.scatter(
                assigned,
                x="pc1",
                y="pc2",
                color="segment",
                symbol="platform",
                hover_data=["platform", "format_model", "primary_value", "engagement_rate", "zscore"],
                color_discrete_sequence=[NEON_CYAN, NEON_MAGENTA, NEON_EMERALD, NEON_AMBER, NEON_VIOLET],
            )
            style_dark_fig(
                fig_pca,
                f"Proyeksi PCA 2D Segmen Konten (PC1 {fmt_pct(clu['explained_variance'][0]*100)} · PC2 {fmt_pct(clu['explained_variance'][1]*100)})",
                height=420,
            )
            show_fig(fig_pca)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_prof:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown("**Profil Empiris Setiap Segmen**")
            prof = train.cluster_profile(assigned)
            prof_view = prof[
                ["segment", "n_konten", "porsi_pct", "z_median", "er_median", "platform_dominan", "format_dominan"]
            ].copy()
            prof_view.columns = ["Segmen", "Konten", "Porsi (%)", "Med Z", "Med ER (%)", "Platform Dom.", "Format Dom."]
            show_table(prof_view)

            st.markdown("**Faktor Pembeda Utama Antar Segmen**")
            for item in train.explain_clusters(assigned):
                diffs_txt = ", ".join(
                    f"{d['label']} ({'+' if d['effect'] > 0 else ''}{fmt_dec(d['effect'], 2)} SD)"
                    for d in item["distinguishing"]
                ) or "Mendekati median keseluruhan"
                st.markdown(
                    f"- **{item['segment']}** ({fmt_int(item['n'])} konten · {fmt_pct(item['share'])}): {diffs_txt}"
                )
            st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 1.3: UNIFIED HASHTAG NETWORK
    # -----------------------------------------------------------------------
    elif subtab == "Unified Hashtag Network":
        c_ctrl1, c_ctrl2 = st.columns(2)
        max_nodes = c_ctrl1.slider("Jumlah Maksimal Node Hashtag", 15, 60, 35, key="cross_net_nodes")
        min_freq = c_ctrl2.slider("Frekuensi Minimum Kemunculan Tag", 2, 15, 3, key="cross_net_freq")

        net = train.build_hashtag_network(contents, max_nodes=max_nodes, min_freq=min_freq)
        if net["status"] != "ok":
            st.info("Jumlah kombinasi hashtag yang memenuhi frekuensi minimum belum mencukupi untuk membentuk graf.")
            return

        G, pos, df_nodes = net["graph"], net["pos"], net["nodes_df"]
        left_g, right_g = st.columns([1.3, 1.0])
        with left_g:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            edge_x, edge_y = [], []
            for u, v in G.edges():
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

            node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
            for n in G.nodes():
                x, y = pos[n]
                node_x.append(x)
                node_y.append(y)
                freq = G.nodes[n]["freq"]
                plat_str = G.nodes[n]["platforms"]
                node_text.append(f"#{n} ({plat_str}) · {freq}x · Med Views: {fmt_int(G.nodes[n]['median_views'])}")
                node_size.append(max(12, min(42, 10 + math.sqrt(freq) * 3.5)))
                if "+" in plat_str:
                    node_color.append(NEON_EMERALD)
                elif plat_str == "Instagram":
                    node_color.append(NEON_MAGENTA)
                else:
                    node_color.append(NEON_CYAN)

            fig_net = go.Figure()
            fig_net.add_trace(
                go.Scatter(
                    x=edge_x, y=edge_y, mode="lines",
                    line=dict(width=0.9, color="rgba(148,163,184,0.25)"),
                    hoverinfo="none", showlegend=False,
                )
            )
            fig_net.add_trace(
                go.Scatter(
                    x=node_x, y=node_y, mode="markers+text",
                    text=[f"#{n}" for n in G.nodes()],
                    textposition="top center",
                    textfont=dict(size=10, color=TEXT_PRIMARY),
                    hovertext=node_text,
                    hoverinfo="text",
                    marker=dict(size=node_size, color=node_color, line=dict(width=1.5, color="#FFFFFF")),
                    showlegend=False,
                )
            )
            style_dark_fig(fig_net, "Topologi Ko-Okurensi Hashtag (Magenta: IG · Cyan: TikTok · Hijau: Keduanya)", height=450)
            fig_net.update_xaxes(visible=False)
            fig_net.update_yaxes(visible=False)
            show_fig(fig_net)
            st.markdown("</div>", unsafe_allow_html=True)

        with right_g:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown("**Sentralitas & Performa Hashtag Lintas Platform**")
            show_table(df_nodes, format_cols={"frekuensi", "median_views", "median_er", "degree_centrality", "betweenness"})
            st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 1.4: INTEGRATED REPORT & EXPORT
    # -----------------------------------------------------------------------
    elif subtab == "Integrated Report & Export":
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Sintesis Eksekutif & Ekspor Artefak Terpadu")
        best_fmt = contents.groupby("format_model")["primary_value"].median().sort_values(ascending=False)
        best_hour = contents.groupby("publish_hour")["primary_value"].median().sort_values(ascending=False)

        bullets = [
            f"**Cakupan Data Aktual:** {fmt_int(len(contents))} konten tervalidasi ({fmt_int(len(df_ig))} Instagram, {fmt_int(len(df_tt))} TikTok) dan {fmt_int(len(comments))} komentar tersimpan di SQLite.",
            f"**Perbandingan Skala Tayangan:** Median tayangan TikTok ({fmt_int(df_tt['primary_value'].median())}) vs Instagram ({fmt_int(df_ig['primary_value'].median())}); median Engagement Rate TikTok ({fmt_pct(df_tt['engagement_rate'].median(), 2)}) vs Instagram ({fmt_pct(df_ig['engagement_rate'].median(), 2)}).",
            f"**Format Paling Efektif:** **{best_fmt.index[0]}** mencatat median tayangan tertinggi ({fmt_int(best_fmt.iloc[0])})." if len(best_fmt) else "",
            f"**Jam Tayang Puncak:** Publikasi pada pukul **{int(best_hour.index[0]):02d}:00** menunjukkan median tayangan tertinggi ({fmt_int(best_hour.iloc[0])})." if len(best_hour) else "",
            f"**Catatan Metodologis:** {CAUSAL_NOTE} Metrik `reach`, `impressions`, dan `shares` Instagram yang tidak tersedia pada ekspor publik dipertahankan sebagai `NULL` tanpa imputasi nol.",
        ]
        for b in bullets:
            if b:
                st.markdown(f"- {b}")

        st.markdown("---")
        ex1, ex2, ex3 = st.columns(3)
        ex1.download_button(
            "Unduh Dataset Konten Terpadu (CSV)",
            contents.to_csv(index=False).encode("utf-8-sig"),
            file_name="ketik_unified_contents.csv",
            mime="text/csv",
            use_container_width=True,
        )
        ex2.download_button(
            "Unduh Dataset Komentar (CSV)",
            comments.to_csv(index=False).encode("utf-8-sig"),
            file_name="ketik_unified_comments.csv",
            mime="text/csv",
            use_container_width=True,
        )
        html_rep = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Ketik Media Intelligence Report</title>
        <style>body{{font-family:sans-serif;background:#0F111A;color:#F3F4F6;padding:32px;max-width:900px;margin:auto;}}
        .card{{background:#1A1E32;border:1px solid #262B44;border-radius:12px;padding:20px;margin-bottom:16px;}}
        h1{{color:#E879F9;}} li{{margin-bottom:8px;line-height:1.5;}}</style></head><body>
        <h1>Integrated Social Media Content Intelligence Report</h1>
        <p>Dibuat pada: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} WIB</p>
        <div class='card'><ul>{''.join(f'<li>{html_lib.escape(x.replace("**",""))}</li>' for x in bullets if x)}</ul></div>
        </body></html>"""
        ex3.download_button(
            "Unduh Laporan Eksekutif (HTML)",
            html_rep.encode("utf-8"),
            file_name="ketik_executive_report.html",
            mime="text/html",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SHARED PREDICTOR & SIMULATOR RENDERER (USED IN IG STUDIO & TT STUDIO)
# ---------------------------------------------------------------------------
def render_platform_predictor_ui(platform: str, df_plat: pd.DataFrame, bundle: dict | None):
    if not bundle or platform not in bundle.get("models", {}):
        st.info(
            f"Model prediksi untuk **{platform}** belum dilatih. Buka workspace **Data, SQLite & API Pipeline** "
            "dan tekan tombol **Latih / Perbarui Seluruh Model ML**."
        )
        return

    avail_metrics = [m for m in etl.METRIC_COLS if m in bundle["models"][platform]]
    if not avail_metrics:
        st.warning(
            f"Belum ada target metrik (`views`, `reach`, atau `impressions`) pada **{platform}** yang memenuhi "
            f"syarat minimum {train.MIN_ROWS_MODEL} konten valid."
        )
        return

    metric = st.selectbox(
        f"Target Metrik Prediksi ({platform}) — Dipisah Ketat Tanpa Pencampuran",
        avail_metrics,
        key=f"pred_metric_{platform}",
    )
    entry = bundle["models"][platform][metric]
    m = entry["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Algoritma Terpilih", entry["model_name"])
    k2.metric("RMSE Uji (log1p)", fmt_dec(m["RMSE"], 3), delta=fmt_dec(m["RMSE"] - m["RMSE_baseline"], 3))
    k3.metric("R² Uji", fmt_dec(m["R2"], 3), delta=fmt_dec(m["R2"] - m["R2_baseline"], 3))
    k4.metric("Akurasi Tier (Low/Med/High)", fmt_pct((m["Accuracy"] or 0) * 100, 1))

    st.caption(
        f"Evaluasi kronologis: {fmt_int(entry['split']['n_train'])} konten latih vs "
        f"{fmt_int(entry['split']['n_test'])} konten uji. {CAUSAL_NOTE}"
    )

    col_diag, col_imp = st.columns([1.2, 1.0])
    with col_diag:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        df_eval = pd.DataFrame({
            "Aktual (log1p)": entry["y_test_actual"],
            "Prediksi (log1p)": entry["y_test_pred"],
            "Tanggal": entry["test_dates"],
        })
        fig_avp = px.scatter(
            df_eval, x="Aktual (log1p)", y="Prediksi (log1p)", hover_data=["Tanggal"],
            color_discrete_sequence=[NEON_MAGENTA if platform == "Instagram" else NEON_CYAN],
        )
        lo = min(df_eval["Aktual (log1p)"].min(), df_eval["Prediksi (log1p)"].min())
        hi = max(df_eval["Aktual (log1p)"].max(), df_eval["Prediksi (log1p)"].max())
        fig_avp.add_trace(
            go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal (y=x)", line=dict(dash="dash", color="#94A3B8"))
        )
        style_dark_fig(fig_avp, f"Actual vs Predicted ({platform} · {metric})", height=350)
        show_fig(fig_avp)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_imp:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        imp_df = pd.DataFrame(entry["importance"]).head(8)
        imp_df["Fitur"] = imp_df["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
        fig_imp = px.bar(
            imp_df.iloc[::-1],
            x="importance",
            y="Fitur",
            orientation="h",
            color_discrete_sequence=[NEON_CYAN if platform == "TikTok" else NEON_MAGENTA],
        )
        style_dark_fig(fig_imp, "Permutation Feature Importance (Pra-Publikasi)", height=350)
        show_fig(fig_imp)
        st.markdown("</div>", unsafe_allow_html=True)

    # Interactive Pre-Publish Simulator
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader(f"Simulator Pra-Publikasi & Rekomendasi Optimasi ({platform})")
    s1, s2, s3, s4 = st.columns(4)
    fmts = train.formats_present(entry)
    sim_fmt = s1.selectbox("Format Konten", fmts, key=f"sim_fmt_{platform}")
    sim_dur = s2.number_input(
        "Durasi Video (detik)", min_value=0, max_value=3600,
        value=train.typical_duration(entry, sim_fmt), key=f"sim_dur_{platform}"
    )
    sim_hour = s3.slider("Jam Publikasi (WIB)", 0, 23, 18, key=f"sim_hr_{platform}")
    sim_day_name = s4.selectbox("Hari Tayang", train.DAY_NAMES, index=4, key=f"sim_day_{platform}")
    sim_day = train.DAY_NAMES.index(sim_day_name)

    s5, s6, s7, s8 = st.columns(4)
    sim_cap = s5.slider("Panjang Caption (karakter)", 10, max(200, entry["limits"]["caption_max"]), 140, key=f"sim_cap_{platform}")
    sim_tags = s6.slider("Jumlah Hashtag", 0, max(15, entry["limits"]["hashtag_max"]), 5, key=f"sim_tag_{platform}")
    sim_q = s7.checkbox("Gunakan Tanda Tanya (?)", value=True, key=f"sim_q_{platform}")
    sim_num = s8.checkbox("Sertakan Angka (0-9)", value=True, key=f"sim_num_{platform}")

    row_sim = {
        "format": sim_fmt,
        "duration_sec": float(sim_dur),
        "caption_length": float(sim_cap),
        "hashtag_count": float(sim_tags),
        "publish_hour": float(sim_hour),
        "publish_day": float(sim_day),
        "is_weekend": float(int(sim_day >= 5)),
        "has_question": float(int(sim_q)),
        "has_number": float(int(sim_num)),
    }
    res_sim = train.predict_value(entry, row_sim)
    recs = train.recommend_changes(entry, row_sim)

    r1, r2, r3 = st.columns(3)
    r1.metric(f"Estimasi {metric.capitalize()}", fmt_int(res_sim["value"]), delta=fmt_signed_pct(res_sim["relative_pct"]))
    r2.metric("Rentang Indikatif (±1 RMSE)", f"{fmt_int(res_sim['low'])} – {fmt_int(res_sim['high'])}")
    r3.metric("Prediksi Kelas Performa", res_sim["category_clf"] or res_sim["category_reg"])

    if recs["items"]:
        st.markdown("**Saran Penyesuaian Parameter Pra-Publikasi (Sensitivitas Satu-per-Satu):**")
        rec_df = pd.DataFrame(recs["items"])[["faktor", "saat_ini", "usulan", "estimasi", "gain_pct"]]
        rec_df.columns = ["Faktor", "Saat Ini", "Usulan Optimasi", f"Estimasi {metric.capitalize()}", "Potensi Kenaikan (%)"]
        show_table(rec_df)
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# WORKSPACE 2: INSTAGRAM STUDIO (KHUSUS INSTAGRAM)
# ---------------------------------------------------------------------------
def render_instagram_studio(contents: pd.DataFrame, comments: pd.DataFrame, bundle: dict | None):
    st.markdown('<span class="section-badge">Instagram Studio · @ketikmedia</span>', unsafe_allow_html=True)
    st.title("Instagram Content & Audience Intelligence Studio")
    st.caption(
        "Workspace khusus Instagram: analisis performa Reels & Carousel, model prediksi khusus IG, "
        "analisis sentimen komentar + validasi sampel manual interaktif, serta pemodelan topik NMF."
    )

    subtab = st.radio(
        "Sub-Navigasi Instagram Studio",
        [
            "IG Overview & Reels Analytics",
            "IG Performance Predictor & Simulator",
            "IG Audience Sentiment & Validation",
            "IG Keywords & NMF Topics",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="sub_ig",
    )
    st.markdown("---")

    df_ig = contents[contents["platform"] == "Instagram"].copy()
    comm_ig = comments[comments["platform"] == "Instagram"].copy()

    if df_ig.empty:
        st.warning("Belum ada data konten Instagram di database SQLite.")
        return

    # -----------------------------------------------------------------------
    # SUB-TAB 2.1: IG OVERVIEW & REELS ANALYTICS
    # -----------------------------------------------------------------------
    if subtab == "IG Overview & Reels Analytics":
        reels = df_ig[df_ig["format_model"] == "Reels/Short"]
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f'<div class="bento-hero-magenta"><div class="kpi-eyebrow">Total Konten Instagram</div>'
            f'<div class="kpi-val">{fmt_int(len(df_ig))}</div>'
            f'<div class="kpi-sub">Reels: {fmt_int(len(reels))} · Non-Reels: {fmt_int(len(df_ig)-len(reels))}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="bento-card"><div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Median Plays Instagram</div>'
            f'<div class="kpi-val" style="color:{NEON_MAGENTA};">{fmt_int(df_ig["primary_value"].median())}</div>'
            f'<div class="kpi-sub" style="color:{TEXT_MUTED};">P90 Plays: {fmt_int(df_ig["primary_value"].quantile(0.9))}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="bento-card"><div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Median Engagement Rate</div>'
            f'<div class="kpi-val" style="color:{NEON_CYAN};">{fmt_pct(df_ig["engagement_rate"].median(), 2)}</div>'
            f'<div class="kpi-sub" style="color:{TEXT_MUTED};">Tanpa bias shares (NULL dipertahankan)</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="bento-card"><div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Median Durasi Reels</div>'
            f'<div class="kpi-val" style="color:{NEON_EMERALD};">{fmt_dec(reels["duration_sec"].median(), 1)} dtk</div>'
            f'<div class="kpi-sub" style="color:{TEXT_MUTED};">Komentar IG terarsip: {fmt_int(len(comm_ig))}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            hr_ig = df_ig.groupby("publish_hour")["primary_value"].median().reset_index()
            fig_hr = go.Figure(
                go.Scatter(
                    x=hr_ig["publish_hour"],
                    y=hr_ig["primary_value"],
                    mode="lines+markers",
                    fill="tozeroy",
                    line=dict(color=NEON_MAGENTA, width=3, shape="spline"),
                    fillcolor="rgba(232,121,249,0.14)",
                )
            )
            style_dark_fig(fig_hr, "Kurva Jam Tayang Optimal Instagram (Median Plays)", height=340)
            fig_hr.update_xaxes(title="Jam Publikasi (00–23 WIB)", dtick=2)
            show_fig(fig_hr)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            dur_valid = reels[reels["duration_sec"].notna() & (reels["duration_sec"] > 0)].copy()
            if len(dur_valid) >= 10:
                dur_valid["bucket_durasi"] = pd.cut(
                    dur_valid["duration_sec"],
                    bins=[0, 15, 30, 45, 60, 90, 600],
                    labels=["0-15s", "16-30s", "31-45s", "46-60s", "61-90s", ">90s"],
                )
                dur_agg = dur_valid.groupby("bucket_durasi", observed=False)["primary_value"].median().reset_index()
                fig_dur = px.bar(
                    dur_agg, x="bucket_durasi", y="primary_value",
                    color_discrete_sequence=[NEON_VIOLET],
                )
                style_dark_fig(fig_dur, "Sweet Spot Durasi Reels Instagram (Median Plays)", height=340)
                fig_dur.update_xaxes(title="Rentang Durasi Video")
                show_fig(fig_dur)
            else:
                st.info("Data durasi Reels belum mencukupi untuk pemetaan sweet spot.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("**Top 10 Konten Instagram dengan Plays Tertinggi**")
        top_ig = df_ig.sort_values("primary_value", ascending=False).head(10)[
            ["published_at", "format_model", "duration_sec", "primary_value", "likes", "comments_count", "engagement_rate", "caption"]
        ].copy()
        top_ig["published_at"] = top_ig["published_at"].dt.strftime("%Y-%m-%d %H:%M")
        top_ig["caption"] = top_ig["caption"].str.slice(0, 65) + "..."
        top_ig.columns = ["Waktu Tayang", "Format", "Durasi (dtk)", "Plays", "Likes", "Komentar", "ER (%)", "Caption"]
        show_table(top_ig)
        st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 2.2: IG PERFORMANCE PREDICTOR & SIMULATOR
    # -----------------------------------------------------------------------
    elif subtab == "IG Performance Predictor & Simulator":
        render_platform_predictor_ui("Instagram", df_ig, bundle)

    # -----------------------------------------------------------------------
    # SUB-TAB 2.3: IG AUDIENCE SENTIMENT & VALIDATION
    # -----------------------------------------------------------------------
    elif subtab == "IG Audience Sentiment & Validation":
        if comm_ig.empty:
            st.info(
                "Belum ada komentar Instagram di database SQLite. Unggah CSV komentar atau file Apify Instagram "
                "di workspace **Data, SQLite & API Pipeline**."
            )
            return

        scored = train.score_comments(comm_ig)
        n = len(scored)
        st.warning(
            f"Jumlah sampel komentar aktual: n = {fmt_int(n)}. Klasifikasi menggunakan kamus leksikon Bahasa Indonesia "
            "(termasuk normalisasi slang, negator, dan intensifier) serta dilengkapi validasi sampel manual."
        )

        counts = scored["sentiment"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Komentar IG", fmt_int(n))
        c2.metric("Sentimen Positif", f"{fmt_int(counts.get('Positif', 0))} ({fmt_pct(counts.get('Positif', 0)/n*100)})")
        c3.metric("Sentimen Netral", f"{fmt_int(counts.get('Netral', 0))} ({fmt_pct(counts.get('Netral', 0)/n*100)})")
        c4.metric("Sentimen Negatif", f"{fmt_int(counts.get('Negatif', 0))} ({fmt_pct(counts.get('Negatif', 0)/n*100)})")

        g1, g2 = st.columns([1.0, 1.3])
        with g1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            dist_df = pd.DataFrame({
                "Sentimen": ["Positif", "Netral", "Negatif"],
                "Jumlah": [int(counts.get(k, 0)) for k in ["Positif", "Netral", "Negatif"]],
            })
            fig_s = px.bar(
                dist_df, x="Sentimen", y="Jumlah", color="Sentimen",
                color_discrete_map=SENTIMENT_COLORS,
            )
            style_dark_fig(fig_s, "Distribusi Kelas Sentimen Audiens Instagram", height=320)
            fig_s.update_layout(showlegend=False)
            show_fig(fig_s)
            st.markdown("</div>", unsafe_allow_html=True)

        with g2:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown("**Validasi Sampel Manual Interaktif**")
            st.caption("Ubah kolom **Label manual** apabila pelabelan sistem kurang tepat untuk menghitung tingkat kesesuaian (Agreement Rate).")
            v_col1, v_col2 = st.columns([1.2, 1.0])
            sample_size = v_col1.slider("Ukuran sampel audit", 5, min(30, n), min(15, n), key="ig_val_size")
            if v_col2.button("Acak Ulang Sampel Validasi", key="ig_resample_btn"):
                st.session_state["ig_val_seed"] = int(st.session_state.get("ig_val_seed", 42)) + 7
            seed_val = int(st.session_state.get("ig_val_seed", 42))
            sample = scored.sample(n=sample_size, random_state=seed_val).reset_index(drop=True)

            edit_df = pd.DataFrame({
                "Penulis": sample["author_name"].fillna("-"),
                "Komentar": sample["comment_text"],
                "Skor": sample["sentiment_score"].round(2),
                "Label sistem": sample["sentiment"],
                "Label manual": sample["sentiment"],
            })
            edited = st.data_editor(
                edit_df,
                use_container_width=True,
                hide_index=True,
                disabled=["Penulis", "Komentar", "Skor", "Label sistem"],
                column_config={
                    "Label manual": st.column_config.SelectboxColumn(
                        "Label manual", options=["Positif", "Netral", "Negatif"], required=True
                    )
                },
                key="ig_sentiment_editor",
            )
            agree_rate = float((edited["Label manual"] == edited["Label sistem"]).mean()) * 100.0
            n_changed = int((edited["Label manual"] != edited["Label sistem"]).sum())
            va, vb, vc = st.columns(3)
            va.metric("Agreement Rate", fmt_pct(agree_rate, 1))
            vb.metric("Label Dikoreksi", fmt_int(n_changed))
            vc.download_button(
                "Unduh Hasil Audit (CSV)",
                edited.to_csv(index=False).encode("utf-8-sig"),
                file_name="validasi_sentimen_instagram.csv",
                mime="text/csv",
            )
            st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 2.4: IG KEYWORDS & NMF TOPICS
    # -----------------------------------------------------------------------
    elif subtab == "IG Keywords & NMF Topics":
        if comm_ig.empty:
            st.info("Belum ada komentar Instagram di database SQLite.")
            return

        texts = comm_ig["comment_text"].tolist()
        c_kw, c_nmf = st.columns([1.0, 1.2])
        with c_kw:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.subheader("Kata Kunci Dominan (TF-IDF)")
            kws = train.extract_keywords(texts, top_n=15)
            if not kws:
                st.info(f"Jumlah komentar belum memenuhi syarat minimal ({train.MIN_COMMENTS_KEYWORDS} komentar).")
            else:
                kw_df = pd.DataFrame(kws, columns=["Kata Kunci", "Bobot TF-IDF"])
                fig_kw = px.bar(
                    kw_df.iloc[::-1], x="Bobot TF-IDF", y="Kata Kunci", orientation="h",
                    color_discrete_sequence=[NEON_MAGENTA],
                )
                style_dark_fig(fig_kw, "Top 15 Unigram & Bigram Audiens Instagram", height=420)
                show_fig(fig_kw)
            st.markdown("</div>", unsafe_allow_html=True)

        with c_nmf:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.subheader("Topic Modeling Laten (NMF)")
            n_topics = st.slider("Jumlah Topik Laten (k)", 2, 6, 4, key="ig_nmf_k")
            nmf_res = train.nmf_topics(texts, n_topics=n_topics, top_words=8)
            if nmf_res["status"] != "ok":
                st.warning(
                    f"NMF Topic Modeling otomatis dinonaktifkan karena jumlah komentar valid ({nmf_res['n']}) "
                    f"belum memenuhi batas minimum {nmf_res['min_required']} komentar."
                )
            else:
                st.caption(
                    f"Dijalankan pada {fmt_int(nmf_res['n'])} komentar bermakna · "
                    f"Reconstruction Error: {fmt_dec(nmf_res['reconstruction_error'], 3)}"
                )
                for t in nmf_res["topics"]:
                    terms_str = " · ".join(f"`{w}`" for w in t["terms"])
                    st.markdown(
                        f"""
                        <div class="bento-micro">
                            <div style="font-weight:700;color:{NEON_CYAN};">
                                Topik #{t['topic']} — {fmt_int(t['n_docs'])} komentar ({fmt_pct(t['share'])})
                            </div>
                            <div style="font-size:0.86rem;margin-top:4px;color:{TEXT_PRIMARY};">{terms_str}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# WORKSPACE 3: TIKTOK STUDIO (KHUSUS TIKTOK)
# ---------------------------------------------------------------------------
def render_tiktok_studio(contents: pd.DataFrame, bundle: dict | None):
    st.markdown('<span class="section-badge">TikTok Studio · @officialketik</span>', unsafe_allow_html=True)
    st.title("TikTok Viral Velocity & Content Intelligence Studio")
    st.caption(
        "Workspace khusus TikTok: analisis kecepatan distribusi FYP, perbandingan Short Video vs Slideshow Carousel, "
        "model prediksi khusus TikTok, mekanika Share Rate, dan analisis Hook Caption."
    )

    subtab = st.radio(
        "Sub-Navigasi TikTok Studio",
        [
            "TT Overview & Viral Velocity",
            "TT Performance Predictor & Simulator",
            "TT Virality & Share Mechanics",
            "TT Hashtag & Hook Analyzer",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="sub_tt",
    )
    st.markdown("---")

    df_tt = contents[contents["platform"] == "TikTok"].copy()
    if df_tt.empty:
        st.warning("Belum ada data konten TikTok di database SQLite.")
        return

    # -----------------------------------------------------------------------
    # SUB-TAB 3.1: TT OVERVIEW & VIRAL VELOCITY
    # -----------------------------------------------------------------------
    if subtab == "TT Overview & Viral Velocity":
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f'<div class="bento-hero-cyan"><div class="kpi-eyebrow">Total Konten TikTok</div>'
            f'<div class="kpi-val">{fmt_int(len(df_tt))}</div>'
            f'<div class="kpi-sub">Total Play Count: {fmt_int(df_tt["primary_value"].sum())}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="bento-card"><div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Median Play Count</div>'
            f'<div class="kpi-val" style="color:{NEON_CYAN};">{fmt_int(df_tt["primary_value"].median())}</div>'
            f'<div class="kpi-sub" style="color:{TEXT_MUTED};">P90 Viral: {fmt_int(df_tt["primary_value"].quantile(0.9))}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="bento-card"><div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Median Engagement Rate</div>'
            f'<div class="kpi-val" style="color:{NEON_MAGENTA};">{fmt_pct(df_tt["engagement_rate"].median(), 2)}</div>'
            f'<div class="kpi-sub" style="color:{TEXT_MUTED};">Termasuk Likes, Comments, & Shares</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="bento-card"><div class="kpi-eyebrow" style="color:{TEXT_MUTED};">Median Share Rate</div>'
            f'<div class="kpi-val" style="color:{NEON_AMBER};">{fmt_pct(df_tt["share_rate"].median(), 3)}</div>'
            f'<div class="kpi-sub" style="color:{TEXT_MUTED};">Total Shares: {fmt_int(df_tt["shares"].fillna(0).sum())}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            fmt_tt = (
                df_tt.groupby("format_model")
                .agg(jumlah=("content_id", "size"), med_views=("primary_value", "median"), med_er=("engagement_rate", "median"))
                .reset_index()
            )
            fig_fmt = px.bar(
                fmt_tt, x="format_model", y="med_views", color="format_model",
                color_discrete_sequence=[NEON_CYAN, NEON_MAGENTA, NEON_AMBER],
            )
            style_dark_fig(fig_fmt, "Perbandingan Median Play Count per Format TikTok", height=340)
            fig_fmt.update_layout(showlegend=False)
            show_fig(fig_fmt)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            hr_tt = df_tt.groupby("publish_hour")["primary_value"].median().reset_index()
            fig_hr = go.Figure(
                go.Scatter(
                    x=hr_tt["publish_hour"],
                    y=hr_tt["primary_value"],
                    mode="lines+markers",
                    fill="tozeroy",
                    line=dict(color=NEON_CYAN, width=3, shape="spline"),
                    fillcolor="rgba(34,211,238,0.14)",
                )
            )
            style_dark_fig(fig_hr, "Kurva Jam Tayang Optimal TikTok (Median Play Count)", height=340)
            fig_hr.update_xaxes(title="Jam Publikasi (00–23 WIB)", dtick=2)
            show_fig(fig_hr)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("**Top 10 Video / Slideshow TikTok dengan Play Count Tertinggi**")
        top_tt = df_tt.sort_values("primary_value", ascending=False).head(10)[
            ["published_at", "format_model", "duration_sec", "primary_value", "likes", "comments_count", "shares", "engagement_rate", "caption"]
        ].copy()
        top_tt["published_at"] = top_tt["published_at"].dt.strftime("%Y-%m-%d %H:%M")
        top_tt["caption"] = top_tt["caption"].str.slice(0, 60) + "..."
        top_tt.columns = ["Waktu Tayang", "Format", "Durasi (dtk)", "Play Count", "Likes", "Komentar", "Shares", "ER (%)", "Caption"]
        show_table(top_tt)
        st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 3.2: TT PERFORMANCE PREDICTOR & SIMULATOR
    # -----------------------------------------------------------------------
    elif subtab == "TT Performance Predictor & Simulator":
        render_platform_predictor_ui("TikTok", df_tt, bundle)

    # -----------------------------------------------------------------------
    # SUB-TAB 3.3: TT VIRALITY & SHARE MECHANICS
    # -----------------------------------------------------------------------
    elif subtab == "TT Virality & Share Mechanics":
        valid_sh = df_tt[df_tt["shares"].notna() & (df_tt["primary_value"] > 0)].copy()
        if valid_sh.empty:
            st.info("Data metrik `shares` TikTok tidak tersedia.")
            return

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            valid_sh["log_views"] = np.log10(valid_sh["primary_value"].clip(lower=1))
            valid_sh["log_shares"] = np.log10(valid_sh["shares"].clip(lower=1))
            fig_quad = px.scatter(
                valid_sh,
                x="log_views",
                y="log_shares",
                color="format_model",
                hover_data=["primary_value", "shares", "likes", "share_rate"],
                color_discrete_sequence=[NEON_CYAN, NEON_MAGENTA, NEON_AMBER],
            )
            style_dark_fig(fig_quad, "Matriks Viralitas: Skala Views (log10) vs Shares (log10)", height=390)
            show_fig(fig_quad)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown("**Top 10 Konten TikTok Paling Banyak Dibagikan (Shares)**")
            top_sh = valid_sh.sort_values("shares", ascending=False).head(10)[
                ["format_model", "primary_value", "shares", "share_rate", "caption"]
            ].copy()
            top_sh["caption"] = top_sh["caption"].str.slice(0, 50) + "..."
            top_sh.columns = ["Format", "Views", "Shares", "Share Rate (%)", "Caption"]
            show_table(top_sh)
            st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 3.4: TT HASHTAG & HOOK ANALYZER
    # -----------------------------------------------------------------------
    elif subtab == "TT Hashtag & Hook Analyzer":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.subheader("Analisis Hook Caption TikTok")
            hook_rows = [
                {
                    "Tipe Hook": "Mengandung Tanda Tanya (?)",
                    "Jumlah": int((df_tt["has_question"] == 1).sum()),
                    "Median Views": df_tt.loc[df_tt["has_question"] == 1, "primary_value"].median(),
                    "Median ER (%)": df_tt.loc[df_tt["has_question"] == 1, "engagement_rate"].median(),
                },
                {
                    "Tipe Hook": "Tanpa Tanda Tanya",
                    "Jumlah": int((df_tt["has_question"] == 0).sum()),
                    "Median Views": df_tt.loc[df_tt["has_question"] == 0, "primary_value"].median(),
                    "Median ER (%)": df_tt.loc[df_tt["has_question"] == 0, "engagement_rate"].median(),
                },
                {
                    "Tipe Hook": "Mengandung Angka / Data (0-9)",
                    "Jumlah": int((df_tt["has_number"] == 1).sum()),
                    "Median Views": df_tt.loc[df_tt["has_number"] == 1, "primary_value"].median(),
                    "Median ER (%)": df_tt.loc[df_tt["has_number"] == 1, "engagement_rate"].median(),
                },
                {
                    "Tipe Hook": "Tanpa Angka",
                    "Jumlah": int((df_tt["has_number"] == 0).sum()),
                    "Median Views": df_tt.loc[df_tt["has_number"] == 0, "primary_value"].median(),
                    "Median ER (%)": df_tt.loc[df_tt["has_number"] == 0, "engagement_rate"].median(),
                },
            ]
            show_table(pd.DataFrame(hook_rows))
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.subheader("Top Hashtag TikTok Berdasarkan Median Views")
            net_tt = train.build_hashtag_network(df_tt, max_nodes=25, min_freq=3)
            if net_tt["status"] == "ok":
                show_table(net_tt["nodes_df"][["hashtag", "frekuensi", "median_views", "median_er", "degree_centrality"]])
            else:
                st.info("Jumlah kombinasi hashtag TikTok belum mencukupi.")
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# WORKSPACE 4: DATA, SQLITE & API PIPELINE
# ---------------------------------------------------------------------------
def render_data_pipeline_workspace(contents: pd.DataFrame, comments: pd.DataFrame, bundle: dict | None):
    st.markdown('<span class="section-badge">Data Engineering · SQLite · API Connector</span>', unsafe_allow_html=True)
    st.title("Data Management, SQLite Audit & API Pipeline")
    st.caption(
        "Kelola database SQLite (data/social_intel.db), unggah CSV dengan validasi kolom/tanggal/duplikasi/NULL, "
        "konfigurasi API Key (st.secrets / environment / sesi), uji koneksi API, dan latih ulang model ML."
    )

    subtab = st.radio(
        "Sub-Navigasi Pipeline Data",
        [
            "Database Audit & Model Training",
            "Upload & Validasi CSV",
            "Instagram & TikTok API Connector",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="sub_pipe",
    )
    st.markdown("---")

    # -----------------------------------------------------------------------
    # SUB-TAB 4.1: DATABASE AUDIT & MODEL TRAINING
    # -----------------------------------------------------------------------
    if subtab == "Database Audit & Model Training":
        audit = etl.audit_database()
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Konten di SQLite", fmt_int(audit["n_contents"]))
        a2.metric("Komentar di SQLite", fmt_int(audit["n_comments"]))
        a3.metric("Tanggal Tidak Valid", fmt_int(audit["invalid_dates"]))
        a4.metric("Komentar Tanpa Induk", fmt_int(audit["orphan_comments"]))

        col_l, col_r = st.columns([1.15, 1.0])
        with col_l:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.subheader("Kesiapan Metrik per Platform (Pemisahan Ketat)")
            st.caption(
                f"Syarat minimum pelatihan model prediksi: **{train.MIN_ROWS_MODEL} konten valid** per platform per metrik. "
                "Nilai tidak tersedia dipertahankan sebagai `NULL` (tidak pernah diubah menjadi 0)."
            )
            ready_df = train.data_readiness(contents)
            show_table(ready_df)

            if not audit["null_contents"].empty:
                st.markdown("**Audit Integritas Nilai Kosong (NULL) Tabel `contents`**")
                nc = audit["null_contents"].copy()
                nc.columns = ["Kolom", "Jumlah NULL", "Persentase NULL (%)"]
                show_table(nc)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_r:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.subheader("Orkestrasi Pelatihan ML & Kontrol SQLite")
            if bundle:
                st.success(
                    f"Model aktif terlatih pada **{bundle['trained_at']}** "
                    f"({fmt_int(bundle['n_contents'])} konten, {fmt_int(bundle['n_comments'])} komentar)."
                )
            else:
                st.warning("Belum ada artefak model tersimpan di `artifacts/models_bundle.joblib`.")

            if st.button("Latih / Perbarui Seluruh Model ML", type="primary", use_container_width=True):
                if contents.empty:
                    st.error("Database kosong. Masukkan data terlebih dahulu sebelum melatih model.")
                else:
                    with st.spinner("Melatih model regresi, klasifikasi, dan klasterisasi per platform..."):
                        train.train_all()
                        get_bundle_cached.clear()
                        st.rerun()

            st.markdown("---")
            st.markdown("**Pengelolaan Isi Database SQLite**")
            b1, b2 = st.columns(2)
            if b1.button("Muat Ulang Dataset Bawaan (IG & TT)", use_container_width=True):
                with st.spinner("Mengimpor dataset Instagram & TikTok ke SQLite..."):
                    rep = etl.seed_default_datasets()
                    get_data_cached.clear()
                    st.success(f"Berhasil memuat {rep['contents_new']} konten & {rep['comments_new']} komentar.")
                    st.rerun()

            confirm_clear = st.checkbox("Konfirmasi pengosongan seluruh isi database SQLite", key="confirm_db_clear")
            if b2.button("Kosongkan Database (0 Baris)", disabled=not confirm_clear, use_container_width=True):
                etl.clear_database()
                train.delete_bundle()
                get_data_cached.clear()
                get_bundle_cached.clear()
                st.warning("Database SQLite dan artefak model telah dikosongkan.")
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 4.2: UPLOAD & VALIDASI CSV
    # -----------------------------------------------------------------------
    elif subtab == "Upload & Validasi CSV":
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Unggah CSV (Ekspor Apify Mentah maupun CSV Templat Standar)")
        st.caption(
            "Sistem otomatis memeriksa kecocokan kolom, validitas format tanggal, duplikasi intra-file, "
            "duplikasi terhadap isi SQLite, serta persentase missing values sebelum data disimpan."
        )

        t1, t2 = st.columns(2)
        if etl.TEMPLATE_CONTENTS_CSV.exists():
            t1.download_button(
                "Unduh Templat CSV Konten (template_contents.csv)",
                etl.TEMPLATE_CONTENTS_CSV.read_bytes(),
                file_name="template_contents.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if etl.TEMPLATE_COMMENTS_CSV.exists():
            t2.download_button(
                "Unduh Templat CSV Komentar (template_comments.csv)",
                etl.TEMPLATE_COMMENTS_CSV.read_bytes(),
                file_name="template_comments.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        u1, u2 = st.columns(2)
        up_contents = u1.file_uploader("File CSV Konten (IG / TikTok / Apify Export)", type=["csv"], key="up_c")
        up_comments = u2.file_uploader("File CSV Komentar (Opsional)", type=["csv"], key="up_m")
        def_plat = st.selectbox(
            "Platform Default (jika kolom platform tidak ada di CSV)",
            ["Otomatis dari file", "Instagram", "TikTok"],
            key="up_def_plat",
        )
        plat_arg = None if def_plat == "Otomatis dari file" else def_plat

        df_c_raw = pd.read_csv(up_contents, low_memory=False) if up_contents is not None else None
        df_m_raw = pd.read_csv(up_comments, low_memory=False) if up_comments is not None else None

        if df_c_raw is not None:
            diag_c = etl.validate_dataframe(df_c_raw, kind="contents", default_platform=plat_arg)
            st.markdown("**Laporan Validasi Pra-Simpan (Konten)**")
            vc1, vc2, vc3, vc4 = st.columns(4)
            vc1.metric("Baris Mentah", fmt_int(diag_c["rows_raw"]))
            vc2.metric("Baris Valid", fmt_int(diag_c["rows_valid"]))
            vc3.metric("Duplikat di File", fmt_int(diag_c["duplicates_in_file"]))
            vc4.metric("Sudah Ada di SQLite", fmt_int(diag_c["duplicates_existing_in_db"]))
            for msg in diag_c["messages"]:
                st.info(msg)
            if diag_c["null_pct"]:
                null_df = pd.DataFrame(
                    [{"Kolom": k, "Missing Values (%)": round(v, 1)} for k, v in diag_c["null_pct"].items()]
                )
                show_table(null_df)

        if df_m_raw is not None:
            diag_m = etl.validate_dataframe(df_m_raw, kind="comments", default_platform=plat_arg)
            st.markdown("**Laporan Validasi Pra-Simpan (Komentar)**")
            vm1, vm2, vm3, vm4 = st.columns(4)
            vm1.metric("Baris Mentah", fmt_int(diag_m["rows_raw"]))
            vm2.metric("Baris Valid", fmt_int(diag_m["rows_valid"]))
            vm3.metric("Duplikat di File", fmt_int(diag_m["duplicates_in_file"]))
            vm4.metric("Sudah Ada di SQLite", fmt_int(diag_m["duplicates_existing_in_db"]))
            for msg in diag_m["messages"]:
                st.info(msg)

        if df_c_raw is not None or df_m_raw is not None:
            if st.button("Simpan Data Tervalidasi ke SQLite", type="primary"):
                try:
                    if df_c_raw is not None:
                        rep = etl.ingest_uploaded_csv(df_c_raw, df_m_raw, default_platform=plat_arg)
                    else:
                        rep = etl.ingest_comments_only(df_m_raw, default_platform=plat_arg)
                    get_data_cached.clear()
                    st.success(
                        f"Tersimpan ke SQLite: +{rep['contents_new']} konten baru ({rep['contents_updated']} diperbarui), "
                        f"+{rep['comments_new']} komentar baru ({rep['comments_updated']} diperbarui)."
                    )
                except ValueError as exc:
                    st.error(str(exc))
        st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # SUB-TAB 4.3: INSTAGRAM & TIKTOK API CONNECTOR
    # -----------------------------------------------------------------------
    elif subtab == "Instagram & TikTok API Connector":
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Konektor API Instagram, TikTok & Apify Cloud")
        st.caption(
            "API Key dibaca secara berurutan dari `st.secrets`, variabel lingkungan (`os.environ`), atau input sesi "
            "sementara di bawah ini. Kunci API tidak pernah ditulis secara permanen ke kode maupun database SQLite."
        )

        provider = st.selectbox("Pilih Layanan API", list(etl.API_PROVIDERS.keys()), key="api_provider_sel")
        meta = etl.API_PROVIDERS[provider]
        secret_name = meta["secret_key"]
        sess_key = f"sess_{secret_name}"

        token_val, token_source = resolve_api_token(secret_name, sess_key)
        st.info(f"Sumber Kredensial Aktif (`{secret_name}`): **{token_source}** — {meta['doc_hint']}")

        st.text_input(
            f"Masukkan {secret_name} (Input Sesi Sementara)",
            type="password",
            key=sess_key,
            placeholder="Tempel token API di sini jika belum diatur di .streamlit/secrets.toml",
        )
        token_val, token_source = resolve_api_token(secret_name, sess_key)

        c_btn1, c_btn2 = st.columns([1.0, 2.0])
        if c_btn1.button("Uji Koneksi API", use_container_width=True):
            with st.spinner(f"Menguji koneksi ke {provider}..."):
                st.session_state["api_test_result"] = etl.test_social_api_connection(provider, token_val or "")

        if "api_test_result" in st.session_state:
            res_t = st.session_state["api_test_result"]
            if res_t["ok"]:
                st.success(res_t["message"])
            else:
                st.error(res_t["message"])

        st.markdown("---")
        st.markdown("**Tarik Data Aktual dari Endpoint API ke SQLite**")
        f1, f2, f3 = st.columns([1.4, 1.0, 0.8])
        target_id = f1.text_input(
            "Target ID (IG Business ID / Apify Dataset ID / Akun)",
            placeholder="Contoh: 17841400000000000 atau dataset_id_apify",
            key="api_target_id",
        )
        plat_hint = f2.selectbox("Platform Target", ["Instagram", "TikTok"], key="api_plat_hint")
        max_items = f3.number_input("Maks. Item", min_value=5, max_value=200, value=30, key="api_max_items")

        if st.button("Tarik & Simpan Data dari API", type="primary", disabled=token_val is None):
            try:
                with st.spinner("Mengambil data aktual dari API..."):
                    rep_api = etl.fetch_social_api_data(
                        provider=provider,
                        api_token=token_val or "",
                        target_id_or_dataset=target_id,
                        platform_hint=plat_hint,
                        max_items=int(max_items),
                    )
                get_data_cached.clear()
                st.success(
                    f"Sinkronisasi API selesai: +{rep_api['contents_new']} konten baru "
                    f"({rep_api['contents_updated']} diperbarui)."
                )
            except etl.SocialAPIError as exc:
                st.error(str(exc))
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MAIN ENTRYPOINT & SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    ensure_initialized()

    contents, comments = get_data_cached(db_signature())
    bundle = get_bundle_cached(train.bundle_version())

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 8px 4px 16px 4px;">
                <div style="font-size:0.74rem;font-weight:800;letter-spacing:0.08em;color:{NEON_MAGENTA};text-transform:uppercase;">
                    KETIK MEDIA ANALYTICS
                </div>
                <div style="font-size:1.25rem;font-weight:800;color:#FFFFFF;margin-top:2px;">
                    Content Intelligence
                </div>
                <div style="font-size:0.78rem;color:{TEXT_MUTED};margin-top:3px;">
                    Instagram & TikTok Unified Suite
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        workspace = st.radio(
            "Workspace Utama",
            [
                "Cross-Platform Hub",
                "Instagram Studio",
                "TikTok Studio",
                "Data, SQLite & API Pipeline",
            ],
            label_visibility="collapsed",
            key="main_workspace",
        )

        st.markdown("---")
        n_ig = int((contents["platform"] == "Instagram").sum()) if len(contents) else 0
        n_tt = int((contents["platform"] == "TikTok").sum()) if len(contents) else 0
        st.markdown(
            f"""
            <div class="bento-card" style="padding:14px;">
                <div style="font-size:0.72rem;font-weight:700;color:{TEXT_MUTED};text-transform:uppercase;letter-spacing:0.05em;">
                    Status SQLite Aktif
                </div>
                <div style="margin-top:8px;font-size:0.86rem;">
                    <span class="ring-dot" style="border-color:{NEON_MAGENTA};"></span>
                    Instagram: <b>{fmt_int(n_ig)}</b> konten
                </div>
                <div style="margin-top:5px;font-size:0.86rem;">
                    <span class="ring-dot" style="border-color:{NEON_CYAN};"></span>
                    TikTok: <b>{fmt_int(n_tt)}</b> konten
                </div>
                <div style="margin-top:5px;font-size:0.86rem;">
                    <span class="ring-dot" style="border-color:{NEON_EMERALD};"></span>
                    Komentar: <b>{fmt_int(len(comments))}</b> baris
                </div>
                <div style="margin-top:8px;font-size:0.75rem;color:{TEXT_DIM};">
                    Model ML: {'Siap (' + bundle['trained_at'][:10] + ')' if bundle else 'Belum dilatih'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if workspace == "Cross-Platform Hub":
        render_cross_platform_hub(contents, comments, bundle)
    elif workspace == "Instagram Studio":
        render_instagram_studio(contents, comments, bundle)
    elif workspace == "TikTok Studio":
        render_tiktok_studio(contents, bundle)
    elif workspace == "Data, SQLite & API Pipeline":
        render_data_pipeline_workspace(contents, comments, bundle)


if __name__ == "__main__":
    main()
