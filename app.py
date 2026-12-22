"""
app.py
------
Streamlit Web Application: PC Game Price Predictor & Smart Buying Advisor

Predicts the fair market price of a PC game using a trained scikit-learn
regression pipeline on 47,000+ real Steam Store PC games, evaluates whether a
listed store price is a Good Deal / Fair Price / Overpriced, compares real
Steam alternatives, and provides interactive EDA & model evaluation dashboards.

Run:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "pc_games_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_price_model.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
ASSETS_DIR = BASE_DIR / "assets"

GENRE_OPTIONS = [
    ("action", "Action"),
    ("adventure", "Adventure"),
    ("casual", "Casual"),
    ("indie", "Indie"),
    ("rpg", "RPG"),
    ("simulation", "Simulation"),
    ("strategy", "Strategy"),
    ("racing", "Racing"),
    ("sports", "Sports"),
    ("early_access", "Early Access"),
    ("massively_multiplayer", "Massively Multiplayer"),
]

TAG_OPTIONS = [
    ("singleplayer", "Singleplayer"),
    ("multiplayer", "Multiplayer"),
    ("coop", "Co-op"),
    ("open_world", "Open World"),
    ("story_rich", "Story Rich"),
    ("3d", "3D"),
    ("2d", "2D"),
    ("fps", "FPS"),
    ("horror", "Horror"),
    ("anime", "Anime"),
    ("pixel_graphics", "Pixel Graphics"),
    ("survival", "Survival"),
    ("sandbox", "Sandbox"),
    ("souls_like", "Souls-like"),
    ("vr", "VR"),
]

SENTIMENT_SCORE_MAP = {
    "Overwhelmingly Positive": 9,
    "Very Positive": 8,
    "Mostly Positive": 7,
    "Positive": 6,
    "Mixed": 5,
    "Mostly Negative": 4,
    "Negative": 3,
    "Very Negative": 2,
    "Overwhelmingly Negative": 1,
    "Low Review Count": 5,
}

PRESETS = {
    "Custom Input": None,
    "AAA Open-World RPG (e.g., Elden Ring style)": {
        "release_year": 2022,
        "primary_genre": "Action",
        "extra_genres": ["Action", "RPG", "Adventure"],
        "tags": ["Singleplayer", "Multiplayer", "Co-op", "Open World", "3D", "Souls-like", "Story Rich"],
        "platforms": ["Windows"],
        "publisher": "BANDAI NAMCO Entertainment",
        "self_published": False,
        "min_ram_gb": 12.0,
        "cpu_tier": 2,
        "gpu_tier": 3,
        "num_languages": 14,
        "num_tags": 20,
        "sentiment": "Very Positive",
        "review_count": 150000,
        "use_metacritic": True,
        "metacritic": 92,
        "pegi": 16,
        "listed_price_usd": 41.31,
    },
    "Hit Indie Roguelike (e.g., Hades style)": {
        "release_year": 2020,
        "primary_genre": "Action",
        "extra_genres": ["Action", "Indie", "RPG"],
        "tags": ["Singleplayer", "Story Rich", "2D"],
        "platforms": ["Windows", "Mac OS"],
        "publisher": "Other / Indie Publisher",
        "self_published": True,
        "min_ram_gb": 4.0,
        "cpu_tier": 1,
        "gpu_tier": 2,
        "num_languages": 11,
        "num_tags": 18,
        "sentiment": "Overwhelmingly Positive",
        "review_count": 80000,
        "use_metacritic": True,
        "metacritic": 93,
        "pegi": 12,
        "listed_price_usd": 8.28,
    },
    "Mid-Tier Strategy Game": {
        "release_year": 2021,
        "primary_genre": "Strategy",
        "extra_genres": ["Strategy", "Simulation"],
        "tags": ["Singleplayer", "Multiplayer", "3D", "Sandbox"],
        "platforms": ["Windows", "Mac OS", "Linux"],
        "publisher": "Paradox Interactive",
        "self_published": False,
        "min_ram_gb": 8.0,
        "cpu_tier": 2,
        "gpu_tier": 2,
        "num_languages": 8,
        "num_tags": 15,
        "sentiment": "Mostly Positive",
        "review_count": 4500,
        "use_metacritic": True,
        "metacritic": 79,
        "pegi": 12,
        "listed_price_usd": 22.00,
    },
    "Budget Indie Horror Game": {
        "release_year": 2021,
        "primary_genre": "Indie",
        "extra_genres": ["Indie", "Adventure"],
        "tags": ["Singleplayer", "Horror", "3D", "Story Rich"],
        "platforms": ["Windows"],
        "publisher": "Other / Indie Publisher",
        "self_published": True,
        "min_ram_gb": 4.0,
        "cpu_tier": 1,
        "gpu_tier": 1,
        "num_languages": 2,
        "num_tags": 10,
        "sentiment": "Positive",
        "review_count": 45,
        "use_metacritic": False,
        "metacritic": 70,
        "pegi": 0,
        "listed_price_usd": 9.99,
    },
}

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PC Game Price Predictor | Buying Advisor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0d9488 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        color: #ffffff;
        font-size: 1.95rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-box p {
        color: #e2e8f0;
        font-size: 0.98rem;
        margin: 0;
    }
    .kpi-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        height: 100%;
    }
    .kpi-label {
        color: #475569;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        color: #0f172a;
        font-size: 1.24rem;
        font-weight: 700;
        line-height: 1.22;
        word-break: normal;
        overflow-wrap: break-word;
    }
    .kpi-sub {
        color: #64748b;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }
    .verdict-box {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0 1rem 0;
        border: 1px solid transparent;
    }
    .verdict-buy {
        background: #ecfdf5;
        border-color: #10b981;
        color: #065f46;
    }
    .verdict-fair {
        background: #eff6ff;
        border-color: #3b82f6;
        color: #1e40af;
    }
    .verdict-high {
        background: #fffbeb;
        border-color: #f59e0b;
        color: #92400e;
    }
    .verdict-over {
        background: #fef2f2;
        border-color: #ef4444;
        color: #991b1b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Caching Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ML pipeline...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner="Loading Steam PC games dataset...")
def load_metadata():
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Loading Steam PC games dataset...")
def load_dataset():
    return pd.read_csv(DATA_PATH)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_publisher_catalog"] = np.log1p(out["publisher_catalog_count"].clip(lower=0))
    out["has_exact_positive_pct"] = out["positive_pct"].notna().astype(int)
    out["has_review_count"] = out["review_count"].notna().astype(int)
    out["log_review_count"] = np.log1p(out["review_count"].fillna(0).clip(lower=0))
    out["has_pegi"] = (out["pegi_rating"].fillna(0) > 0).astype(int)
    out["has_metacritic"] = out["metacritic_score"].notna().astype(int)
    out["publisher"] = out["publisher"].fillna("Unknown Publisher").astype(str).str.strip()
    out["primary_genre"] = out["primary_genre"].fillna("Indie").astype(str).str.strip()
    out["review_sentiment"] = out["review_sentiment"].fillna("Low Review Count").astype(str).str.strip()
    return out


def format_price(usd_amount: float, currency: str, meta: dict) -> str:
    if currency == "INR (₹)":
        val = usd_amount * meta["inr_per_usd"]
        return f"₹{val:,.0f}"
    if currency == "IDR (Rp)":
        val = usd_amount * meta["idr_per_usd"]
        return f"Rp {val:,.0f}"
    return f"${usd_amount:,.2f}"


def convert_price(usd_amount: float, currency: str, meta: dict) -> float:
    if currency == "INR (₹)":
        return usd_amount * meta["inr_per_usd"]
    if currency == "IDR (Rp)":
        return usd_amount * meta["idr_per_usd"]
    return usd_amount


def currency_symbol(currency: str) -> str:
    if currency == "INR (₹)":
        return "₹"
    if currency == "IDR (Rp)":
        return "Rp "
    return "$"


def compute_verdict(listed_usd: float, predicted_usd: float, mae_usd: float):
    """Return (label, css_class, explanation, diff_pct)."""
    if predicted_usd <= 0:
        return "Fair Price", "verdict-fair", "Unable to compute discount percentage.", 0.0
    diff_usd = listed_usd - predicted_usd
    diff_pct = (diff_usd / predicted_usd) * 100.0
    tolerance = max(1.0, mae_usd * 0.5)

    if diff_pct <= -15 or diff_usd <= -max(2.0, mae_usd):
        return (
            "Strong Buy — Great Deal",
            "verdict-buy",
            f"Listed price is {abs(diff_pct):.1f}% below the ML fair market estimate. Excellent time to buy!",
            diff_pct,
        )
    if abs(diff_usd) <= tolerance or abs(diff_pct) <= 15:
        return (
            "Fair Price — Reasonable Buy",
            "verdict-fair",
            f"Listed price sits right around the fair market estimate (within {abs(diff_pct):.1f}%).",
            diff_pct,
        )
    if diff_pct <= 40:
        return (
            "Slightly High — Consider a Sale",
            "verdict-high",
            f"Listed price is {diff_pct:.1f}% above the fair market estimate. Wishlist and watch for a 20–35% discount.",
            diff_pct,
        )
    return (
        "Overpriced — Wait for Sale",
        "verdict-over",
        f"Listed price is {diff_pct:.1f}% above what comparable PC games cost. Waiting for a seasonal sale is strongly advised.",
        diff_pct,
    )


def render_kpi(col, label: str, value: str, sub: str = "", border_color: str = "#2563eb"):
    col.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Load Artifacts
# ---------------------------------------------------------------------------
if not (DATA_PATH.exists() and MODEL_PATH.exists() and META_PATH.exists()):
    st.error("Required dataset or trained model files are missing. Please run `prepare_dataset.py` and `train_model.py` first.")
    st.stop()

model = load_model()
meta = load_metadata()
df_raw = load_dataset()
df_eng = engineer_features(df_raw)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎮 App Settings")
    currency = st.selectbox(
        "Display Currency",
        options=["USD ($)", "INR (₹)", "IDR (Rp)"],
        index=0,
        help="Dataset prices are from Steam Indonesia (2022) converted at 1 USD = 14,500 IDR. INR uses 1 USD = 84 INR.",
    )
    st.markdown("---")
    st.markdown("### Model Summary")
    bm = meta["best_metrics"]
    st.markdown(
        f"""
        - **Dataset:** `{meta['dataset_rows']:,}` paid PC games
        - **Features:** `{len(meta['all_features'])}` engineered inputs
        - **Best Model:** `{meta['best_model_name']}`
        - **Test R²:** `{bm['R2']:.4f}`
        - **5-Fold CV R²:** `{meta['cv_r2_mean']:.4f} ± {meta['cv_r2_std']:.4f}`
        - **MAE:** `{format_price(bm['MAE'], currency, meta)}`
        - **RMSE:** `{format_price(bm['RMSE'], currency, meta)}`
        """
    )
    st.markdown("---")
    st.info(
        "**Regional Pricing Note:** Source prices come from Steam Indonesia (2022) "
        "converted to USD eq. (1 USD = 14,500 IDR), so AAA titles appear around "
        "$40–$50 rather than US retail $60–$70. Compare listed prices in the same "
        "regional tier for the most accurate buying verdict."
    )
    st.caption("Built with Python, Scikit-learn, Plotly & Streamlit • Developed using Google Antigravity")

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>PC Game Price Predictor & Smart Buying Advisor</h1>
        <p>Estimate the fair market price of any PC game from its specs, genres, reviews & publisher — and know instantly whether to buy now or wait for a sale.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_lookup, tab_eda, tab_model = st.tabs([
    "🎯 Price Predictor & Buy Advisor",
    "🔍 Look Up Real Steam Games",
    "📊 Market Insights (EDA)",
    "🤖 Model Performance & About",
])

# ===========================================================================
# TAB 1: Price Predictor & Buy Advisor
# ===========================================================================
with tab_predict:
    st.subheader("Estimate Fair Market Price Before You Buy")

    preset_name = st.selectbox(
        "Quick-load an example game profile (optional):",
        options=list(PRESETS.keys()),
        index=1,
    )
    preset = PRESETS[preset_name]

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("#### 1. Game Profile & Content")
        release_year = st.slider(
            "Release Year",
            min_value=1998,
            max_value=2026,
            value=preset["release_year"] if preset else 2022,
        )
        genre_list = meta["primary_genres"]
        default_pg = preset["primary_genre"] if preset and preset["primary_genre"] in genre_list else "Action"
        primary_genre = st.selectbox("Primary Genre", options=genre_list, index=genre_list.index(default_pg))

        all_genre_labels = [lbl for _, lbl in GENRE_OPTIONS]
        selected_genres = st.multiselect(
            "All Applicable Genres",
            options=all_genre_labels,
            default=preset["extra_genres"] if preset else ["Action", "RPG"],
        )
        all_tag_labels = [lbl for _, lbl in TAG_OPTIONS]
        selected_tags = st.multiselect(
            "Key Gameplay Tags",
            options=all_tag_labels,
            default=preset["tags"] if preset else ["Singleplayer", "3D"],
        )
        selected_platforms = st.multiselect(
            "Supported Platforms",
            options=["Windows", "Mac OS", "Linux", "VR Supported"],
            default=preset["platforms"] if preset else ["Windows"],
        )
        num_tags_input = st.slider(
            "Total Storefront Tags Count",
            min_value=1,
            max_value=25,
            value=preset["num_tags"] if preset else max(6, len(selected_tags) + 5),
        )
        num_languages = st.slider(
            "Supported Languages Count",
            min_value=1,
            max_value=30,
            value=preset["num_languages"] if preset else 8,
        )

    with col_right:
        st.markdown("#### 2. Hardware, Reviews & Publisher")
        pub_options = ["Other / Indie Publisher"] + meta["top_publishers"]
        default_pub = preset["publisher"] if preset and preset["publisher"] in pub_options else "Other / Indie Publisher"
        publisher = st.selectbox("Publisher", options=pub_options, index=pub_options.index(default_pub))
        self_published = st.checkbox(
            "Self-published (Developer = Publisher)",
            value=preset["self_published"] if preset else (publisher == "Other / Indie Publisher"),
        )

        hw1, hw2, hw3 = st.columns(3)
        with hw1:
            min_ram_gb = st.selectbox(
                "Minimum RAM (GB)",
                options=[0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0],
                index=[0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0].index(
                    preset["min_ram_gb"] if preset else 8.0
                ),
            )
        with hw2:
            cpu_map = {1: "Basic / Legacy", 2: "Mid (i5 / Ryzen 3-5)", 3: "High (i7+ / Ryzen 7+)"}
            cpu_tier = st.selectbox(
                "CPU Tier",
                options=[1, 2, 3],
                format_func=lambda x: cpu_map[x],
                index=(preset["cpu_tier"] - 1) if preset else 1,
            )
        with hw3:
            gpu_map = {1: "Integrated / Basic", 2: "Entry Dedicated", 3: "Mid/High Dedicated"}
            gpu_tier = st.selectbox(
                "GPU Tier",
                options=[1, 2, 3],
                format_func=lambda x: gpu_map[x],
                index=(preset["gpu_tier"] - 1) if preset else 1,
            )

        rev1, rev2 = st.columns(2)
        with rev1:
            sentiments = meta["review_sentiments"]
            default_sent = preset["sentiment"] if preset else "Very Positive"
            review_sentiment = st.selectbox("User Review Sentiment", options=sentiments, index=sentiments.index(default_sent))
        with rev2:
            review_count = st.number_input(
                "Approx. Total Reviews",
                min_value=0,
                max_value=5000000,
                value=int(preset["review_count"]) if preset else 5000,
                step=100,
            )

        mc1, mc2, mc3 = st.columns([1.2, 1.2, 1])
        with mc1:
            use_metacritic = st.checkbox(
                "Has Metacritic Score",
                value=preset["use_metacritic"] if preset else False,
            )
        with mc2:
            metacritic_score = st.slider(
                "Metacritic (0–100)",
                min_value=20,
                max_value=100,
                value=int(preset["metacritic"]) if preset else 80,
                disabled=not use_metacritic,
            )
        with mc3:
            pegi_opts = [0, 3, 7, 12, 16, 18]
            pegi_rating = st.selectbox(
                "PEGI Rating",
                options=pegi_opts,
                format_func=lambda x: "Unrated" if x == 0 else f"PEGI {x}",
                index=pegi_opts.index(preset["pegi"] if preset else 12),
            )

        default_listed_curr = convert_price(preset["listed_price_usd"] if preset else 19.99, currency, meta)
        listed_price_input = st.number_input(
            f"Store Listed Price ({currency}) — Optional for Deal Check",
            min_value=0.0,
            value=round(float(default_listed_curr), 2 if currency == "USD ($)" else 0),
            step=1.0 if currency == "USD ($)" else (100.0 if currency == "INR (₹)" else 10000.0),
            help="Enter the current price you see on Steam/store to check if it's a Good Deal or Overpriced.",
        )

    predict_clicked = st.button("🚀 Predict Fair Price & Buying Verdict", type="primary", use_container_width=True)

    # Build inference row (runs automatically on preset load or button click)
    effective_pub = publisher if publisher != "Other / Indie Publisher" else "Unknown Indie Studio"
    pub_catalog_count = meta["publisher_catalog_counts"].get(effective_pub, 1)
    effective_genres = set(selected_genres) | {primary_genre}
    effective_tags = set(selected_tags)

    row = {
        "release_year": min(release_year, 2022),  # Clamp to training year range cleanly
        "num_genres": max(1, len(effective_genres)),
        "num_platforms": max(1, len(selected_platforms)),
        "platform_windows": int("Windows" in selected_platforms),
        "platform_mac": int("Mac OS" in selected_platforms),
        "platform_linux": int("Linux" in selected_platforms),
        "platform_vr": int("VR Supported" in selected_platforms),
        "min_ram_gb": float(min_ram_gb),
        "cpu_tier": int(cpu_tier),
        "gpu_tier": int(gpu_tier),
        "num_languages": int(num_languages),
        "num_tags": max(len(effective_tags), int(num_tags_input)),
        "is_self_published": int(self_published),
        "publisher_catalog_count": int(pub_catalog_count),
        "review_score_ordinal": SENTIMENT_SCORE_MAP.get(review_sentiment, 5),
        "positive_pct": np.nan,
        "review_count": float(review_count) if review_count > 0 else np.nan,
        "pegi_rating": int(pegi_rating),
        "metacritic_score": float(metacritic_score) if use_metacritic else np.nan,
        "primary_genre": primary_genre,
        "review_sentiment": review_sentiment,
        "publisher": effective_pub,
    }
    for col_suffix, label in GENRE_OPTIONS:
        row[f"genre_{col_suffix}"] = int(label in effective_genres)
    for col_suffix, label in TAG_OPTIONS:
        row[f"tag_{col_suffix}"] = int(label in effective_tags)

    input_df = engineer_features(pd.DataFrame([row]))
    pred_usd = float(np.clip(model.predict(input_df[meta["all_features"]])[0], 0.50, 80.00))
    mae_usd = float(bm["MAE"])
    low_usd = max(0.50, pred_usd - mae_usd)
    high_usd = pred_usd + mae_usd
    sale_35_usd = max(0.50, pred_usd * 0.65)

    # Convert entered listed price back to USD eq. for verdict calculation
    if currency == "INR (₹)":
        listed_usd = listed_price_input / meta["inr_per_usd"]
    elif currency == "IDR (Rp)":
        listed_usd = listed_price_input / meta["idr_per_usd"]
    else:
        listed_usd = listed_price_input

    verdict_label, verdict_css, verdict_desc, diff_pct = compute_verdict(listed_usd, pred_usd, mae_usd)

    st.markdown("---")
    st.markdown("### 💡 Prediction & Buying Recommendation")
    if release_year > 2022:
        st.caption(
            f"Note: Training data spans Steam releases up to 2022; year `{release_year}` is modeled using the 2022 market baseline."
        )

    k1, k2, k3, k4 = st.columns(4)
    render_kpi(k1, "Predicted Fair Price", format_price(pred_usd, currency, meta), "ML market estimate", "#2563eb")
    render_kpi(
        k2,
        "Expected Range (± MAE)",
        f"{format_price(low_usd, currency, meta)} – {format_price(high_usd, currency, meta)}",
        f"MAE: {format_price(mae_usd, currency, meta)}",
        "#6366f1",
    )
    render_kpi(
        k3,
        "Target Sale Price (35% Off)",
        format_price(sale_35_usd, currency, meta),
        "Smart wishlist alert price",
        "#0d9488",
    )
    v_color = "#10b981" if "buy" in verdict_css else ("#3b82f6" if "fair" in verdict_css else ("#f59e0b" if "high" in verdict_css else "#ef4444"))
    render_kpi(k4, "Listed vs Fair Price", f"{diff_pct:+.1f}%", verdict_label.split("—")[0].strip(), v_color)

    if listed_price_input > 0:
        st.markdown(
            f"""
            <div class="verdict-box {verdict_css}">
                <strong>Verdict: {verdict_label}</strong><br/>
                {verdict_desc}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Interactive Gauge Chart + Price Comparison Bar
    g_col, s_col = st.columns([1.05, 1.35])
    with g_col:
        max_axis = max(pred_usd, listed_usd, 10.0) * 1.35
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=convert_price(listed_usd if listed_price_input > 0 else pred_usd, currency, meta),
                delta={
                    "reference": convert_price(pred_usd, currency, meta),
                    "increasing": {"color": "#ef4444"},
                    "decreasing": {"color": "#10b981"},
                    "valueformat": ".2f" if currency == "USD ($)" else ",.0f",
                },
                number={
                    "prefix": currency_symbol(currency),
                    "valueformat": ".2f" if currency == "USD ($)" else ",.0f",
                },
                title={"text": "Listed vs Fair Price", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, convert_price(max_axis, currency, meta)]},
                    "bar": {"color": "#0f172a"},
                    "steps": [
                        {"range": [0, convert_price(pred_usd * 0.85, currency, meta)], "color": "#bbf7d0"},
                        {"range": [convert_price(pred_usd * 0.85, currency, meta), convert_price(pred_usd * 1.15, currency, meta)], "color": "#bfdbfe"},
                        {"range": [convert_price(pred_usd * 1.15, currency, meta), convert_price(pred_usd * 1.40, currency, meta)], "color": "#fde68a"},
                        {"range": [convert_price(pred_usd * 1.40, currency, meta), convert_price(max_axis, currency, meta)], "color": "#fecaca"},
                    ],
                    "threshold": {
                        "line": {"color": "#2563eb", "width": 4},
                        "thickness": 0.8,
                        "value": convert_price(pred_usd, currency, meta),
                    },
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(l=28, r=28, t=55, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with s_col:
        st.markdown("#### Similar Real PC Games on Steam")
        sim = df_raw[df_raw["primary_genre"] == primary_genre].copy()
        if len(sim) < 10:
            sim = df_raw.copy()
        sim["_dist"] = (
            ((sim["price_usd"] - pred_usd) / max(pred_usd, 3.0)) ** 2 * 2.0
            + ((sim["min_ram_gb"] - min_ram_gb) / 8.0) ** 2
            + ((sim["release_year"] - min(release_year, 2022)) / 10.0) ** 2
        )
        sim_top = sim.sort_values(["_dist", "review_count"], ascending=[True, False], na_position="last").head(7)
        sim_display = pd.DataFrame({
            "Game Title": sim_top["title"],
            "Year": sim_top["release_year"].astype(int),
            "RAM (GB)": sim_top["min_ram_gb"],
            "Sentiment": sim_top["review_sentiment"],
            f"Actual Price ({currency})": sim_top["price_usd"].apply(lambda x: format_price(x, currency, meta)),
        })
        st.dataframe(sim_display, hide_index=True, use_container_width=True)


# ===========================================================================
# TAB 2: Look Up Real Steam Games
# ===========================================================================
with tab_lookup:
    st.subheader("Check Real Steam Games: Actual Price vs ML Fair Price")
    st.write("Search any of the 47,198 PC games in the dataset to evaluate whether its listed price is a fair deal.")

    search_q = st.text_input("Search game title:", value="", placeholder="e.g., ELDEN RING, God of War, Hades, Hollow Knight, Stardew Valley...")
    if search_q.strip():
        matches = df_eng[df_eng["title"].str.contains(search_q.strip(), case=False, na=False)].head(25)
    else:
        featured = [
            "ELDEN RING", "God of War", "Red Dead Redemption 2", "Cyberpunk 2077",
            "Disco Elysium - The Final Cut", "Stardew Valley", "Hollow Knight",
            "Hades", "Portal 2", "Half-Life 2", "BioShock Infinite", "The Witcher 3: Wild Hunt",
        ]
        matches = df_eng[df_eng["title"].isin(featured)].copy()

    if matches.empty:
        st.warning("No matching games found. Try a shorter keyword.")
    else:
        matches = matches.copy()
        matches["pred_usd"] = np.clip(model.predict(matches[meta["all_features"]]), 0.50, 80.00)
        matches["diff_pct"] = ((matches["price_usd"] - matches["pred_usd"]) / matches["pred_usd"]) * 100.0
        matches["verdict"] = matches.apply(
            lambda r: compute_verdict(r["price_usd"], r["pred_usd"], float(bm["MAE"]))[0],
            axis=1,
        )

        # Chart comparing Actual vs Predicted for top 10 shown games
        chart_df = matches.head(10).melt(
            id_vars=["title"],
            value_vars=["price_usd", "pred_usd"],
            var_name="Type",
            value_name="USD",
        )
        chart_df["Price"] = chart_df["USD"].apply(lambda x: convert_price(x, currency, meta))
        chart_df["Type"] = chart_df["Type"].map({"price_usd": "Actual Steam Price", "pred_usd": "ML Fair Price"})
        fig_cmp = px.bar(
            chart_df,
            x="title",
            y="Price",
            color="Type",
            barmode="group",
            color_discrete_map={"Actual Steam Price": "#1E3A8A", "ML Fair Price": "#0D9488"},
            title=f"Actual Steam Price vs ML Predicted Fair Price ({currency})",
            labels={"title": "Game", "Price": f"Price ({currency})"},
        )
        fig_cmp.update_layout(height=390, xaxis_tickangle=-25)
        st.plotly_chart(fig_cmp, use_container_width=True)

        disp = pd.DataFrame({
            "Title": matches["title"],
            "Year": matches["release_year"].astype(int),
            "Genre": matches["primary_genre"],
            "Publisher": matches["publisher"],
            "RAM (GB)": matches["min_ram_gb"],
            "Metacritic": matches["metacritic_score"].fillna(0).apply(lambda x: "—" if x == 0 else f"{int(x)}"),
            f"Actual ({currency})": matches["price_usd"].apply(lambda x: format_price(x, currency, meta)),
            f"Predicted ({currency})": matches["pred_usd"].apply(lambda x: format_price(x, currency, meta)),
            "Diff (%)": matches["diff_pct"].apply(lambda x: f"{x:+.1f}%"),
            "Buying Verdict": matches["verdict"],
        })
        st.dataframe(disp, hide_index=True, use_container_width=True)


# ===========================================================================
# TAB 3: Market Insights (EDA)
# ===========================================================================
with tab_eda:
    st.subheader("Exploratory Data Analysis — Steam PC Game Pricing")
    f1, f2 = st.columns([2, 1.3])
    with f1:
        yr_range = st.slider("Filter Release Year Range", 1998, 2022, (2010, 2022))
    with f2:
        sel_genre_filter = st.multiselect(
            "Filter Primary Genres (leave empty for all)",
            options=meta["primary_genres"],
            default=[],
        )

    eda_df = df_raw[(df_raw["release_year"] >= yr_range[0]) & (df_raw["release_year"] <= yr_range[1])].copy()
    if sel_genre_filter:
        eda_df = eda_df[eda_df["primary_genre"].isin(sel_genre_filter)]
    eda_df["price_disp"] = eda_df["price_usd"].apply(lambda x: convert_price(x, currency, meta))

    e1, e2, e3, e4 = st.columns(4)
    render_kpi(e1, "Filtered Games", f"{len(eda_df):,}", f"of {len(df_raw):,} total", "#2563eb")
    render_kpi(e2, "Mean Price", format_price(eda_df["price_usd"].mean(), currency, meta), "Average across filter", "#0d9488")
    render_kpi(e3, "Median Price", format_price(eda_df["price_usd"].median(), currency, meta), "Typical game price", "#6366f1")
    render_kpi(e4, "Max Price", format_price(eda_df["price_usd"].max(), currency, meta), "Highest paid title", "#d97706")

    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            eda_df, x="price_disp", nbins=40,
            title=f"PC Game Price Distribution ({currency})",
            labels={"price_disp": f"Price ({currency})"},
            color_discrete_sequence=["#2563eb"],
        )
        fig_hist.update_layout(height=360)
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        top_g = eda_df["primary_genre"].value_counts().head(10).index
        g_agg = (
            eda_df[eda_df["primary_genre"].isin(top_g)]
            .groupby("primary_genre")["price_disp"]
            .agg(["mean", "median"])
            .reset_index()
            .sort_values("mean", ascending=True)
        )
        fig_g = px.bar(
            g_agg, y="primary_genre", x=["mean", "median"], barmode="group",
            orientation="h",
            title=f"Mean vs Median Price by Genre ({currency})",
            labels={"value": f"Price ({currency})", "primary_genre": "Genre", "variable": "Metric"},
            color_discrete_map={"mean": "#2563eb", "median": "#10b981"},
        )
        fig_g.update_layout(height=360)
        st.plotly_chart(fig_g, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        yr_agg = eda_df.groupby("release_year")["price_disp"].agg(["mean", "median"]).reset_index()
        fig_yr = px.line(
            yr_agg, x="release_year", y=["mean", "median"], markers=True,
            title=f"Price Trend Over Time ({currency})",
            labels={"value": f"Price ({currency})", "release_year": "Release Year", "variable": "Metric"},
            color_discrete_map={"mean": "#2563eb", "median": "#10b981"},
        )
        fig_yr.update_layout(height=360)
        st.plotly_chart(fig_yr, use_container_width=True)

    with c4:
        ram_bins = [0, 1.5, 2.5, 4.5, 6.5, 8.5, 16.5, 65]
        ram_labels = ["≤1 GB", "2 GB", "4 GB", "6 GB", "8 GB", "12–16 GB", ">16 GB"]
        eda_df["ram_bucket"] = pd.cut(eda_df["min_ram_gb"], bins=ram_bins, labels=ram_labels)
        r_agg = eda_df.groupby("ram_bucket", observed=True)["price_disp"].mean().reset_index()
        fig_ram = px.bar(
            r_agg, x="ram_bucket", y="price_disp",
            title=f"Average Price by Minimum RAM ({currency})",
            labels={"ram_bucket": "Minimum RAM", "price_disp": f"Mean Price ({currency})"},
            color_discrete_sequence=["#6366f1"],
        )
        fig_ram.update_layout(height=360)
        st.plotly_chart(fig_ram, use_container_width=True)

    corr_img = ASSETS_DIR / "eda_correlation_heatmap.png"
    if corr_img.exists():
        st.markdown("#### Feature Correlation Heatmap")
        st.image(str(corr_img), use_container_width=True)

    with st.expander("Preview Cleaned Dataset (`data/pc_games_dataset.csv`) & Download"):
        preview_cols = [
            "title", "release_year", "primary_genre", "platforms", "min_ram_gb",
            "num_languages", "publisher", "review_sentiment", "metacritic_score",
            "price_idr", "price_usd",
        ]
        st.dataframe(eda_df[preview_cols].head(50), hide_index=True, use_container_width=True)
        st.download_button(
            "Download Filtered Dataset (CSV)",
            data=eda_df[preview_cols].to_csv(index=False).encode("utf-8"),
            file_name="filtered_pc_games.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 4: Model Performance & About
# ===========================================================================
with tab_model:
    st.subheader("Machine Learning Model Benchmark & Methodology")
    m1, m2, m3, m4 = st.columns(4)
    render_kpi(m1, "Winning Model", meta["best_model_name"], "Selected on held-out test R²", "#2563eb")
    render_kpi(m2, "Test Set R²", f"{bm['R2']:.4f}", f"5-Fold CV: {meta['cv_r2_mean']:.4f} ± {meta['cv_r2_std']:.4f}", "#0d9488")
    render_kpi(m3, "Mean Absolute Error", f"${bm['MAE']:.2f}", f"Median AE: ${bm['MedAE']:.2f}", "#6366f1")
    render_kpi(m4, "Within ±$2.50", f"{bm['Within_2_50_Pct']:.1f}%", f"Within ±$5.00: {bm['Within_5_00_Pct']:.1f}%", "#10b981")

    st.markdown("#### Model Comparison Table (80/20 Stratified Train/Test Split)")
    comp_df = pd.DataFrame(meta["model_comparison"]).sort_values("R2", ascending=False)
    comp_df = comp_df.rename(columns={
        "R2": "R² Score",
        "MAE": "MAE ($)",
        "RMSE": "RMSE ($)",
        "MedAE": "Median AE ($)",
        "Within_2_50_Pct": "Within ±$2.50 (%)",
        "Within_5_00_Pct": "Within ±$5.00 (%)",
    })
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        avp_img = ASSETS_DIR / "actual_vs_predicted.png"
        if avp_img.exists():
            st.image(str(avp_img), caption="Actual vs Predicted Prices & Residual Error Distribution", use_container_width=True)
    with col_p2:
        fi_img = ASSETS_DIR / "feature_importance.png"
        if fi_img.exists():
            st.image(str(fi_img), caption="Top 15 Most Influential Features (Permutation Importance)", use_container_width=True)

    if meta.get("famous_samples"):
        st.markdown("#### Validation Check on Well-Known PC Games")
        fs_df = pd.DataFrame(meta["famous_samples"]).rename(columns={
            "title": "Game Title",
            "year": "Year",
            "genre": "Genre",
            "actual_usd": "Actual Price ($)",
            "predicted_usd": "Predicted Price ($)",
            "diff_usd": "Error: Actual − Pred ($)",
        })
        st.dataframe(fs_df, hide_index=True, use_container_width=True)

    st.markdown("#### Methodology & Submission Compliance")
    st.markdown(
        """
        - **Problem Statement:** Help PC gamers decide if a game's store price is fair before buying by predicting expected market value from observable game attributes.
        - **Data Source:** Public Steam Store PC Games dataset cleaned and deduplicated to **47,198 paid PC games** across 1995–2022 (free games, demos, non-game software utilities, and extreme anomalies removed).
        - **Zero Data Leakage:** Store discounts (`discount_rate`, `discounted_price`) are excluded from features. `TargetEncoder` for publisher encoding is fit strictly inside the scikit-learn `Pipeline` with internal 5-fold cross-validation (`smooth=15.0`).
        - **Technologies Used:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit (developed using **Google Antigravity**).
        - **Regional Pricing Note:** Raw prices in the source dataset are Steam Indonesia Rupiah (`Rp`) converted at a fixed 2022 rate of `1 USD = 14,500 IDR` (INR display uses `1 USD = 84 INR`).
        """
    )
