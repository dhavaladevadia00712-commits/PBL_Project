"""
train_model.py
--------------
Reproducible Machine Learning training, comparison, evaluation, and
visualization pipeline for the PC Game Price Prediction System.

Produces:
- models/best_price_model.joblib : Best trained scikit-learn Pipeline
- models/model_metadata.json     : Metrics, feature config, and lookup metadata
- assets/*.png                   : High-resolution EDA & evaluation charts
"""

import json
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "pc_games_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

IDR_PER_USD = 14500.0
INR_PER_USD = 84.0
RANDOM_STATE = 42

GENRE_COLS = [
    "genre_action", "genre_adventure", "genre_casual", "genre_indie",
    "genre_rpg", "genre_simulation", "genre_strategy", "genre_racing",
    "genre_sports", "genre_early_access", "genre_massively_multiplayer",
]

TAG_COLS = [
    "tag_singleplayer", "tag_multiplayer", "tag_coop", "tag_open_world",
    "tag_story_rich", "tag_3d", "tag_2d", "tag_fps", "tag_horror",
    "tag_anime", "tag_pixel_graphics", "tag_survival", "tag_sandbox",
    "tag_souls_like", "tag_vr",
]

NUMERIC_BASE_COLS = [
    "release_year", "num_genres", "num_platforms",
    "platform_windows", "platform_mac", "platform_linux", "platform_vr",
    "min_ram_gb", "cpu_tier", "gpu_tier",
    "num_languages", "num_tags",
    "is_self_published", "log_publisher_catalog",
    "review_score_ordinal", "positive_pct", "has_exact_positive_pct",
    "log_review_count", "has_review_count",
    "pegi_rating", "has_pegi",
    "metacritic_score", "has_metacritic",
]

FEATURE_NUMERIC = NUMERIC_BASE_COLS + GENRE_COLS + TAG_COLS
FEATURE_CAT_OHE = ["primary_genre", "review_sentiment"]
FEATURE_CAT_TE = ["publisher"]
ALL_FEATURES = FEATURE_NUMERIC + FEATURE_CAT_OHE + FEATURE_CAT_TE


def engineer_inference_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, row-wise feature transforms (zero target leakage)."""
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


def build_preprocessor(sparse_ohe: bool = False) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ohe_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_ohe)),
    ])
    te_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown Publisher")),
        ("te", TargetEncoder(target_type="continuous", smooth=15.0, cv=5, random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, FEATURE_NUMERIC),
            ("ohe", ohe_pipe, FEATURE_CAT_OHE),
            ("pub", te_pipe, FEATURE_CAT_TE),
        ],
        remainder="drop",
    )


def generate_eda_charts(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10})

    # 1. Price Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(df["price_usd"], bins=40, color="#2563EB", edgecolor="white", ax=axes[0])
    axes[0].axvline(df["price_usd"].median(), color="#DC2626", linestyle="--", lw=1.8,
                    label=f"Median: ${df['price_usd'].median():.2f}")
    axes[0].axvline(df["price_usd"].mean(), color="#D97706", linestyle="-.", lw=1.8,
                    label=f"Mean: ${df['price_usd'].mean():.2f}")
    axes[0].set_title("PC Game Price Distribution (USD eq.)", fontweight="bold")
    axes[0].set_xlabel("Price (USD equivalent)")
    axes[0].set_ylabel("Number of Games")
    axes[0].legend()

    sns.histplot(np.log1p(df["price_usd"]), bins=35, color="#0D9488", edgecolor="white", kde=True, ax=axes[1])
    axes[1].set_title("Log-Transformed Price Distribution: log(1 + Price)", fontweight="bold")
    axes[1].set_xlabel("log(1 + Price USD eq.)")
    axes[1].set_ylabel("Number of Games")
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "eda_price_distribution.png")
    plt.close(fig)

    # 2. Top Primary Genres Average & Median Price
    top_genres = df["primary_genre"].value_counts().head(10).index
    g_stats = (
        df[df["primary_genre"].isin(top_genres)]
        .groupby("primary_genre")["price_usd"]
        .agg(["mean", "median", "count"])
        .sort_values("mean", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y = np.arange(len(g_stats))
    bar_h = 0.38
    ax.barh(y + bar_h / 2, g_stats["mean"], height=bar_h, color="#2563EB", label="Mean Price")
    ax.barh(y - bar_h / 2, g_stats["median"], height=bar_h, color="#10B981", label="Median Price")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{idx} (n={int(c):,})" for idx, c in zip(g_stats.index, g_stats["count"])])
    ax.set_xlabel("Price (USD equivalent)")
    ax.set_title("Average vs Median PC Game Price by Primary Genre (Top 10)", fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(ASSETS_DIR / "eda_genre_avg_price.png")
    plt.close(fig)

    # 3. Price Trends by Release Year & Min RAM
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    yr_df = df[df["release_year"] >= 2005].groupby("release_year")["price_usd"].agg(["mean", "median", "count"])
    axes[0].plot(yr_df.index, yr_df["mean"], marker="o", color="#2563EB", lw=2, label="Mean Price")
    axes[0].plot(yr_df.index, yr_df["median"], marker="s", color="#10B981", lw=2, label="Median Price")
    axes[0].set_title("Price Trend by Release Year (2005–2022)", fontweight="bold")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Price (USD eq.)")
    axes[0].legend()

    ram_bins = [0, 1.5, 2.5, 4.5, 6.5, 8.5, 16.5, 65]
    ram_labels = ["≤1 GB", "2 GB", "4 GB", "6 GB", "8 GB", "12–16 GB", ">16 GB"]
    temp = df.copy()
    temp["ram_bucket"] = pd.cut(temp["min_ram_gb"], bins=ram_bins, labels=ram_labels)
    r_stats = temp.groupby("ram_bucket", observed=True)["price_usd"].mean()
    bars = axes[1].bar(r_stats.index.astype(str), r_stats.values, color="#6366F1", edgecolor="white")
    for b, val in zip(bars, r_stats.values):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.3, f"${val:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("Average Price by Minimum RAM Requirement", fontweight="bold")
    axes[1].set_xlabel("Minimum RAM")
    axes[1].set_ylabel("Mean Price (USD eq.)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "eda_year_ram_trends.png")
    plt.close(fig)

    # 4. Correlation Heatmap
    corr_cols = [
        "price_usd", "min_ram_gb", "gpu_tier", "cpu_tier", "num_languages",
        "num_tags", "release_year", "pegi_rating", "metacritic_score",
        "review_score_ordinal", "log_review_count", "is_self_published",
        "tag_singleplayer", "tag_multiplayer", "tag_open_world",
    ]
    labels = [
        "Price (USD)", "Min RAM (GB)", "GPU Tier", "CPU Tier", "Languages",
        "Num Tags", "Release Year", "PEGI Rating", "Metacritic",
        "Review Score", "Log Reviews", "Self-Published",
        "Singleplayer", "Multiplayer", "Open World",
    ]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7.6))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-0.5, vmax=0.7, xticklabels=labels, yticklabels=labels,
        linewidths=0.4, cbar_kws={"shrink": 0.8}, ax=ax, annot_kws={"size": 7.5},
    )
    ax.set_title("Feature Correlation Matrix (PC Game Price Prediction)", fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.savefig(ASSETS_DIR / "eda_correlation_heatmap.png")
    plt.close(fig)


def generate_eval_charts(results_df: pd.DataFrame, y_test: np.ndarray, y_pred: np.ndarray,
                         best_name: str, importance_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10})

    # 1. Model Comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    plot_df = results_df.sort_values("R2", ascending=True)
    colors = ["#2563EB" if m == best_name else "#94A3B8" for m in plot_df["Model"]]

    axes[0].barh(plot_df["Model"], plot_df["R2"], color=colors)
    axes[0].set_title("R² Score (Higher is Better)", fontweight="bold")
    axes[0].set_xlim(0, max(0.75, plot_df["R2"].max() * 1.18))
    for i, v in enumerate(plot_df["R2"]):
        axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")

    axes[1].barh(plot_df["Model"], plot_df["MAE"], color=colors)
    axes[1].set_title("MAE in USD (Lower is Better)", fontweight="bold")
    axes[1].set_xlim(0, plot_df["MAE"].max() * 1.22)
    for i, v in enumerate(plot_df["MAE"]):
        axes[1].text(v + 0.04, i, f"${v:.2f}", va="center", fontsize=8.5, fontweight="bold")

    axes[2].barh(plot_df["Model"], plot_df["RMSE"], color=colors)
    axes[2].set_title("RMSE in USD (Lower is Better)", fontweight="bold")
    axes[2].set_xlim(0, plot_df["RMSE"].max() * 1.22)
    for i, v in enumerate(plot_df["RMSE"]):
        axes[2].text(v + 0.06, i, f"${v:.2f}", va="center", fontsize=8.5, fontweight="bold")

    plt.suptitle("Regression Model Benchmark Comparison (Held-Out Test Set)", fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "model_comparison.png")
    plt.close(fig)

    # 2. Actual vs Predicted + Residuals
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axes[0].scatter(y_test, y_pred, alpha=0.22, s=12, color="#2563EB", edgecolors="none")
    max_val = min(65, max(y_test.max(), y_pred.max()))
    axes[0].plot([0, max_val], [0, max_val], color="#DC2626", linestyle="--", lw=1.8, label="Perfect Prediction")
    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)
    axes[0].set_xlabel("Actual Price (USD eq.)")
    axes[0].set_ylabel("Predicted Price (USD eq.)")
    axes[0].set_title(f"Actual vs Predicted — {best_name}", fontweight="bold")
    axes[0].legend()

    sns.histplot(np.clip(residuals, -15, 15), bins=45, kde=True, color="#7C3AED", edgecolor="white", ax=axes[1])
    axes[1].axvline(0, color="#DC2626", linestyle="--", lw=1.6)
    axes[1].set_xlabel("Residual: Actual − Predicted (clipped to ±$15)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Prediction Error (Residual) Distribution", fontweight="bold")
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "actual_vs_predicted.png")
    plt.close(fig)

    # 3. Top Feature Importances
    top_imp = importance_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.barh(top_imp["feature"], top_imp["importance"], color="#0D9488", edgecolor="white")
    ax.set_xlabel("Permutation Importance (Decrease in R² when shuffled)")
    ax.set_title(f"Top 15 Most Influential Features — {best_name}", fontweight="bold")
    for i, v in enumerate(top_imp["importance"]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    fig.savefig(ASSETS_DIR / "feature_importance.png")
    plt.close(fig)


def main():
    print(f"Loading cleaned dataset: {DATA_PATH}")
    raw_df = pd.read_csv(DATA_PATH)
    df = engineer_inference_features(raw_df)
    print(f"Loaded {len(df):,} games with {df.shape[1]} columns.")

    print("Generating EDA charts...")
    generate_eda_charts(df)

    # Stratified split on price quantile bins for representative evaluation
    price_bins = pd.qcut(df["price_usd"], q=10, labels=False, duplicates="drop")
    X = df[ALL_FEATURES].copy()
    y = df["price_usd"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=price_bins
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    models = {
        "Linear Regression": Pipeline([
            ("prep", build_preprocessor(sparse_ohe=False)),
            ("model", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("prep", build_preprocessor(sparse_ohe=False)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", build_preprocessor(sparse_ohe=False)),
            ("model", DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor(sparse_ohe=False)),
            ("model", RandomForestRegressor(
                n_estimators=120, max_depth=18, min_samples_leaf=4,
                random_state=RANDOM_STATE, n_jobs=-1
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", build_preprocessor(sparse_ohe=False)),
            ("model", HistGradientBoostingRegressor(
                max_iter=350, learning_rate=0.06, max_depth=8,
                min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE
            )),
        ]),
        "HistGB (Log-Target)": Pipeline([
            ("prep", build_preprocessor(sparse_ohe=False)),
            ("model", TransformedTargetRegressor(
                regressor=HistGradientBoostingRegressor(
                    max_iter=400, learning_rate=0.06, max_depth=8,
                    min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE
                ),
                func=np.log1p,
                inverse_func=np.expm1,
            )),
        ]),
    }

    results = []
    fitted = {}
    best_name = None
    best_score = -np.inf
    best_preds = None

    print("\nTraining & evaluating models:")
    print("-" * 78)
    print(f"{'Model':<24} {'R²':>8} {'MAE ($)':>9} {'RMSE ($)':>10} {'MedAE ($)':>10} {'±$2.50':>9}")
    print("-" * 78)

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.50, 80.00)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        med_ae = median_absolute_error(y_test, preds)
        within_250 = float(np.mean(np.abs(y_test - preds) <= 2.50) * 100.0)
        within_500 = float(np.mean(np.abs(y_test - preds) <= 5.00) * 100.0)

        results.append({
            "Model": name,
            "R2": round(float(r2), 4),
            "MAE": round(float(mae), 3),
            "RMSE": round(float(rmse), 3),
            "MedAE": round(float(med_ae), 3),
            "Within_2_50_Pct": round(within_250, 2),
            "Within_5_00_Pct": round(within_500, 2),
        })
        fitted[name] = pipe
        print(f"{name:<24} {r2:>8.4f} {mae:>9.3f} {rmse:>10.3f} {med_ae:>10.3f} {within_250:>8.1f}%")

        # Select best by R² (tie-break: lower RMSE)
        if r2 > best_score:
            best_score = r2
            best_name = name
            best_preds = preds

    print("-" * 78)
    print(f"Best Model: {best_name} (Test R² = {best_score:.4f})")

    best_pipe = fitted[best_name]
    results_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)

    # 5-fold CV on full dataset for best model architecture
    print("\nRunning 5-fold cross-validation on winning model...")
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(models[best_name], X, y, cv=kf, scoring="r2", n_jobs=-1)
    print(f"5-Fold CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Permutation importance on a 4,000-row subset of test set for speed & accuracy
    print("Computing permutation feature importance...")
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(4000, len(X_test)), replace=False)
    perm = permutation_importance(
        best_pipe, X_test.iloc[idx], y_test[idx],
        n_repeats=5, random_state=RANDOM_STATE, scoring="r2", n_jobs=-1
    )
    importance_df = pd.DataFrame({
        "feature": ALL_FEATURES,
        "importance": perm.importances_mean,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    # Generate evaluation charts
    generate_eval_charts(results_df, y_test, best_preds, best_name, importance_df)

    # Save best model pipeline
    model_path = MODEL_DIR / "best_price_model.joblib"
    joblib.dump(best_pipe, model_path, compress=3)
    print(f"Saved model to {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")

    # Top publishers list (for UI dropdown)
    top_publishers = raw_df["publisher"].value_counts().head(150).index.tolist()
    pub_counts_map = raw_df["publisher"].value_counts().to_dict()

    # Check sample famous games predictions
    famous_titles = [
        "ELDEN RING", "God of War", "Red Dead Redemption 2", "Cyberpunk 2077",
        "Disco Elysium - The Final Cut", "Stardew Valley", "Hollow Knight", "Hades",
        "Portal 2", "Half-Life 2",
    ]
    famous_rows = df[df["title"].isin(famous_titles)].copy()
    famous_samples = []
    if not famous_rows.empty:
        famous_rows["predicted_usd"] = np.clip(best_pipe.predict(famous_rows[ALL_FEATURES]), 0.50, 80.00)
        for _, r in famous_rows.iterrows():
            famous_samples.append({
                "title": r["title"],
                "year": int(r["release_year"]),
                "genre": r["primary_genre"],
                "actual_usd": round(float(r["price_usd"]), 2),
                "predicted_usd": round(float(r["predicted_usd"]), 2),
                "diff_usd": round(float(r["price_usd"] - r["predicted_usd"]), 2),
            })

    metadata = {
        "best_model_name": best_name,
        "dataset_rows": int(len(df)),
        "dataset_cols": int(raw_df.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "price_min_usd": round(float(df["price_usd"].min()), 2),
        "price_max_usd": round(float(df["price_usd"].max()), 2),
        "price_mean_usd": round(float(df["price_usd"].mean()), 2),
        "price_median_usd": round(float(df["price_usd"].median()), 2),
        "idr_per_usd": IDR_PER_USD,
        "inr_per_usd": INR_PER_USD,
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std": round(float(cv_scores.std()), 4),
        "best_metrics": results_df[results_df["Model"] == best_name].iloc[0].to_dict(),
        "model_comparison": results,
        "top_features": importance_df.head(15).to_dict(orient="records"),
        "feature_numeric": FEATURE_NUMERIC,
        "feature_cat_ohe": FEATURE_CAT_OHE,
        "feature_cat_te": FEATURE_CAT_TE,
        "all_features": ALL_FEATURES,
        "genre_cols": GENRE_COLS,
        "tag_cols": TAG_COLS,
        "primary_genres": sorted(raw_df["primary_genre"].dropna().unique().tolist()),
        "review_sentiments": [
            "Overwhelmingly Positive", "Very Positive", "Mostly Positive", "Positive",
            "Mixed", "Mostly Negative", "Negative", "Very Negative",
            "Overwhelmingly Negative", "Low Review Count",
        ],
        "top_publishers": top_publishers,
        "publisher_catalog_counts": {k: int(v) for k, v in list(pub_counts_map.items())[:500]},
        "famous_samples": famous_samples,
    }
    meta_path = MODEL_DIR / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata to {meta_path}")
    print("\nTop 10 Features:")
    print(importance_df.head(10).to_string(index=False))
    print("\nFamous Games Check:")
    print(pd.DataFrame(famous_samples).to_string(index=False))


if __name__ == "__main__":
    main()
