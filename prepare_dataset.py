"""
prepare_dataset.py
------------------
Cleans and engineers features from the raw public Steam Store PC games CSV
(raw_steam_games.csv) into a compact, GitHub-friendly, ML-ready dataset:
data/pc_games_dataset.csv

Notes on pricing:
- Source prices (`original_price`) are in Indonesian Rupiah (Steam Indonesia, ~2022).
- Converted to USD equivalent using a fixed reference rate: 1 USD = 14,500 IDR.
- Non-game software, free games, demos, DLC-like anomalies, and duplicate AppIDs
  are removed for accurate PC game price modeling.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "raw_steam_games.csv"
OUT_PATH = BASE_DIR / "data" / "pc_games_dataset.csv"

IDR_PER_USD = 14500.0

NON_GAME_GENRES = {
    "Utilities",
    "Design & Illustration",
    "Animation & Modeling",
    "Video Production",
    "Audio Production",
    "Web Publishing",
    "Photo Editing",
    "Accounting",
    "Education",
    "Software Training",
    "Game Development",
}

TARGET_GENRES = [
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

TARGET_TAGS = [
    ("singleplayer", "singleplayer"),
    ("multiplayer", "multiplayer"),
    ("coop", "co-op"),
    ("open_world", "open world"),
    ("story_rich", "story rich"),
    ("3d", "3d"),
    ("2d", "2d"),
    ("fps", "fps"),
    ("horror", "horror"),
    ("anime", "anime"),
    ("pixel_graphics", "pixel graphics"),
    ("survival", "survival"),
    ("sandbox", "sandbox"),
    ("souls_like", "souls-like"),
    ("vr", "vr"),
]

SENTIMENT_MAP = {
    "Overwhelmingly Positive": 9,
    "Very Positive": 8,
    "Mostly Positive": 7,
    "Positive": 6,
    "Mixed": 5,
    "Mostly Negative": 4,
    "Negative": 3,
    "Very Negative": 2,
    "Overwhelmingly Negative": 1,
}


def parse_price_idr(val: str) -> float:
    if not isinstance(val, str):
        return np.nan
    s = val.strip()
    if not re.match(r"^Rp\s[\d\s]+$", s):
        return np.nan
    digits = re.sub(r"[^\d]", "", s)
    return float(digits) if digits else np.nan


def parse_release_year(val: str) -> float:
    if not isinstance(val, str):
        return np.nan
    m = re.search(r"\b(19\d{2}|20[0-2]\d)\b", val)
    return float(m.group(1)) if m else np.nan


def parse_ram_gb(val: str) -> float:
    if not isinstance(val, str):
        return np.nan
    s = val.lower().strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(gb|mb|kb)", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    unit = m.group(2)
    if unit == "mb":
        num /= 1024.0
    elif unit == "kb":
        num /= (1024.0 * 1024.0)
    if num <= 0 or num > 64:
        return np.nan
    # Fix common Steam typo where "4 MB" or "8 MB" was meant for very old games vs modern
    return round(num, 2)


def parse_cpu_tier(val: str) -> int:
    if not isinstance(val, str) or val.strip() in ("", "<br>"):
        return 1
    s = val.lower()
    if any(k in s for k in ["i9", "i7", "ryzen 7", "ryzen 9", "xeon", "8 core", "8-core", "6 core", "6-core"]):
        return 3
    if any(k in s for k in ["i5", "ryzen 5", "ryzen 3", "quad core", "quad-core", "4 core", "4-core", "fx-8", "fx 8", "fx-6", "fx 6"]):
        return 2
    return 1


def parse_gpu_tier(val: str) -> int:
    if not isinstance(val, str) or val.strip() in ("", "<br>"):
        return 1
    s = val.lower()
    # Check high/mid dedicated GPUs
    if any(k in s for k in ["rtx", "gtx 1070", "gtx 1080", "gtx 1660", "gtx 970", "gtx 980", "rx 580", "rx 590", "rx 5", "rx 6", "rx 7", "vega", "radeon vii"]):
        return 3
    if any(k in s for k in ["gtx", "rx 4", "rx 560", "rx 570", "r9 ", "r7 ", "hd 78", "hd 79", "gt 1030", "nvidia", "geforce", "radeon", "directx 11", "directx 12", "4 gb", "4gb", "2 gb", "2gb", "3 gb", "3gb"]):
        if any(k in s for k in ["integrated", "intel hd", "intel uhd", "intel iris", "onboard", "shared"]):
            return 1
        return 2
    return 1


def parse_whole_reviews(val: str):
    if not isinstance(val, str):
        return np.nan, np.nan
    m = re.search(r"(\d+)%\s+of\s+the\s+([\d,]+)\s+user\s+reviews", val)
    if not m:
        return np.nan, np.nan
    pct = float(m.group(1))
    cnt = float(m.group(2).replace(",", ""))
    return pct, cnt


def parse_overall_reviews(val: str):
    if not isinstance(val, str):
        return "Unknown", 5, np.nan
    s = val.strip()
    if s in SENTIMENT_MAP:
        return s, SENTIMENT_MAP[s], np.nan
    m = re.match(r"^(\d+)\s+user\s+reviews$", s, re.IGNORECASE)
    if m:
        return "Low Review Count", 5, float(m.group(1))
    return "Unknown", 5, np.nan


def parse_pegi(val: str) -> int:
    if not isinstance(val, str):
        return 0
    m = re.search(r"/PEGI/(\d+)\.png", val)
    return int(m.group(1)) if m else 0


def count_languages(val: str) -> int:
    if not isinstance(val, str) or not val.strip():
        return 1
    parts = [p.strip() for p in val.split(",") if p.strip()]
    return max(1, len(parts))


def is_non_game(genre_str: str) -> bool:
    if not isinstance(genre_str, str):
        return True
    genres = {g.strip() for g in genre_str.split(",")}
    if not genres:
        return True
    # Exclude if strictly software/utilities or includes core non-game categories
    return bool(genres & NON_GAME_GENRES)


def main():
    print(f"Loading raw dataset from {RAW_PATH} ...")
    df = pd.read_csv(RAW_PATH, low_memory=False)
    print(f"Raw shape: {df.shape}")

    # Extract Steam AppID & deduplicate
    df["appid"] = df["url"].astype(str).str.extract(r"/app/(\d+)").astype(float)
    df = df.dropna(subset=["appid", "title", "original_price", "genre", "release_date"])
    df["appid"] = df["appid"].astype(int)

    # Sort so rows with more metadata come first before deduplicating
    df["_meta_score"] = (
        df["metacriticts"].notna().astype(int) * 3
        + df["whole_reviews"].notna().astype(int) * 2
        + df["ram"].notna().astype(int)
        + df["tags"].notna().astype(int)
    )
    df = df.sort_values("_meta_score", ascending=False)
    df = df.drop_duplicates(subset=["appid"], keep="first")

    # Parse price & filter to paid games in realistic range
    df["price_idr"] = df["original_price"].apply(parse_price_idr)
    df = df.dropna(subset=["price_idr"])
    df["price_usd"] = (df["price_idr"] / IDR_PER_USD).round(2)
    df = df[(df["price_usd"] >= 0.50) & (df["price_usd"] <= 80.00)]

    # Exclude non-game software
    df = df[~df["genre"].apply(is_non_game)].copy()

    # Require essential columns for high quality
    df = df.dropna(subset=["ram", "overall_reviews", "language", "developer", "publisher", "tags"])
    df["release_year"] = df["release_date"].apply(parse_release_year)
    df = df.dropna(subset=["release_year"])
    df["release_year"] = df["release_year"].astype(int)
    df = df[(df["release_year"] >= 1995) & (df["release_year"] <= 2022)]

    # Parse RAM
    df["min_ram_gb"] = df["ram"].apply(parse_ram_gb)
    df = df.dropna(subset=["min_ram_gb"])
    # Remove absurdly tiny (< 0.25 GB) only if release_year >= 2010 (likely typo)
    df = df[~((df["release_year"] >= 2010) & (df["min_ram_gb"] < 0.25))]

    # Deduplicate by lowercase title keeping highest metadata row
    df["_title_norm"] = df["title"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates(subset=["_title_norm"], keep="first")

    print(f"After cleaning & deduplication: {len(df)} paid PC games")

    # Platforms
    plat_str = df["platforms"].fillna("Windows").astype(str)
    df["platform_windows"] = plat_str.str.contains("Windows", case=False).astype(int)
    df["platform_mac"] = plat_str.str.contains("Mac", case=False).astype(int)
    df["platform_linux"] = plat_str.str.contains("Linux", case=False).astype(int)
    df["platform_vr"] = plat_str.str.contains("VR Supported", case=False).astype(int)
    df["num_platforms"] = (
        df["platform_windows"] + df["platform_mac"] + df["platform_linux"] + df["platform_vr"]
    ).clip(lower=1)
    df["platforms"] = plat_str.apply(lambda x: ", ".join([p.strip() for p in x.split(",") if p.strip()]))

    # Genres
    df["genres"] = df["genre"].apply(lambda x: ", ".join([g.strip() for g in str(x).split(",") if g.strip()]))
    df["primary_genre"] = df["genres"].apply(lambda x: x.split(",")[0].strip())
    genre_lower = df["genres"].str.lower()
    for col_suffix, label in TARGET_GENRES:
        df[f"genre_{col_suffix}"] = genre_lower.apply(
            lambda s, lbl=label.lower(): int(lbl in [g.strip() for g in s.split(",")])
        )
    df["num_genres"] = df["genres"].apply(lambda x: len([g for g in x.split(",") if g.strip()]))

    # Tags
    tags_clean = df["tags"].fillna("").astype(str).str.lower()
    df["num_tags"] = tags_clean.apply(lambda x: len([t for t in x.split(",") if t.strip()]))
    for col_suffix, keyword in TARGET_TAGS:
        df[f"tag_{col_suffix}"] = tags_clean.apply(
            lambda s, kw=keyword: int(kw in [t.strip() for t in s.split(",")])
        )

    # Hardware tiers
    df["cpu_tier"] = df["processor"].apply(parse_cpu_tier)
    df["gpu_tier"] = df["graphic_card"].apply(parse_gpu_tier)

    # Languages
    df["num_languages"] = df["language"].apply(count_languages)

    # Developer / Publisher features (NO target leakage — counts only)
    df["developer"] = df["developer"].astype(str).str.strip()
    df["publisher"] = df["publisher"].astype(str).str.strip()
    df["is_self_published"] = (df["developer"].str.lower() == df["publisher"].str.lower()).astype(int)
    pub_counts = df["publisher"].str.lower().value_counts()
    df["publisher_catalog_count"] = df["publisher"].str.lower().map(pub_counts).astype(int)

    # Reviews
    parsed_overall = df["overall_reviews"].apply(parse_overall_reviews)
    df["review_sentiment"] = [x[0] for x in parsed_overall]
    df["review_score_ordinal"] = [x[1] for x in parsed_overall]
    fallback_counts = [x[2] for x in parsed_overall]

    parsed_whole = df["whole_reviews"].apply(parse_whole_reviews)
    df["positive_pct"] = [x[0] for x in parsed_whole]
    exact_counts = [x[1] for x in parsed_whole]
    df["review_count"] = [
        e if not np.isnan(e) else f for e, f in zip(exact_counts, fallback_counts)
    ]

    # PEGI & Metacritic
    df["pegi_rating"] = df["rating"].apply(parse_pegi)
    df["metacritic_score"] = pd.to_numeric(df["metacriticts"], errors="coerce")

    # Save concise, high-value subset: keep ALL well-known/major/reviewed/metacritic games
    # and all paid games with complete data (check size — 40k rows x 45 cols ~ 6 MB!)
    keep_cols = [
        "appid",
        "title",
        "release_year",
        "primary_genre",
        "genres",
        "num_genres",
        "platforms",
        "num_platforms",
        "platform_windows",
        "platform_mac",
        "platform_linux",
        "platform_vr",
        "min_ram_gb",
        "cpu_tier",
        "gpu_tier",
        "num_languages",
        "num_tags",
        "developer",
        "publisher",
        "is_self_published",
        "publisher_catalog_count",
        "review_sentiment",
        "review_score_ordinal",
        "positive_pct",
        "review_count",
        "pegi_rating",
        "metacritic_score",
    ] + [f"genre_{c}" for c, _ in TARGET_GENRES] + [f"tag_{c}" for c, _ in TARGET_TAGS] + [
        "price_idr",
        "price_usd",
    ]

    clean_df = df[keep_cols].copy()
    # Sort by review_count / metacritic presence descending for nice preview in Excel/app
    clean_df = clean_df.sort_values(
        by=["metacritic_score", "review_count", "release_year"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    # Save full cleaned dataset (or sample if > 15 MB)
    clean_df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved cleaned dataset to {OUT_PATH}")
    print(f"Rows: {len(clean_df):,}, Columns: {clean_df.shape[1]}, File size: {size_mb:.2f} MB")
    print("\nPrice (USD eq.) summary:")
    print(clean_df["price_usd"].describe().round(2))
    print("\nTop 10 games in dataset:")
    print(clean_df[["title", "release_year", "primary_genre", "min_ram_gb", "metacritic_score", "price_idr", "price_usd"]].head(10).to_string())


if __name__ == "__main__":
    main()
