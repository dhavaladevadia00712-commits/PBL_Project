"""
generate_report.py
------------------
Builds a publication-quality PDF Project Report (Project_Report.pdf) following
the AI Project Submission Guidelines:
  - Cover Page (Student Name, Roll No., College, Course, Submission Date)
  - Project Overview, Problem Statement, Objectives & Scope
  - Dataset Description & Preprocessing Pipeline (47,198 Steam PC Games)
  - Exploratory Data Analysis (EDA) Charts
  - ML Methodology, Zero-Leakage Pipeline & Model Benchmark Comparison
  - Feature Importance, Actual vs Predicted & Famous Games Validation
  - Working Application UI Screenshots (Streamlit)
  - How to Run, Submission Checklist & GitHub Instructions
  - Conclusion & Future Scope

Update the AUTHOR CONFIG constants below with your personal details, then run:
    python generate_report.py
"""

import json
from pathlib import Path
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# AUTHOR CONFIG — Replace placeholders with your actual details & re-run!
# ---------------------------------------------------------------------------
STUDENT_NAME = "[Student Name]"
ROLL_NUMBER = "[Roll Number / Student ID]"
COLLEGE_NAME = "[College / University Name]"
DEPARTMENT_NAME = "Department of Artificial Intelligence & Machine Learning"
SUBMITTED_TO = "[Faculty / Evaluator Name]"
SUBMISSION_DATE = "December 2026"

# ---------------------------------------------------------------------------
# Paths & Palette
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
META_PATH = BASE_DIR / "models" / "model_metadata.json"
ASSETS_DIR = BASE_DIR / "assets"
OUT_PDF = BASE_DIR / "Project_Report.pdf"

PRIMARY = colors.HexColor("#1E3A8A")     # Deep Navy Blue
ACCENT = colors.HexColor("#0D9488")      # Teal
SLATE = colors.HexColor("#0F172A")       # Dark Slate
MUTED = colors.HexColor("#475569")       # Muted Gray
LIGHT_BG = colors.HexColor("#F1F5F9")    # Soft Table Stripe
CARD_BG = colors.HexColor("#EFF6FF")     # Soft Blue Highlight
BORDER = colors.HexColor("#CBD5E1")      # Subtle Border

PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 1.2 * inch


def fit_image(path: Path, max_w: float, max_h: float) -> Image | None:
    """Load an image preserving aspect ratio within (max_w, max_h)."""
    if not path.exists():
        return None
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    img = Image(str(path), width=iw * ratio, height=ih * ratio)
    img.hAlign = "CENTER"
    return img


def make_header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        # Header line
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(0.6 * inch, PAGE_H - 0.55 * inch, PAGE_W - 0.6 * inch, PAGE_H - 0.55 * inch)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.setFillColor(PRIMARY)
        canvas.drawString(0.6 * inch, PAGE_H - 0.45 * inch, "PC Game Price Prediction System — AIML Project Report")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(PAGE_W - 0.6 * inch, PAGE_H - 0.45 * inch, "Google Antigravity Submission")

        # Footer
        canvas.line(0.6 * inch, 0.55 * inch, PAGE_W - 0.6 * inch, 0.55 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.6 * inch, 0.37 * inch, f"Prepared by: {STUDENT_NAME}  |  {ROLL_NUMBER}")
        canvas.drawRightString(PAGE_W - 0.6 * inch, 0.37 * inch, f"Page {doc.page}")
    else:
        # Cover accent bar
        canvas.setFillColor(PRIMARY)
        canvas.rect(0, PAGE_H - 0.35 * inch, PAGE_W, 0.35 * inch, fill=1, stroke=0)
        canvas.setFillColor(ACCENT)
        canvas.rect(0, 0, PAGE_W, 0.22 * inch, fill=1, stroke=0)
    canvas.restoreState()


def build_styles():
    styles = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=10.5, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=10,
            letterSpacing=1.2,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
            fontSize=28, leading=34, textColor=SLATE, alignment=TA_CENTER, spaceAfter=12,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub", parent=styles["Normal"], fontName="Helvetica",
            fontSize=13, leading=18, textColor=MUTED, alignment=TA_CENTER, spaceAfter=24,
        ),
        "h1": ParagraphStyle(
            "H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
            fontSize=15, leading=19, textColor=PRIMARY, spaceBefore=12, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
            fontSize=11.5, leading=15, textColor=SLATE, spaceBefore=9, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body", parent=styles["Normal"], fontName="Helvetica",
            fontSize=9.6, leading=13.6, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=styles["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13.2, textColor=SLATE, leftIndent=14, bulletIndent=4, spaceAfter=3.5,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=styles["Normal"], fontName="Helvetica-Oblique",
            fontSize=8.5, leading=11, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8,
        ),
        "table_hdr": ParagraphStyle(
            "TableHdr", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=8.6, leading=10.5, textColor=colors.white, alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "TableCell", parent=styles["Normal"], fontName="Helvetica",
            fontSize=8.4, leading=10.5, textColor=SLATE, alignment=TA_CENTER,
        ),
        "table_cell_l": ParagraphStyle(
            "TableCellL", parent=styles["Normal"], fontName="Helvetica",
            fontSize=8.4, leading=10.5, textColor=SLATE, alignment=TA_LEFT,
        ),
        "note": ParagraphStyle(
            "Note", parent=styles["Normal"], fontName="Helvetica",
            fontSize=8.9, leading=12.4, textColor=PRIMARY, spaceAfter=4,
        ),
        "code": ParagraphStyle(
            "Code", parent=styles["Normal"], fontName="Courier",
            fontSize=8.3, leading=11.5, textColor=SLATE, backColor=LIGHT_BG,
            borderPadding=6, spaceAfter=6,
        ),
    }


def styled_table(rows, col_widths, header_bg=PRIMARY):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def callout_box(text: str, s: dict):
    tbl = Table([[Paragraph(text, s["note"])]], colWidths=[CONTENT_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CARD_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, PRIMARY),
        ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    return tbl


def main():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    bm = meta["best_metrics"]
    s = build_styles()

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.70 * inch,
        title="PC Game Price Prediction System — AIML Project Report",
        author=STUDENT_NAME,
    )

    story = []

    # ------------------------------------------------------------------
    # PAGE 1: COVER PAGE
    # ------------------------------------------------------------------
    story.append(Spacer(1, 1.05 * inch))
    story.append(Paragraph("ARTIFICIAL INTELLIGENCE &amp; MACHINE LEARNING PROJECT REPORT", s["kicker"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("PC Game Price Prediction<br/>&amp; Smart Buying Advisor", s["cover_title"]))
    story.append(Paragraph(
        "A Machine Learning Web Application Using Real Steam Store Data<br/>"
        "to Estimate Fair Market Prices and Guide Smart Purchase Decisions",
        s["cover_sub"],
    ))
    story.append(HRFlowable(width="55%", thickness=1.8, color=ACCENT, spaceAfter=28))

    # Highlight KPI Strip on Cover
    cover_kpis = [
        [
            Paragraph(f"<b><font size='15' color='#1E3A8A'>{meta['dataset_rows']:,}</font></b><br/><font size='8' color='#475569'>Real Steam PC Games</font>", s["table_cell"]),
            Paragraph(f"<b><font size='15' color='#0D9488'>{len(meta['all_features'])}</font></b><br/><font size='8' color='#475569'>Engineered Features</font>", s["table_cell"]),
            Paragraph(f"<b><font size='15' color='#1E3A8A'>{bm['R2']:.4f}</font></b><br/><font size='8' color='#475569'>Test Set R² Score</font>", s["table_cell"]),
            Paragraph(f"<b><font size='15' color='#0D9488'>${bm['MAE']:.2f}</font></b><br/><font size='8' color='#475569'>Mean Absolute Error</font>", s["table_cell"]),
        ]
    ]
    kt = Table(cover_kpis, colWidths=[CONTENT_W / 4] * 4)
    kt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(kt)
    story.append(Spacer(1, 0.85 * inch))

    # Author Metadata Table
    meta_rows = [
        [Paragraph("<b>Student Name</b>", s["table_cell_l"]), Paragraph(STUDENT_NAME, s["table_cell_l"])],
        [Paragraph("<b>Roll No. / Student ID</b>", s["table_cell_l"]), Paragraph(ROLL_NUMBER, s["table_cell_l"])],
        [Paragraph("<b>College / University</b>", s["table_cell_l"]), Paragraph(COLLEGE_NAME, s["table_cell_l"])],
        [Paragraph("<b>Department</b>", s["table_cell_l"]), Paragraph(DEPARTMENT_NAME, s["table_cell_l"])],
        [Paragraph("<b>Submitted To</b>", s["table_cell_l"]), Paragraph(SUBMITTED_TO, s["table_cell_l"])],
        [Paragraph("<b>Development Approach</b>", s["table_cell_l"]), Paragraph("Approach 2: Google Antigravity (AI-Assisted Development)", s["table_cell_l"])],
        [Paragraph("<b>Submission Date</b>", s["table_cell_l"]), Paragraph(SUBMISSION_DATE, s["table_cell_l"])],
    ]
    mt = Table(meta_rows, colWidths=[CONTENT_W * 0.36, CONTENT_W * 0.64])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), CARD_BG),
        ("BACKGROUND", (1, 0), (1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.55, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(mt)
    story.append(Spacer(1, 0.75 * inch))
    story.append(Paragraph(
        "<b>Core Tech Stack:</b> Python &nbsp;•&nbsp; Pandas &nbsp;•&nbsp; NumPy &nbsp;•&nbsp; "
        "Scikit-learn &nbsp;•&nbsp; Matplotlib &nbsp;•&nbsp; Seaborn &nbsp;•&nbsp; Plotly &nbsp;•&nbsp; Streamlit",
        ParagraphStyle("Stack", parent=s["caption"], fontSize=9.2, textColor=PRIMARY, fontName="Helvetica-Bold"),
    ))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 2: EXECUTIVE SUMMARY, OVERVIEW & DATASET
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Project Overview", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "Digital PC game storefronts feature tens of thousands of titles priced anywhere from under $1 "
        "to over $70, making it difficult for everyday buyers to judge whether a game's current price is "
        "genuinely fair or inflated. The <b>PC Game Price Prediction &amp; Smart Buying Advisor</b> "
        "applies supervised Machine Learning (regression) to real Steam Store data to estimate a game's "
        "fair market value based on observable attributes — including genres, gameplay tags, hardware "
        "requirements, publisher scale, platform support, review sentiment, and critic scores.",
        s["body"],
    ))
    story.append(Paragraph("1.1 Key Objectives", s["h2"]))
    for b in [
        "Predict the fair market price of any PC game using a leak-free, cross-validated regression pipeline.",
        "Evaluate a user's store-listed price and issue an actionable buying verdict: <i>Strong Buy</i>, <i>Fair Price</i>, <i>Slightly High</i>, or <i>Overpriced — Wait for Sale</i>.",
        "Recommend a target sale price (35% discount) and surface similar real Steam games for comparison.",
        "Provide an interactive lookup tool for real Steam titles and live exploratory data analysis (EDA) charts.",
        "Support multi-currency display (USD eq., INR Rs., and original IDR Rp) inside a clean Streamlit web UI.",
    ]:
        story.append(Paragraph(f"•  {b}", s["bullet"]))

    story.append(Paragraph("2. Dataset Description &amp; Preprocessing", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "The project uses a real-world public Steam Store PC games dataset initially containing "
        "<b>121,904 raw records</b> across 22 columns (metadata, pricing, hardware specs, reviews, tags, "
        "and ratings). A reproducible cleaning script (<code>prepare_dataset.py</code>) removes free-to-play "
        "titles, demos, non-game software utilities (e.g., Video Production, Utilities, Design Tools), "
        "missing essential fields, duplicate AppIDs/titles, and extreme outlier bundles, yielding "
        f"<b>{meta['dataset_rows']:,} unique paid PC games</b> and <b>{meta['dataset_cols']} structured columns</b> "
        "saved in <code>data/pc_games_dataset.csv</code> (10.42 MB).",
        s["body"],
    ))

    story.append(callout_box(
        "<b>Currency &amp; Regional Pricing Transparency:</b> Source prices in the raw Steam scrape are "
        "listed in Indonesian Rupiah (Steam Indonesia, ~2022). They are converted to USD equivalents at "
        f"a fixed reference rate of <b>1 USD = {meta['idr_per_usd']:,.0f} IDR</b> (so major AAA titles appear "
        "around $40–$50 USD eq.). INR display inside the app uses <b>1 USD = 84 INR</b>. Store discount columns "
        "(<code>discount_rate</code>, <code>discounted_price</code>) are strictly excluded from training features to prevent target leakage.",
        s,
    ))
    story.append(Spacer(1, 0.08 * inch))

    # Feature summary table
    feat_rows = [
        [Paragraph("Category", s["table_hdr"]), Paragraph("Engineered Features", s["table_hdr"]), Paragraph("Role", s["table_hdr"])],
        [Paragraph("Game Metadata", s["table_cell_l"]), Paragraph("release_year, num_genres, num_tags, num_languages, pegi_rating", s["table_cell_l"]), Paragraph("Numeric", s["table_cell"])],
        [Paragraph("Platforms", s["table_cell_l"]), Paragraph("platform_windows, platform_mac, platform_linux, platform_vr, num_platforms", s["table_cell_l"]), Paragraph("Binary / Count", s["table_cell"])],
        [Paragraph("Hardware Specs", s["table_cell_l"]), Paragraph("min_ram_gb, cpu_tier (1–3), gpu_tier (1–3)", s["table_cell_l"]), Paragraph("Numeric / Ordinal", s["table_cell"])],
        [Paragraph("Genres &amp; Tags", s["table_cell_l"]), Paragraph("primary_genre (OHE), 11 genre flags, 15 gameplay tag flags (e.g., open_world, 3d, vr)", s["table_cell_l"]), Paragraph("Categorical / Binary", s["table_cell"])],
        [Paragraph("Publisher Signal", s["table_cell_l"]), Paragraph("publisher (CV TargetEncoder), is_self_published, log_publisher_catalog", s["table_cell_l"]), Paragraph("Encoded / Numeric", s["table_cell"])],
        [Paragraph("Reviews &amp; Critics", s["table_cell_l"]), Paragraph("review_sentiment (OHE), review_score_ordinal, positive_pct, log_review_count, metacritic_score + missing flags", s["table_cell_l"]), Paragraph("Categorical / Numeric", s["table_cell"])],
        [Paragraph("Target Variable", s["table_cell_l"]), Paragraph("price_usd (converted from original Steam price_idr; range $0.53 – $79.31)", s["table_cell_l"]), Paragraph("Continuous Target", s["table_cell"])],
    ]
    story.append(styled_table(feat_rows, [CONTENT_W * 0.21, CONTENT_W * 0.59, CONTENT_W * 0.20]))
    story.append(Paragraph("Table 1: Summary of engineered input features and target variable (zero leakage).", s["caption"]))

    story.append(Paragraph("2.1 Price Summary Statistics", s["h2"]))
    stat_rows = [
        [Paragraph("Total Games", s["table_hdr"]), Paragraph("Min Price", s["table_hdr"]), Paragraph("Median Price", s["table_hdr"]), Paragraph("Mean Price", s["table_hdr"]), Paragraph("Max Price", s["table_hdr"])],
        [
            Paragraph(f"{meta['dataset_rows']:,}", s["table_cell"]),
            Paragraph(f"${meta['price_min_usd']:.2f}", s["table_cell"]),
            Paragraph(f"${meta['price_median_usd']:.2f}", s["table_cell"]),
            Paragraph(f"${meta['price_mean_usd']:.2f}", s["table_cell"]),
            Paragraph(f"${meta['price_max_usd']:.2f}", s["table_cell"]),
        ],
    ]
    story.append(styled_table(stat_rows, [CONTENT_W / 5] * 5, header_bg=ACCENT))
    story.append(Spacer(1, 0.08 * inch))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 3: EDA PART 1 (Price Distribution & Genre Breakdown)
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Exploratory Data Analysis (EDA)", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "Understanding pricing behavior across genres, release years, hardware tiers, and feature correlations "
        "informed both feature engineering and model selection. Figure 1 highlights the strong right-skew of "
        "Steam PC game pricing (median $3.45 vs mean $4.78), motivating quantile-stratified splitting and "
        "log-target regression experiments.",
        s["body"],
    ))
    img_pd = fit_image(ASSETS_DIR / "eda_price_distribution.png", CONTENT_W, 3.05 * inch)
    if img_pd:
        story.append(KeepTogether([
            img_pd,
            Paragraph("Figure 1: Raw price distribution (right-skewed) vs log-transformed price distribution.", s["caption"]),
        ]))
    story.append(Spacer(1, 0.22 * inch))
    img_g = fit_image(ASSETS_DIR / "eda_genre_avg_price.png", CONTENT_W * 0.96, 3.35 * inch)
    if img_g:
        story.append(KeepTogether([
            img_g,
            Paragraph("Figure 2: Average vs median PC game price across the top 10 Steam primary genres.", s["caption"]),
        ]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 4: EDA PART 2 (Year/RAM Trends & Correlation Heatmap)
    # ------------------------------------------------------------------
    story.append(Paragraph("3.1 Temporal, Hardware &amp; Correlation Insights", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "Modern games demanding 6–16 GB RAM average roughly 1.8× higher prices than legacy ≤1 GB RAM titles. "
        "Review volume (log reviews), PEGI age rating presence, multiplayer/open-world tags, and hardware tiers "
        "all exhibit positive linear correlation with price, while self-published indie titles correlate negatively.",
        s["body"],
    ))
    img_yr = fit_image(ASSETS_DIR / "eda_year_ram_trends.png", CONTENT_W, 2.85 * inch)
    if img_yr:
        story.append(KeepTogether([
            img_yr,
            Paragraph("Figure 3: Pricing trends by release year (2006–2022) and minimum RAM requirement.", s["caption"]),
        ]))
    story.append(Spacer(1, 0.14 * inch))
    img_corr = fit_image(ASSETS_DIR / "eda_correlation_heatmap.png", CONTENT_W * 0.88, 4.35 * inch)
    if img_corr:
        story.append(KeepTogether([
            img_corr,
            Paragraph("Figure 4: Pearson correlation heatmap across key numeric attributes and PC game price.", s["caption"]),
        ]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 4: ML METHODOLOGY & MODEL BENCHMARK
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Machine Learning Methodology &amp; Results", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "To ensure fair evaluation across the skewed price distribution, the dataset was split "
        f"into an <b>80% training set ({meta['train_rows']:,} games)</b> and a <b>20% held-out test set "
        f"({meta['test_rows']:,} games)</b> stratified across 10 price-quantile bins (<code>random_state=42</code>). "
        "All preprocessing — median imputation, scaling, one-hot encoding, and regularized publisher "
        "<code>TargetEncoder(smooth=15, cv=5)</code> — is encapsulated inside a scikit-learn <code>Pipeline</code> "
        "so test data is never leaked during training.",
        s["body"],
    ))
    story.append(Paragraph("4.1 Benchmark Comparison (6 Regression Models)", s["h2"]))

    comp_rows = [[
        Paragraph("Model", s["table_hdr"]),
        Paragraph("Test R²", s["table_hdr"]),
        Paragraph("MAE ($)", s["table_hdr"]),
        Paragraph("RMSE ($)", s["table_hdr"]),
        Paragraph("MedAE ($)", s["table_hdr"]),
        Paragraph("Within ±$2.50", s["table_hdr"]),
        Paragraph("Within ±$5.00", s["table_hdr"]),
    ]]
    sorted_models = sorted(meta["model_comparison"], key=lambda x: x["R2"], reverse=True)
    for r in sorted_models:
        is_best = r["Model"] == meta["best_model_name"]
        fmt = lambda txt: f"<b>{txt}</b>" if is_best else txt
        comp_rows.append([
            Paragraph(fmt(r["Model"]), s["table_cell_l"]),
            Paragraph(fmt(f"{r['R2']:.4f}"), s["table_cell"]),
            Paragraph(fmt(f"${r['MAE']:.3f}"), s["table_cell"]),
            Paragraph(fmt(f"${r['RMSE']:.3f}"), s["table_cell"]),
            Paragraph(fmt(f"${r['MedAE']:.3f}"), s["table_cell"]),
            Paragraph(fmt(f"{r['Within_2_50_Pct']:.1f}%"), s["table_cell"]),
            Paragraph(fmt(f"{r['Within_5_00_Pct']:.1f}%"), s["table_cell"]),
        ])
    story.append(styled_table(
        comp_rows,
        [CONTENT_W * 0.25, CONTENT_W * 0.11, CONTENT_W * 0.12, CONTENT_W * 0.12, CONTENT_W * 0.13, CONTENT_W * 0.135, CONTENT_W * 0.135],
    ))
    story.append(Paragraph(
        f"Table 2: Model benchmark on held-out test set. Winning model ({meta['best_model_name']}) achieved "
        f"5-fold cross-validation R² = {meta['cv_r2_mean']:.4f} ± {meta['cv_r2_std']:.4f}.",
        s["caption"],
    ))

    img_mc = fit_image(ASSETS_DIR / "model_comparison.png", CONTENT_W, 2.55 * inch)
    if img_mc:
        story.append(KeepTogether([
            img_mc,
            Paragraph("Figure 5: Visual comparison of R², MAE, and RMSE across all evaluated regressors.", s["caption"]),
        ]))
    img_avp = fit_image(ASSETS_DIR / "actual_vs_predicted.png", CONTENT_W, 2.65 * inch)
    if img_avp:
        story.append(KeepTogether([
            img_avp,
            Paragraph("Figure 6: Actual vs predicted prices and residual error distribution on the held-out test set.", s["caption"]),
        ]))

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 5: FEATURE IMPORTANCE & REAL-WORLD VALIDATION
    # ------------------------------------------------------------------
    story.append(Paragraph("4.2 Feature Importance Analysis", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "Permutation importance measured on the held-out test set reveals which observable attributes "
        "drive PC game pricing the most — highlighting publisher tier, hardware specs (RAM &amp; GPU), "
        "language localization breadth, review volume/engagement, and genre/tag signals.",
        s["body"],
    ))
    img_fi = fit_image(ASSETS_DIR / "feature_importance.png", CONTENT_W * 0.92, 2.95 * inch)
    if img_fi:
        story.append(KeepTogether([
            img_fi,
            Paragraph("Figure 7: Top 15 most influential features ranked by permutation importance (R² drop).", s["caption"]),
        ]))

    story.append(Paragraph("4.3 Validation on Well-Known PC Games", s["h1"]))
    if meta.get("famous_samples"):
        fs_rows = [[
            Paragraph("Game Title", s["table_hdr"]),
            Paragraph("Year", s["table_hdr"]),
            Paragraph("Genre", s["table_hdr"]),
            Paragraph("Actual ($)", s["table_hdr"]),
            Paragraph("Predicted ($)", s["table_hdr"]),
            Paragraph("Diff ($)", s["table_hdr"]),
        ]]
        for item in meta["famous_samples"]:
            fs_rows.append([
                Paragraph(item["title"], s["table_cell_l"]),
                Paragraph(str(item["year"]), s["table_cell"]),
                Paragraph(item["genre"], s["table_cell"]),
                Paragraph(f"${item['actual_usd']:.2f}", s["table_cell"]),
                Paragraph(f"${item['predicted_usd']:.2f}", s["table_cell"]),
                Paragraph(f"{item['diff_usd']:+.2f}", s["table_cell"]),
            ])
        story.append(styled_table(
            fs_rows,
            [CONTENT_W * 0.34, CONTENT_W * 0.09, CONTENT_W * 0.16, CONTENT_W * 0.14, CONTENT_W * 0.15, CONTENT_W * 0.12],
            header_bg=ACCENT,
        ))
        story.append(Paragraph("Table 3: Sanity check comparing actual Steam prices (USD eq.) against model estimates.", s["caption"]))

    verdict_rows = [
        [Paragraph("Verdict", s["table_hdr"]), Paragraph("Condition (Listed vs Fair Price)", s["table_hdr"]), Paragraph("Buyer Action", s["table_hdr"])],
        [Paragraph("<b>Strong Buy — Great Deal</b>", s["table_cell_l"]), Paragraph("≤ −15% or ≥ MAE below predicted", s["table_cell_l"]), Paragraph("Buy now — priced well below peers", s["table_cell_l"])],
        [Paragraph("<b>Fair Price — Reasonable Buy</b>", s["table_cell_l"]), Paragraph("Within ±15% (or ±0.5×MAE)", s["table_cell_l"]), Paragraph("Fair value — buy if you want to play", s["table_cell_l"])],
        [Paragraph("<b>Slightly High — Consider a Sale</b>", s["table_cell_l"]), Paragraph("+15% to +40% above predicted", s["table_cell_l"]), Paragraph("Wishlist; wait for 20–35% sale", s["table_cell_l"])],
        [Paragraph("<b>Overpriced — Wait for Sale</b>", s["table_cell_l"]), Paragraph("&gt; +40% above predicted", s["table_cell_l"]), Paragraph("Hold off until a seasonal discount", s["table_cell_l"])],
    ]
    story.append(KeepTogether([
        Paragraph("5. Buying Decision Logic", s["h1"]),
        styled_table(verdict_rows, [CONTENT_W * 0.32, CONTENT_W * 0.34, CONTENT_W * 0.34]),
    ]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGES 6–7: WORKING UI SCREENSHOTS
    # ------------------------------------------------------------------
    story.append(Paragraph("6. Working Application Screenshots (Streamlit UI)", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "Below are actual screenshots captured from the running Streamlit web application "
        "(<code>app.py</code>) demonstrating the prediction interface, buying verdict gauge, "
        "real game lookup, market insights EDA, and model performance dashboard.",
        s["body"],
    ))

    screenshots = [
        ("ss_01_predictor_input.png", "Screenshot 1: Price Predictor & Buy Advisor — Input form with quick-load game profiles."),
        ("ss_02_predictor_output.png", "Screenshot 2: Fair price prediction KPI cards, buying verdict banner, deal gauge & similar Steam games."),
        ("ss_03_game_lookup.png", "Screenshot 3: Real Steam Games Lookup — Actual vs ML fair price bar chart and comparison table."),
        ("ss_04_eda_insights.png", "Screenshot 4: Interactive Market Insights (EDA) dashboard with genre & release-year filters."),
        ("ss_05_model_performance.png", "Screenshot 5: Model Performance & Benchmark tab showing evaluation plots and methodology."),
    ]
    shown_any = False
    for idx, (fname, cap) in enumerate(screenshots):
        max_ss_h = 2.60 * inch if idx == 4 else 3.85 * inch
        im = fit_image(ASSETS_DIR / fname, CONTENT_W, max_ss_h)
        if im:
            shown_any = True
            block = [im, Paragraph(cap, s["caption"]), Spacer(1, 0.08 * inch)]
            story.append(KeepTogether(block))
            if idx == 1:
                story.append(PageBreak())
            elif idx == 3:
                story.append(PageBreak())

    if not shown_any:
        story.append(callout_box("No UI screenshots found in <code>assets/ss_*.png</code> yet.", s))

    # ------------------------------------------------------------------
    # FINAL SECTION: SETUP, CHECKLIST, CONCLUSION & FUTURE SCOPE
    # ------------------------------------------------------------------
    story.append(Paragraph("7. How to Run Locally", s["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        "1. Install dependencies:<br/>"
        "   pip install -r requirements.txt<br/>"
        "2. (Optional) Re-run model training &amp; regenerate charts:<br/>"
        "   python train_model.py<br/>"
        "3. Launch the interactive Streamlit web application:<br/>"
        "   streamlit run app.py",
        s["code"],
    ))

    story.append(Paragraph("8. Submission Guidelines Checklist", s["h1"]))
    chk_rows = [
        [Paragraph("Mandatory Requirement", s["table_hdr"]), Paragraph("Delivered File(s)", s["table_hdr"]), Paragraph("Status", s["table_hdr"])],
        [Paragraph("1. Complete Source Code (.py)", s["table_cell_l"]), Paragraph("app.py, train_model.py, prepare_dataset.py", s["table_cell_l"]), Paragraph("<b>Included ✓</b>", s["table_cell"])],
        [Paragraph("2. Dataset File (.csv)", s["table_cell_l"]), Paragraph("data/pc_games_dataset.csv (47,198 games, 10.42 MB)", s["table_cell_l"]), Paragraph("<b>Included ✓</b>", s["table_cell"])],
        [Paragraph("3. Requirements File", s["table_cell_l"]), Paragraph("requirements.txt", s["table_cell_l"]), Paragraph("<b>Included ✓</b>", s["table_cell"])],
        [Paragraph("4. Project Report PDF + UI SS", s["table_cell_l"]), Paragraph("Project_Report.pdf (overview, metrics, UI screenshots)", s["table_cell_l"]), Paragraph("<b>Included ✓</b>", s["table_cell"])],
        [Paragraph("5. Working &amp; Tested Application", s["table_cell_l"]), Paragraph("Verified Streamlit UI running locally", s["table_cell_l"]), Paragraph("<b>Tested ✓</b>", s["table_cell"])],
        [Paragraph("6. Public GitHub Repository", s["table_cell_l"]), Paragraph("Ready to upload (README.md + .gitignore included)", s["table_cell_l"]), Paragraph("<b>Ready ✓</b>", s["table_cell"])],
    ]
    story.append(styled_table(chk_rows, [CONTENT_W * 0.34, CONTENT_W * 0.48, CONTENT_W * 0.18], header_bg=ACCENT))

    story.append(Paragraph("9. Conclusion &amp; Future Scope", s["h1"]))
    story.append(Paragraph(
        f"This project successfully demonstrates an end-to-end Machine Learning system for predicting PC game "
        f"prices and guiding smarter purchasing decisions. Trained on {meta['dataset_rows']:,} real Steam games "
        f"using a leak-free scikit-learn pipeline, the winning <b>{meta['best_model_name']}</b> model achieves "
        f"a test <b>R² of {bm['R2']:.4f}</b>, <b>MAE of ${bm['MAE']:.2f}</b>, and places "
        f"<b>{bm['Within_2_50_Pct']:.1f}%</b> of predictions within ±$2.50 of actual Steam prices.",
        s["body"],
    ))
    story.append(Paragraph("Future Enhancements:", s["h2"]))
    for b in [
        "Integrate live Steam Store &amp; IsThereAnyDeal APIs for real-time prices, historical lows, and active sales.",
        "Add NLP embeddings (TF-IDF / transformer features) on game descriptions to capture gameplay scope and story depth.",
        "Expand training data with post-2022 releases and multi-region pricing (US, EU, India, UK) for native local models.",
        "Add automated wishlist alerts notifying buyers when a tracked title drops below its predicted target sale price.",
    ]:
        story.append(Paragraph(f"•  {b}", s["bullet"]))

    doc.build(story, onFirstPage=make_header_footer, onLaterPages=make_header_footer)
    print(f"Generated PDF report: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
