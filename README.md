# 🎮 PC Game Price Prediction & Smart Buying Advisor

An end-to-end **Artificial Intelligence & Machine Learning** project that predicts the fair market price of PC games from real Steam Store data and advises buyers whether a listed price is a **Strong Buy**, **Fair Price**, **Slightly High**, or **Overpriced (Wait for Sale)**.

Developed following the **AI Project Submission Guidelines** using **Approach 2: Google Antigravity**.

---

## 📁 Project Structure

| File / Folder | Description |
| :--- | :--- |
| `app.py` | Complete Streamlit web application (Price Predictor, Real Game Lookup, Interactive EDA, Model Benchmark) |
| `train_model.py` | Reproducible ML training, 6-model benchmark comparison, 5-fold CV, permutation importance & chart generation |
| `prepare_dataset.py` | Data cleaning & feature engineering script converting raw Steam scrape into the ML-ready CSV |
| `data/pc_games_dataset.csv` | Cleaned dataset of **47,198 unique paid PC games** (55 columns, 10.42 MB) |
| `models/best_price_model.joblib` | Saved winning scikit-learn `Pipeline` |
| `models/model_metadata.json` | Evaluation metrics, feature definitions, and UI lookup metadata |
| `assets/` | High-resolution EDA charts, evaluation plots, and working Streamlit UI screenshots |
| `requirements.txt` | All required Python libraries |
| `Project_Report.pdf` | Complete Project Report PDF (overview, dataset, metrics, and working UI screenshots) |
| `generate_report.py` | Script used to compile `Project_Report.pdf` (easily update author details at top of file) |

---

## 🛠️ Technologies Used

- **Language:** Python 3
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `TargetEncoder`, `TransformedTargetRegressor`, `HistGradientBoostingRegressor`, `RandomForestRegressor`, `Ridge`, `LinearRegression`, `DecisionTreeRegressor`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Application:** Streamlit
- **AI Coding Tool:** Google Antigravity

---

## 🚀 How to Run Locally

```bash
# 1. Install required libraries
pip install -r requirements.txt

# 2. (Optional) Re-train models & regenerate charts
python train_model.py

# 3. Run the Streamlit web application
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## ✨ Features

1. **🎯 Price Predictor & Buy Advisor:** Predict fair market price from release year, genres, tags, platforms, hardware requirements (RAM/CPU/GPU), languages, reviews, Metacritic score, and publisher. Compare against a listed store price to get a **Buy / Wait for Sale** verdict, **Target Sale Price (35% off)**, interactive Plotly gauge, and similar real Steam games.
2. **🔍 Look Up Real Steam Games:** Search any of the 47,198 real PC games to compare actual Steam price vs ML fair price.
3. **📊 Market Insights (EDA):** Interactive genre/year filters, price distributions, trends over time, RAM vs price analysis, correlation heatmap, and dataset CSV download.
4. **🤖 Model Performance & About:** Full 6-model benchmark table, 5-fold CV score, actual vs predicted & residual plots, permutation feature importance, and well-known games validation table.
5. **💱 Multi-Currency Toggle:** Switch between **USD ($)**, **INR (₹)**, and **IDR (Rp)** directly from the sidebar.

---

## ℹ️ Regional Pricing Note

Source prices originate from a public Steam Store Indonesia scrape (~2022) listed in Indonesian Rupiah (`Rp`). They are converted to USD equivalents using a fixed reference rate of `1 USD = 14,500 IDR` (and `1 USD = 84 INR` for INR display). Because of regional pricing, AAA titles appear around `$40–$50 USD eq.` rather than US retail `$60–$70`. Store discount columns are excluded from model training to guarantee **zero data leakage**.

---

## ✅ GitHub Submission Checklist

- [x] Complete source code file (`app.py`, `train_model.py`)
- [x] Dataset file (`data/pc_games_dataset.csv`)
- [x] `requirements.txt`
- [x] `Project_Report.pdf` (overview + working UI & output screenshots)
- [x] Working & tested Streamlit application
