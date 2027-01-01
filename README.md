# Rainfall Intelligence – Lahore

A professional, interactive rainfall analysis, spatial interpolation, forecasting, and PDF reporting web application built with **Python** and **Streamlit** for **Lahore, Pakistan**.

- **No Lahore boundary shapefile required** — works directly with your uploaded Excel (`.xlsx`, `.xls`) or CSV (`.csv`) rainfall dataset.
- **No fabricated data** — all charts, statistics, maps, forecasts, and PDF reports are calculated strictly from your uploaded file.
- **No paid AI API key required** — local Python-based analytical explanations and data Q&A assistant.
- **Cloud-ready** — deploy permanently online on **Streamlit Community Cloud** so the website works 24/7 even after closing your computer or Google Antigravity.

---

## Application Sections

1. **Home Dashboard** — KPI cards, annual/monthly/seasonal charts, station map, and trend overview.
2. **Upload Rainfall Data** — Upload `.xlsx`, `.xls`, or `.csv` files (Long, Annual, Wide Year, or Wide Monthly formats) with auto-detection, manual column override, and non-destructive quality checks.
3. **Data Preview** — Interactive filtering, missing data analysis, and cleaned CSV / Excel download.
4. **Rainfall Analysis** — Historical statistics, anomalies, seasonal comparison, linear trend, Mann-Kendall test, and Sen's slope estimator.
5. **Spatial Interpolation** — IDW, Thin-Plate Spline, and Ordinary Kriging (with variance map), Leave-One-Out Cross-Validation, Folium map with legends, GeoTIFF (`EPSG:32643`) and PNG exports.
6. **Rainfall Prediction** — Chronological train/test ML forecasting (Seasonal Baseline, Linear Regression, Random Forest, Gradient Boosting) with MAE/RMSE/R² metrics and CSV export.
7. **AI Insights** — Plain-English automated findings plus an interactive Q&A assistant grounded strictly in your uploaded data.
8. **Download Reports** — Generate and download a complete ReportLab PDF analytical report, cleaned datasets, summary CSVs, prediction CSVs, and GIS rasters.

---

## How to Deploy Permanently Online (Free — GitHub + Streamlit Community Cloud)

Once deployed, you will get a **permanent public URL** (like `https://rainfall-intelligence-lahore.streamlit.app`) that works in Chrome, Edge, and mobile browsers **even when your computer is turned off**.

### Step 1: Create a GitHub Repository
1. Go to [https://github.com](https://github.com) and sign in (or create a free account).
2. Click the **`+`** icon in the top-right corner → **New repository**.
3. Name it `rainfall-intelligence-lahore`.
4. Choose **Public** (required for free Streamlit Community Cloud).
5. Click **Create repository**.

### Step 2: Upload the Project Files (Without Private Data)
Upload **only the contents** of the `Rainfall_Intelligence_Lahore` folder to your new GitHub repository:
- `app.py`
- `requirements.txt`
- `README.md`
- `.gitignore`
- `.streamlit/config.toml`
- `assets/logo.png`
- `pages/` (all `.py` files)
- `utils/` (all `.py` files)

**Important:** Do **NOT** upload `.venv/`, `rain data/`, `data/uploads/`, `outputs/`, or any private `.xls`/`.xlsx`/`.csv` files. The included `.gitignore` blocks these automatically if you push using Git.

### Step 3: Deploy on Streamlit Community Cloud
1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with your **GitHub** account.
2. Click **Create app** (or **New app**).
3. Select:
   - **Repository:** `your-username/rainfall-intelligence-lahore`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!**
5. Wait 2–4 minutes while Streamlit installs `requirements.txt` and starts the app in the cloud.
6. Copy your permanent public URL from the browser address bar! You can open it on any computer or phone without running Python or Google Antigravity.

---

## Running Locally (Optional)

```powershell
cd Rainfall_Intelligence_Lahore
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
