# RAINFALL INTELLIGENCE – LAHORE

**GIS-Based Rainfall Analysis, Urban Flooding Assessment and Underground Storage Tank Capacity Evaluation**

## Architecture

- **Frontend (`frontend/`)**: Next.js (App Router), React, TypeScript, Tailwind CSS, Plotly.js, and Leaflet interactive GIS maps. Deployable on **Vercel**.
- **Backend (`backend/`)**: Python FastAPI, Pandas, NumPy, SciPy, GeoPandas, Rasterio, PyKrige, Scikit-learn, and ReportLab. Deployable on **Render** (or any Python host).
- **Datasets (`backend/data/`)**: Real 2015–2025 Lahore monthly rainfall records, station coordinates, 13 underground stormwater storage tanks, Pakistan administrative boundary (`pak_admin2.shp`), and WASA Lahore GIS shapefiles (`Primary_Drain`, `Sec_Drain`, `Primary_Roads`, `River_Ravi`, `WASA_Disl_Stations`, `WASA_Towns`, `study area`).

---

## Running Locally (Windows PowerShell)

### 1. Start the Python FastAPI Backend (Port 8000)
```powershell
cd c:\Users\rafia\OneDrive\Desktop\raiiin\backend
..\Rainfall_Intelligence_Lahore\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Start the Next.js Frontend (Port 3000)
```powershell
cd c:\Users\rafia\OneDrive\Desktop\raiiin\frontend
npm.cmd run dev
```
Open **http://localhost:3000** in your browser.

---

## Deploying to GitHub, Render (Backend), and Vercel (Frontend)

1. **Push to GitHub**: Commit `backend/`, `frontend/`, `render.yaml`, and `README.md` to your GitHub repository.
2. **Deploy Backend on Render**:
   - Create a **New Web Service** connected to your GitHub repo.
   - Render will automatically detect `render.yaml` (`rootDir: backend`, `pip install -r requirements.txt`, `uvicorn main:app --host 0.0.0.0 --port $PORT`).
   - Because `backend/data/` is included in the repository (or mounted via Render Disk / `DATA_DIR` env var), all rainfall, tank, and GIS datasets are immediately available after deployment. Users can also upload additional `.xlsx`/`.xls`/`.csv` files in **Data Management**.
   - Copy your Render service URL (e.g. `https://rainfall-intelligence-lahore-api.onrender.com`).
3. **Deploy Frontend on Vercel**:
   - Import the same GitHub repo in Vercel and set **Root Directory** to `frontend`.
   - Add Environment Variable: `NEXT_PUBLIC_API_URL` = your Render backend URL.
   - Deploy!
