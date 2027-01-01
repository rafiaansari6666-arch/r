"""
Permanent GIS dataset loader for Rainfall Intelligence – Lahore.

Loads repository-bundled GIS layers from relative path `data/gis/` so the
application works seamlessly on both local machines and Streamlit Community Cloud:
- Lahore district boundary (`boundary/pak_admin2.shp`)
- Primary & Secondary drainage networks (`shapefiles/Primary_Drain.shp`, `Sec_Drain.shp`)
- Primary road network (`shapefiles/Primary_Roads.shp`)
- River Ravi & Canal Drain (`shapefiles/River_Ravi.shp`, `canal_drain_R.shp`)
- WASA Disposal Stations, Subdivisions, Towns, Study Area
- Underground storage tank locations & capacities (`tanks/tanks.xlsx`)
- Station coordinates lookup (`coordinates/coordinates.xlsx`)

Also auto-loads any additional `.geojson` / `.gpkg` files placed in `data/gis/`.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GIS_DIR = Path(__file__).resolve().parent.parent / "data" / "gis"

# Canonical station name lookup for joining uploaded rainfall files to permanent coordinates.xlsx
_STATION_ALIASES: Dict[str, str] = {
    "airport": "Airport",
    "air port": "Airport",
    "pani wala talab": "Pani Wala Talab",
    "jail road": "Jail Road",
    "jail road (weather radar)": "Jail Road",
    "farrukhabad": "Farrukhabad",
    "farkhabad": "Farrukhabad",
    "chowk nakhuda": "Chowk Nakhuda",
    "chowk akhuda": "Chowk Nakhuda",
    "chowk nakhada": "Chowk Nakhuda",
    "uppar mall": "Upper Mall",
    "upper mall": "Upper Mall",
    "johar town sdo office": "Johar Town SDO Office",
    "johar town": "Johar Town SDO Office",
    "nishter town director office": "Nishter Town Director Office",
    "nishter town d irector office": "Nishter Town Director Office",
    "nishter town": "Nishter Town Director Office",
    "head office": "Head Office",
    "a.i.t": "A.I.T",
    "iqbal town": "A.I.T",
    "lakshami": "Lakshami",
    "lakshami chowk": "Lakshami",
    "gulshan e ravi": "Gulshan-e-Ravi",
    "gulshan-e-ravi": "Gulshan-e-Ravi",
    "samanabad": "Samanabad",
    "samnabad": "Samanabad",
    "tajpura sdo office": "Tajpura SDO Office",
    "tajpura": "Tajpura SDO Office",
    "mughal": "Mughalpura",
    "mughalpura": "Mughalpura",
    "mughal pura": "Mughalpura",
    "mughalpura sdo": "Mughalpura",
    "mughal pura sdo": "Mughalpura",
    "punjab university": "Punjab University",
    "punjaab university": "Punjab University",
    "qurtaba chowk": "Qurtaba Chowk",
    "shadipura": "Shadipura",
}


def normalize_station_name(name: Any) -> str:
    """Normalize station names for reliable matching with permanent coordinates.xlsx."""
    if pd.isna(name):
        return ""
    cleaned = re.sub(r"\s+", " ", str(name).strip())
    return _STATION_ALIASES.get(cleaned.lower(), cleaned)


def load_permanent_gis_layers(gis_dir: Path = GIS_DIR) -> Dict[str, Any]:
    """
    Load all permanent shapefiles, GeoJSON, and GeoPackage files from `data/gis/`.
    Returns:
      - `wgs84`: dict of GeoDataFrames in EPSG:4326 (for Folium display)
      - `utm`: dict of GeoDataFrames in EPSG:32643 (for clipping/distance analysis)
      - `geojson`: dict of JSON-serializable GeoJSON dicts (EPSG:4326)
      - `errors`: dict of layer -> error message (empty when all succeed)
    """
    shp_dir = gis_dir / "shapefiles"
    bnd_dir = gis_dir / "boundary"

    layer_specs = {
        "primary_drain": shp_dir / "Primary_Drain.shp",
        "secondary_drain": shp_dir / "Sec_Drain.shp",
        "primary_roads": shp_dir / "Primary_Roads.shp",
        "river_ravi": shp_dir / "River_Ravi.shp",
        "canal_drain": shp_dir / "canal_drain_R.shp",
        "disposal_stations": shp_dir / "WASA_Disl_Stations.shp",
        "wasa_subdivisions": shp_dir / "WASA_Subdivisions.shp",
        "wasa_towns": shp_dir / "WASA_Towns.shp",
        "study_area": shp_dir / "study area.shp",
    }

    wgs84: Dict[str, gpd.GeoDataFrame] = {}
    utm: Dict[str, gpd.GeoDataFrame] = {}
    geojson: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}

    def _register(key: str, gdf: gpd.GeoDataFrame, default_crs: str = "EPSG:32643") -> None:
        if gdf.empty:
            return
        if gdf.crs is None:
            gdf = gdf.set_crs(default_crs)
        g_utm = gdf.to_crs("EPSG:32643")
        g_wgs = gdf.to_crs("EPSG:4326")
        if key in ("primary_roads", "secondary_drain"):
            g_wgs = g_wgs.copy()
            g_wgs["geometry"] = g_wgs.geometry.simplify(0.0001, preserve_topology=True)
        utm[key] = g_utm
        wgs84[key] = g_wgs
        # Keep geometry + JSON-safe columns for Folium
        safe_cols = [c for c in g_wgs.columns if c == "geometry" or g_wgs[c].dtype == "object" or str(g_wgs[c].dtype).startswith(("int", "float", "string"))]
        geojson[key] = json.loads(g_wgs[safe_cols].to_json())

    for key, path in layer_specs.items():
        if path.exists():
            try:
                _register(key, gpd.read_file(path), default_crs="EPSG:32643")
            except Exception as exc:
                errors[key] = str(exc)

    # Lahore District boundary from Pakistan Admin 2 shapefile
    pak_shp = bnd_dir / "pak_admin2.shp"
    if pak_shp.exists():
        try:
            bnd = gpd.read_file(pak_shp)
            if bnd.crs is None:
                bnd = bnd.set_crs("EPSG:4326")
            lahore = bnd[bnd["adm2_name"].astype(str).str.strip().str.lower() == "lahore"].copy()
            if not lahore.empty:
                _register("lahore_district", lahore[["adm2_name", "adm1_name", "geometry"]], default_crs="EPSG:4326")
        except Exception as exc:
            errors["lahore_district"] = str(exc)

    # Optional future GeoJSON or GeoPackage layers dropped into data/gis/
    if gis_dir.exists():
        for ext in ("*.geojson", "*.json", "*.gpkg"):
            for path in gis_dir.rglob(ext):
                key = path.stem.lower().replace(" ", "_")
                if key not in wgs84:
                    try:
                        _register(key, gpd.read_file(path), default_crs="EPSG:4326")
                    except Exception as exc:
                        errors[key] = str(exc)

    return {"wgs84": wgs84, "utm": utm, "geojson": geojson, "errors": errors}


def _candidate_tabular_files(folder: Path) -> List[Path]:
    """
    Return sorted candidate Excel/CSV files in `folder`, excluding temporary
    Microsoft Office lock files (e.g. `~$tanks.xlsx`), hidden files, and empty files.
    """
    if not folder.exists():
        return []
    candidates: List[Path] = []
    for pattern in ("*.xlsx", "*.xls", "*.csv"):
        for p in sorted(folder.glob(pattern)):
            if not p.is_file():
                continue
            if p.name.startswith("~$") or p.name.startswith("."):
                continue
            try:
                if p.stat().st_size == 0:
                    continue
            except OSError:
                continue
            candidates.append(p)
    return candidates


def _read_tabular_file(path: Path) -> pd.DataFrame:
    """
    Resiliently read an Excel (.xlsx/.xls) or CSV/HTML table by checking its
    actual binary signature first, so corrupted or misnamed files don't raise
    an unhandled ValueError.
    """
    suffix = path.suffix.lower()
    head = path.read_bytes()[:64]

    # 1. Real .xlsx / OOXML zip container
    if zipfile.is_zipfile(path):
        return pd.read_excel(path, engine="openpyxl")

    # 2. Legacy .xls / OLE2 compound binary format
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return pd.read_excel(path, engine="xlrd")

    # 3. Explicitly try openpyxl/xlrd matching extension before text fallback
    if suffix == ".xlsx":
        try:
            return pd.read_excel(path, engine="openpyxl")
        except Exception:
            pass
    elif suffix == ".xls":
        try:
            return pd.read_excel(path, engine="xlrd")
        except Exception:
            pass

    # 4. Safe HTML table fallback (some exports save HTML with .xls/.xlsx extension)
    lower_head = head.lower().lstrip()
    if lower_head.startswith((b"<html", b"<!doctype", b"<table")):
        tables = pd.read_html(path)
        if tables:
            return tables[0]
        raise ValueError(f"No HTML table found in '{path.name}'.")

    # 5. Safe CSV fallback (try common encodings)
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            if df.shape[1] >= 2:
                return df
        except Exception as exc:
            last_err = exc

    raise ValueError(
        f"Unable to parse '{path.name}' as Excel (.xlsx/.xls), HTML table, or CSV."
        + (f" Last error: {last_err}" if last_err else "")
    )


def load_permanent_tanks(gis_dir: Path = GIS_DIR) -> pd.DataFrame:
    """Load permanent underground stormwater storage tank locations & capacities."""
    empty_cols = ["Tank_ID", "Tank_Name", "Latitude", "Longitude", "Capacity"]
    tank_dir = gis_dir / "tanks"
    files = _candidate_tabular_files(tank_dir)
    if not files:
        return pd.DataFrame(columns=empty_cols)

    df: Optional[pd.DataFrame] = None
    for f in files:
        try:
            candidate = _read_tabular_file(f)
            if candidate is not None and not candidate.empty:
                df = candidate
                break
        except Exception as exc:
            logger.warning("Skipping unreadable tanks file '%s': %s", f.name, exc)

    if df is None or df.empty:
        return pd.DataFrame(columns=empty_cols)

    df.columns = [str(c).strip() for c in df.columns]

    name_col = next((c for c in df.columns if "tank" in c.lower() or "name" in c.lower()), df.columns[0])
    lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
    lon_col = next((c for c in df.columns if "lon" in c.lower()), None)
    cap_col = next(
        (c for c in df.columns if c != name_col and ("cap" in c.lower() or "vol" in c.lower() or "stor" in c.lower())),
        None,
    )

    out = pd.DataFrame({
        "Tank_ID": [f"TANK-{i + 1:02d}" for i in range(len(df))],
        "Tank_Name": df[name_col].astype(str).str.strip(),
        "Latitude": pd.to_numeric(df[lat_col], errors="coerce") if lat_col else np.nan,
        "Longitude": pd.to_numeric(df[lon_col], errors="coerce") if lon_col else np.nan,
        "Capacity": pd.to_numeric(df[cap_col], errors="coerce") if cap_col else np.nan,
    })
    return out.dropna(subset=["Tank_Name", "Latitude", "Longitude"]).reset_index(drop=True)


def load_permanent_station_coords(gis_dir: Path = GIS_DIR) -> pd.DataFrame:
    """Load permanent Lahore station coordinates lookup for joining uploaded rainfall files."""
    empty_cols = ["Station_Name", "Latitude", "Longitude"]
    coord_dir = gis_dir / "coordinates"
    files = _candidate_tabular_files(coord_dir)
    if not files:
        return pd.DataFrame(columns=empty_cols)

    df: Optional[pd.DataFrame] = None
    for f in files:
        try:
            candidate = _read_tabular_file(f)
            if candidate is not None and not candidate.empty:
                df = candidate
                break
        except Exception as exc:
            logger.warning("Skipping unreadable station coordinates file '%s': %s", f.name, exc)

    if df is None or df.empty:
        return pd.DataFrame(columns=empty_cols)

    df.columns = [str(c).strip() for c in df.columns]

    st_col = next((c for c in df.columns if "station" in c.lower()), df.columns[0])
    lat_col = next((c for c in df.columns if "lat" in c.lower()), None)
    lon_col = next((c for c in df.columns if "lon" in c.lower()), None)

    out = pd.DataFrame({
        "Station_Name": df[st_col].apply(normalize_station_name),
        "Latitude": pd.to_numeric(df[lat_col], errors="coerce") if lat_col else np.nan,
        "Longitude": pd.to_numeric(df[lon_col], errors="coerce") if lon_col else np.nan,
    })
    return out[out["Station_Name"] != ""].dropna(subset=["Latitude", "Longitude"]).drop_duplicates(subset=["Station_Name"]).reset_index(drop=True)


def attach_permanent_coordinates(df: pd.DataFrame, coords_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing Latitude/Longitude values in an uploaded rainfall DataFrame
    using the permanent `coordinates.xlsx` lookup without altering existing coords.
    """
    if df is None or df.empty or coords_df is None or coords_df.empty:
        return df
    out = df.copy()
    if "Latitude" not in out.columns:
        out["Latitude"] = np.nan
    if "Longitude" not in out.columns:
        out["Longitude"] = np.nan

    lookup = coords_df.set_index(coords_df["Station_Name"].str.lower())[["Latitude", "Longitude"]].to_dict("index")
    for idx, row in out.iterrows():
        if pd.isna(row["Latitude"]) or pd.isna(row["Longitude"]):
            key = normalize_station_name(row.get("Station_Name")).lower()
            if key in lookup:
                out.at[idx, "Latitude"] = lookup[key]["Latitude"]
                out.at[idx, "Longitude"] = lookup[key]["Longitude"]
    return out
