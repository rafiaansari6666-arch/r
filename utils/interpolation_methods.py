"""
Spatial interpolation utilities for Rainfall Intelligence – Lahore.

Implements:
- IDW (Inverse Distance Weighting)
- Thin-Plate Spline (SciPy RBFInterpolator)
- Ordinary Kriging (PyKrige) with Spherical, Exponential, and Gaussian variograms
- Leave-One-Out Cross-Validation (RMSE, MAE, Mean Error, R²)
- Projected CRS EPSG:32643 (WGS 84 / UTM Zone 43N) for metric distances
- Transparent PNG raster rendering for Folium overlays and standalone downloads
- GeoTIFF export in EPSG:32643 using Rasterio MemoryFile

No Lahore boundary shapefile is required.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from pykrige.ok import OrdinaryKriging
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.interpolate import RBFInterpolator

WGS84_TO_UTM43N = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
UTM43N_TO_WGS84 = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)

METHOD_IDW = "IDW"
METHOD_SPLINE = "Spline"
METHOD_KRIGING = "Ordinary Kriging"
ALL_METHODS = [METHOD_IDW, METHOD_SPLINE, METHOD_KRIGING]


def prepare_station_points(
    df: pd.DataFrame,
    year: Optional[int] = None,
    month: Optional[int] = None,
) -> pd.DataFrame:
    """
    Aggregate valid rainfall records per station with valid WGS 84 coordinates.
    Deduplicates identical coordinate pairs safely by averaging their values.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Station_Name", "Latitude", "Longitude", "Rainfall_mm"])

    sub = df.dropna(subset=["Latitude", "Longitude", "Rainfall_mm"]).copy()
    # Filter to globally valid WGS 84 coordinates
    sub = sub[
        (sub["Longitude"] >= -180) & (sub["Longitude"] <= 180)
        & (sub["Latitude"] >= -90) & (sub["Latitude"] <= 90)
    ]
    if year is not None:
        sub = sub[sub["Year"] == year]
    if month is not None:
        sub = sub[sub["Month"] == month]

    if sub.empty:
        return pd.DataFrame(columns=["Station_Name", "Latitude", "Longitude", "Rainfall_mm"])

    # Sum when looking at a single full year without a month filter; otherwise mean
    agg_fn = "sum" if (year is not None and month is None and sub["Month"].notna().any()) else "mean"

    st = (
        sub.groupby("Station_Name", as_index=False)
        .agg(
            Latitude=("Latitude", "mean"),
            Longitude=("Longitude", "mean"),
            Rainfall_mm=("Rainfall_mm", agg_fn),
        )
        .dropna(subset=["Latitude", "Longitude", "Rainfall_mm"])
    )

    # Deduplicate identical coordinates to prevent singular matrices in Spline/Kriging
    st = st.groupby(["Latitude", "Longitude"], as_index=False).agg(
        Station_Name=("Station_Name", "first"),
        Rainfall_mm=("Rainfall_mm", "mean"),
    )
    return st[["Station_Name", "Latitude", "Longitude", "Rainfall_mm"]].reset_index(drop=True)


def idw_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_train: np.ndarray,
    x_query: np.ndarray,
    y_query: np.ndarray,
    power: float = 2.0,
    n_neighbors: Optional[int] = None,
) -> np.ndarray:
    """Inverse Distance Weighting interpolation in projected metres."""
    dx = x_query[:, None] - x_train[None, :]
    dy = y_query[:, None] - y_train[None, :]
    dist = np.hypot(dx, dy)

    if n_neighbors is not None and 0 < n_neighbors < len(z_train):
        idx = np.argpartition(dist, n_neighbors, axis=1)[:, :n_neighbors]
        d_sub = np.take_along_axis(dist, idx, axis=1)
        z_sub = z_train[idx]
    else:
        d_sub = dist
        z_sub = np.broadcast_to(z_train, dist.shape)

    zero_mask = d_sub < 1e-6
    has_zero = zero_mask.any(axis=1)
    safe_d = np.where(zero_mask, 1.0, d_sub)
    weights = 1.0 / (safe_d ** power)
    preds = np.sum(weights * z_sub, axis=1) / np.sum(weights, axis=1)

    if has_zero.any():
        first_zero = np.argmax(zero_mask[has_zero], axis=1)
        preds[has_zero] = z_sub[has_zero, first_zero]
    return preds


def spline_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_train: np.ndarray,
    x_query: np.ndarray,
    y_query: np.ndarray,
    smoothing: float = 0.0,
) -> np.ndarray:
    """Thin-Plate Spline interpolation (km-scaled coordinates for numerical stability)."""
    x0, y0 = float(x_train.mean()), float(y_train.mean())
    train_km = np.column_stack([(x_train - x0) / 1000.0, (y_train - y0) / 1000.0])
    query_km = np.column_stack([(x_query - x0) / 1000.0, (y_query - y0) / 1000.0])
    rbf = RBFInterpolator(train_km, z_train, kernel="thin_plate_spline", smoothing=smoothing)
    return rbf(query_km)


def kriging_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_train: np.ndarray,
    x_query: np.ndarray,
    y_query: np.ndarray,
    variogram_model: str = "spherical",
) -> Tuple[np.ndarray, np.ndarray]:
    """Ordinary Kriging interpolation (returns predicted surface and kriging variance)."""
    x0, y0 = float(x_train.mean()), float(y_train.mean())
    tx = (x_train - x0) / 1000.0
    ty = (y_train - y0) / 1000.0
    qx = (x_query - x0) / 1000.0
    qy = (y_query - y0) / 1000.0

    ok = OrdinaryKriging(
        tx, ty, z_train,
        variogram_model=variogram_model,
        verbose=False,
        enable_plotting=False,
    )
    z_pred, ss_var = ok.execute("points", qx, qy)
    return np.asarray(z_pred, dtype=float), np.asarray(ss_var, dtype=float)


def _error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    me = float(np.mean(y_pred - y_true))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot) if ss_tot > 0 else None
    return {
        "RMSE (mm)": round(rmse, 3),
        "MAE (mm)": round(mae, 3),
        "Mean Error (mm)": round(me, 3),
        "R²": round(r2, 4) if r2 is not None else None,
    }


def cross_validate_all(
    x_m: np.ndarray,
    y_m: np.ndarray,
    z: np.ndarray,
    idw_power: float = 2.0,
    idw_neighbors: Optional[int] = None,
    spline_smoothing: float = 0.0,
    kriging_model: str = "spherical",
) -> Dict[str, Any]:
    """Perform Leave-One-Out Cross-Validation (LOOCV) comparing IDW, Spline, and Kriging."""
    n = len(z)
    if n < 4:
        return {
            "available": False,
            "reason": f"At least 4 distinct stations with valid coordinates are needed for cross-validation (found {n}).",
        }

    p_idw, p_spl, p_kri = [], [], []
    for i in range(n):
        mask = np.arange(n) != i
        xt, yt, zt = x_m[mask], y_m[mask], z[mask]
        xq, yq = x_m[i : i + 1], y_m[i : i + 1]

        p_idw.append(float(idw_predict(xt, yt, zt, xq, yq, power=idw_power, n_neighbors=idw_neighbors)[0]))
        try:
            p_spl.append(float(spline_predict(xt, yt, zt, xq, yq, smoothing=spline_smoothing)[0]))
        except Exception:
            p_spl.append(float(np.mean(zt)))
        try:
            kp, _ = kriging_predict(xt, yt, zt, xq, yq, variogram_model=kriging_model)
            p_kri.append(float(kp[0]))
        except Exception:
            p_kri.append(float(np.mean(zt)))

    metrics = {
        METHOD_IDW: _error_metrics(z, np.asarray(p_idw)),
        METHOD_SPLINE: _error_metrics(z, np.asarray(p_spl)),
        METHOD_KRIGING: _error_metrics(z, np.asarray(p_kri)),
    }
    best_method = min(metrics.keys(), key=lambda m: metrics[m]["RMSE (mm)"])
    return {
        "available": True,
        "n_stations": n,
        "metrics": metrics,
        "best_method": best_method,
    }


def grid_to_rgba_array(
    grid: np.ndarray,
    vmin: float,
    vmax: float,
    palette: str = "blues",
    alpha_val: int = 195,
) -> np.ndarray:
    """Convert a 2D north-up array into an RGBA uint8 image array."""
    h, w = grid.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = ~np.isnan(grid)
    span = vmax - vmin if vmax > vmin else 1.0
    norm = np.clip((np.where(valid, grid, vmin) - vmin) / span, 0.0, 1.0)

    if palette == "variance":
        # Yellow -> Orange -> Deep Red for uncertainty/variance
        r = np.full_like(norm, 254, dtype=np.float64) - norm * 69
        g = 240 - norm * 212
        b = 138 - norm * 110
    else:
        # Scientific light cyan -> royal blue -> deep navy
        r = 224 - norm * 195
        g = 242 - norm * 165
        b = 254 - norm * 80

    rgba[..., 0] = np.clip(r, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(g, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(b, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(valid, alpha_val, 0).astype(np.uint8)
    return rgba


def render_map_png_bytes(
    grid: np.ndarray,
    vmin: float,
    vmax: float,
    palette: str = "blues",
    upscale: int = 4,
) -> bytes:
    """Render an interpolated raster grid as PNG bytes (for download or PDF embedding)."""
    rgba = grid_to_rgba_array(grid, vmin, vmax, palette=palette, alpha_val=255)
    img = Image.fromarray(rgba, mode="RGBA").resize(
        (grid.shape[1] * upscale, grid.shape[0] * upscale),
        resample=Image.Resampling.BILINEAR,
    )
    # Add clean white background & subtle border
    canvas = Image.new("RGB", (img.width, img.height), (255, 255, 255))
    canvas.paste(img, (0, 0), mask=img.split()[3])
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width - 1, canvas.height - 1], outline=(203, 213, 225), width=2)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def run_interpolation(
    df: pd.DataFrame,
    year: Optional[int] = None,
    month: Optional[int] = None,
    method: str = METHOD_IDW,
    idw_power: float = 2.0,
    idw_neighbors: Optional[int] = None,
    spline_smoothing: float = 0.0,
    kriging_model: str = "spherical",
    grid_size: int = 80,
    clip_gdf_utm: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Execute spatial interpolation in projected metric coordinates (EPSG:32643).
    Returns surface grid, optional Kriging variance grid, WGS 84 bounds,
    summary stats, station table, and LOOCV comparison results.
    """
    st = prepare_station_points(df, year=year, month=month)
    if len(st) < 3:
        return {
            "ok": False,
            "error": (
                f"At least 3 stations with distinct, valid Latitude/Longitude coordinates "
                f"are required for spatial interpolation (found {len(st)})."
            ),
        }

    lon = st["Longitude"].to_numpy(dtype=float)
    lat = st["Latitude"].to_numpy(dtype=float)
    z = st["Rainfall_mm"].to_numpy(dtype=float)

    x_m, y_m = WGS84_TO_UTM43N.transform(lon, lat)
    if clip_gdf_utm is not None and not clip_gdf_utm.empty:
        minx, miny, maxx, maxy = (float(v) for v in clip_gdf_utm.total_bounds)
    else:
        dx = max(float(x_m.max() - x_m.min()), 2000.0)
        dy = max(float(y_m.max() - y_m.min()), 2000.0)
        pad_x = dx * 0.12
        pad_y = dy * 0.12
        minx, maxx = float(x_m.min() - pad_x), float(x_m.max() + pad_x)
        miny, maxy = float(y_m.min() - pad_y), float(y_m.max() + pad_y)

    xs = np.linspace(minx, maxx, grid_size)
    ys = np.linspace(maxy, miny, grid_size)  # north-up
    gx, gy = np.meshgrid(xs, ys)
    qx, qy = gx.ravel(), gy.ravel()

    variance_grid: Optional[np.ndarray] = None
    try:
        if method == METHOD_IDW:
            z_pred = idw_predict(x_m, y_m, z, qx, qy, power=idw_power, n_neighbors=idw_neighbors)
        elif method == METHOD_SPLINE:
            z_pred = spline_predict(x_m, y_m, z, qx, qy, smoothing=spline_smoothing)
        elif method == METHOD_KRIGING:
            z_pred, var_pred = kriging_predict(x_m, y_m, z, qx, qy, variogram_model=kriging_model)
            variance_grid = np.maximum(var_pred.reshape(grid_size, grid_size), 0.0)
        else:
            return {"ok": False, "error": f"Unsupported interpolation method: {method}"}
    except Exception as exc:
        return {"ok": False, "error": f"{method} interpolation failed: {exc}"}

    grid = np.maximum(z_pred.reshape(grid_size, grid_size), 0.0)
    clipped = False
    if clip_gdf_utm is not None and not clip_gdf_utm.empty:
        px_w = (maxx - minx) / max(grid_size - 1, 1)
        px_h = (maxy - miny) / max(grid_size - 1, 1)
        transform = from_origin(minx - px_w / 2.0, maxy + px_h / 2.0, px_w, px_h)
        mask = geometry_mask(clip_gdf_utm.geometry, out_shape=grid.shape, transform=transform, invert=True)
        grid = np.where(mask, grid, np.nan)
        if variance_grid is not None:
            variance_grid = np.where(mask, variance_grid, np.nan)
        clipped = True

    vmin = float(np.nanmin(grid))
    vmax = float(np.nanmax(grid))
    vmean = float(np.nanmean(grid))

    w_lon, s_lat = UTM43N_TO_WGS84.transform(minx, miny)
    e_lon, n_lat = UTM43N_TO_WGS84.transform(maxx, maxy)
    bounds_wgs84 = [[float(s_lat), float(w_lon)], [float(n_lat), float(e_lon)]]

    cv = cross_validate_all(
        x_m, y_m, z,
        idw_power=idw_power,
        idw_neighbors=idw_neighbors,
        spline_smoothing=spline_smoothing,
        kriging_model=kriging_model,
    )

    return {
        "ok": True,
        "method": method,
        "crs": "EPSG:32643",
        "clipped": clipped,
        "grid": grid,
        "variance_grid": variance_grid,
        "bounds_utm": [minx, miny, maxx, maxy],
        "bounds_wgs84": bounds_wgs84,
        "min_mm": round(vmin, 2),
        "max_mm": round(vmax, 2),
        "mean_mm": round(vmean, 2),
        "stations": st,
        "cross_validation": cv,
    }


def export_geotiff_bytes(grid: np.ndarray, bounds_utm: List[float]) -> bytes:
    """Export a 2D north-up raster array as a single-band GeoTIFF in EPSG:32643."""
    minx, miny, maxx, maxy = bounds_utm
    h, w = grid.shape
    px_w = (maxx - minx) / max(w - 1, 1)
    px_h = (maxy - miny) / max(h - 1, 1)
    transform = from_origin(minx - px_w / 2.0, maxy + px_h / 2.0, px_w, px_h)
    arr = np.where(np.isnan(grid), -9999.0, grid).astype(np.float32)

    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs="EPSG:32643",
            transform=transform,
            nodata=-9999.0,
        ) as dst:
            dst.write(arr, 1)
        return memfile.read()
