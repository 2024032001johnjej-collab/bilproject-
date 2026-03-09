import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from matplotlib.colors import ListedColormap


OUTPUT_DIR = "output"
INDICES_DIR = os.path.join(OUTPUT_DIR, "indices_npy")
INDEX_NAMES = ["NDVI", "NDWI", "NDBI"]
PRED_YEARS_DEFAULT = [2030, 2035, 2040, 2045, 2050]


def year_from_name(name: str) -> int | None:
    m = re.search(r"(19|20)\d{2}", name)
    return int(m.group(0)) if m else None


def prediction_path(year: int) -> str:
    root = f"predicted_{year}.tif"
    out = os.path.join(OUTPUT_DIR, root)
    return out if os.path.exists(out) else root


def index_tif_path(index_name: str, year: int) -> str:
    return os.path.join(OUTPUT_DIR, index_name, f"{index_name}_{year}.tif")


def index_npy_path(index_name: str, year: int) -> str:
    return os.path.join(INDICES_DIR, f"{index_name}_{year}.npy")


def read_raster_float(path: str) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    return arr


def read_class_raster(path: str) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.uint8)
        if src.nodata is not None:
            arr[arr == int(src.nodata)] = 255
    return arr


def load_index_array(index_name: str, year: int) -> np.ndarray | None:
    tif = index_tif_path(index_name, year)
    if os.path.exists(tif):
        return read_raster_float(tif)

    npy = index_npy_path(index_name, year)
    if os.path.exists(npy):
        arr = np.load(npy).astype(np.float32)
        arr[~np.isfinite(arr)] = np.nan
        return arr
    return None


def get_available_index_years() -> list[int]:
    years: set[int] = set()
    for idx in INDEX_NAMES:
        folder = os.path.join(OUTPUT_DIR, idx)
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.lower().endswith((".tif", ".tiff")):
                    y = year_from_name(f)
                    if y is not None:
                        years.add(y)

    if os.path.isdir(INDICES_DIR):
        for f in os.listdir(INDICES_DIR):
            if f.lower().endswith(".npy"):
                y = year_from_name(f)
                if y is not None:
                    years.add(y)

    return sorted(years)


def get_available_pred_years() -> list[int]:
    years = set()
    if os.path.isdir(OUTPUT_DIR):
        for f in os.listdir(OUTPUT_DIR):
            if f.startswith("predicted_") and f.lower().endswith(".tif"):
                y = year_from_name(f)
                if y is not None:
                    years.add(y)
    for y in PRED_YEARS_DEFAULT:
        if os.path.exists(f"predicted_{y}.tif"):
            years.add(y)
    return sorted(years) if years else PRED_YEARS_DEFAULT


def compute_class_stats(arr: np.ndarray) -> dict[str, float]:
    valid = arr != 255
    total = float(np.sum(valid))
    if total == 0:
        return {"WaterPct": 0.0, "VegetationPct": 0.0, "UrbanPct": 0.0}

    water = float(np.sum((arr == 0) & valid))
    veg = float(np.sum((arr == 1) & valid))
    urban = float(np.sum((arr == 2) & valid))
    return {
        "WaterPct": (water / total) * 100.0,
        "VegetationPct": (veg / total) * 100.0,
        "UrbanPct": (urban / total) * 100.0,
    }


def load_prediction_trend(years: list[int]) -> pd.DataFrame:
    rows = []
    for y in years:
        arr = read_class_raster(prediction_path(y))
        if arr is None:
            continue
        s = compute_class_stats(arr)
        rows.append({"Year": y, **s})
    if not rows:
        return pd.DataFrame(columns=["Year", "WaterPct", "VegetationPct", "UrbanPct"])
    df = pd.DataFrame(rows).sort_values("Year").reset_index(drop=True)
    df["UrbanDeltaPct"] = df["UrbanPct"].diff()
    return df


def show_index_map(arr: np.ndarray | None, title: str, cmap: str) -> None:
    if arr is None:
        st.warning(f"Missing data: {title}")
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    im = ax.imshow(arr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    st.pyplot(fig, clear_figure=True)


def show_pred_map(arr: np.ndarray | None, title: str) -> None:
    if arr is None:
        st.warning(f"Missing data: {title}")
        return
    cmap = ListedColormap(["#1f78b4", "#33a02c", "#e31a1c", "#000000"])
    disp = arr.copy()
    disp[disp == 255] = 3
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.imshow(disp, cmap=cmap, vmin=0, vmax=3)
    ax.set_title(title)
    ax.axis("off")
    st.pyplot(fig, clear_figure=True)


def show_diff_map(diff: np.ndarray | None, title: str) -> None:
    if diff is None:
        st.warning(f"Missing data: {title}")
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    st.pyplot(fig, clear_figure=True)


def plot_trend(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("No predicted rasters found for trend chart.")
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(df["Year"], df["UrbanPct"], marker="o", linewidth=2.2, color="#e31a1c", label="Urban %")
    ax.plot(df["Year"], df["VegetationPct"], marker="o", linewidth=1.8, color="#33a02c", alpha=0.9, label="Vegetation %")
    ax.plot(df["Year"], df["WaterPct"], marker="o", linewidth=1.8, color="#1f78b4", alpha=0.9, label="Water %")
    ax.set_title("Predicted Land-Use Trend")
    ax.set_xlabel("Year")
    ax.set_ylabel("Area (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    st.pyplot(fig, clear_figure=True)


st.set_page_config(page_title="Mumbai Urban Growth Dashboard", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    .block-container { padding-top: 0.8rem; }
    [data-testid="stMetric"] {
      border: 1px solid rgba(148,163,184,0.35);
      border-radius: 12px;
      padding: 0.6rem 0.8rem;
      background: rgba(15, 23, 42, 0.03);
    }
    @media (max-width: 950px) {
      [data-testid="column"] { min-width: 100% !important; flex: 1 1 100% !important; }
      h1 { font-size: 1.6rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Mumbai Urban Growth and Land-Use Dashboard")
st.caption("Includes yearly NDVI/NDWI/NDBI viewing, year comparison, and predicted map analysis.")

index_years = get_available_index_years()
pred_years = get_available_pred_years()
trend_df = load_prediction_trend(pred_years)

with st.sidebar:
    st.header("Controls")
    selected_pred_year = st.selectbox("Prediction Year", pred_years, index=0)
    selected_index_year = st.selectbox("Index Year", index_years, index=max(len(index_years) - 1, 0)) if index_years else None
    if st.button("Reload Latest Outputs"):
        st.rerun()
    st.markdown("### Legend")
    st.markdown("Blue -> Water")
    st.markdown("Green -> Vegetation")
    st.markdown("Red -> Urban")

tabs = st.tabs([
    "Prediction Overview",
    "Indices By Year",
    "Compare Index Years",
    "Compare Predicted Years",
    "Prediction Quality",
])

with tabs[0]:
    pred_arr = read_class_raster(prediction_path(selected_pred_year))
    if pred_arr is None:
        st.error("Predicted raster not found. Run pipeline.py first.")
    else:
        stats = compute_class_stats(pred_arr)
        delta = np.nan
        if not trend_df.empty and selected_pred_year in trend_df["Year"].values:
            idx = int(trend_df.index[trend_df["Year"] == selected_pred_year][0])
            if idx > 0:
                delta = float(trend_df.loc[idx, "UrbanDeltaPct"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Urban Area (%)", f"{stats['UrbanPct']:.3f}")
        m2.metric("Vegetation Area (%)", f"{stats['VegetationPct']:.3f}")
        m3.metric("Water Area (%)", f"{stats['WaterPct']:.3f}")
        m4.metric("Urban Change vs Previous (%)", "N/A" if np.isnan(delta) else f"{delta:+.3f}")

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            show_pred_map(pred_arr, f"Predicted Land-Use ({selected_pred_year})")
        with c2:
            plot_trend(trend_df)

        if not trend_df.empty:
            st.dataframe(trend_df.round(4), use_container_width=True, hide_index=True)

with tabs[1]:
    if selected_index_year is None:
        st.warning("No NDVI/NDWI/NDBI year data found.")
    else:
        ndvi = load_index_array("NDVI", selected_index_year)
        ndwi = load_index_array("NDWI", selected_index_year)
        ndbi = load_index_array("NDBI", selected_index_year)

        c1, c2, c3 = st.columns(3)
        with c1:
            show_index_map(ndvi, f"NDVI ({selected_index_year})", "RdYlGn")
        with c2:
            show_index_map(ndwi, f"NDWI ({selected_index_year})", "Blues")
        with c3:
            show_index_map(ndbi, f"NDBI ({selected_index_year})", "Greys")

with tabs[2]:
    st.subheader("Compare NDVI / NDWI / NDBI Between Two Years")
    if len(index_years) < 2:
        st.warning("Need at least two years of index data for comparison.")
    else:
        col_a, col_b, col_i = st.columns(3)
        year_a = col_a.selectbox("Year A", index_years, index=0, key="cmp_y_a")
        year_b = col_b.selectbox("Year B", index_years, index=len(index_years) - 1, key="cmp_y_b")
        idx_name = col_i.selectbox("Index", INDEX_NAMES, index=0, key="cmp_idx")

        arr_a = load_index_array(idx_name, year_a)
        arr_b = load_index_array(idx_name, year_b)
        diff = None
        if arr_a is not None and arr_b is not None and arr_a.shape == arr_b.shape:
            diff = arr_b - arr_a

        c1, c2, c3 = st.columns(3)
        with c1:
            show_index_map(arr_a, f"{idx_name} ({year_a})", "RdYlGn" if idx_name == "NDVI" else "Blues" if idx_name == "NDWI" else "Greys")
        with c2:
            show_index_map(arr_b, f"{idx_name} ({year_b})", "RdYlGn" if idx_name == "NDVI" else "Blues" if idx_name == "NDWI" else "Greys")
        with c3:
            show_diff_map(diff, f"{idx_name} Change ({year_b} - {year_a})")

        if diff is not None:
            st.info(
                f"Mean change: {float(np.nanmean(diff)):+.4f} | "
                f"Increase pixels: {int(np.nansum(diff > 0))} | Decrease pixels: {int(np.nansum(diff < 0))}"
            )

with tabs[3]:
    st.subheader("Compare Predicted Maps")
    if len(pred_years) < 2:
        st.warning("Need at least two predicted years to compare.")
    else:
        c1, c2 = st.columns(2)
        py_a = c1.selectbox("Predicted Year A", pred_years, index=0, key="pred_cmp_a")
        py_b = c2.selectbox("Predicted Year B", pred_years, index=len(pred_years) - 1, key="pred_cmp_b")

        pa = read_class_raster(prediction_path(py_a))
        pb = read_class_raster(prediction_path(py_b))

        cc1, cc2 = st.columns(2)
        with cc1:
            show_pred_map(pa, f"Predicted ({py_a})")
        with cc2:
            show_pred_map(pb, f"Predicted ({py_b})")

        if pa is not None and pb is not None and pa.shape == pb.shape:
            changed = int(np.sum((pa != pb) & (pa != 255) & (pb != 255)))
            st.info(f"Changed pixels between {py_a} and {py_b}: {changed}")

with tabs[4]:
    st.subheader("Prediction Quality Notes")
    st.write(
        "No geospatial ML model can guarantee perfect prediction. "
        "Best practice is to validate against a held-out real year and report uncertainty."
    )
    st.write(
        "To improve accuracy further: add slope, distance-to-road, distance-to-existing-urban, "
        "population density, and zoning constraints as extra features."
    )


