import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_OPTIONS = ["NDVI", "NDWI", "NDBI"]
PREDICTION_YEARS = [2030, 2035, 2040, 2045, 2050]
INDEX_THRESHOLD = 0.0
URBAN_THRESHOLD = 0.1


def resolve_path(*parts: str) -> str:
    return os.path.join(BASE_DIR, *parts)


def first_existing_path(*paths: str) -> str:
    for path in paths:
        if os.path.exists(path):
            return path
    return ""


def projection_image_path(year: int) -> str:
    return first_existing_path(
        resolve_path(f"predicted_{year}.png"),
        resolve_path("output", f"predicted_{year}.png"),
        resolve_path(f"predicted_{year}.tif"),
        resolve_path("output", f"predicted_{year}.tif"),
    )


def index_raster_path(index_name: str, year: int) -> str:
    return resolve_path("output", index_name, f"{index_name}_{year}.tif")


def projection_raster_path(year: int) -> str:
    return first_existing_path(
        resolve_path(f"predicted_{year}.tif"),
        resolve_path("output", f"predicted_{year}.tif"),
    )

st.set_page_config(
    page_title="Mumbai Land Use Prediction",
    page_icon=":world_map:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark cinematic presentation
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Oswald:wght@500;600;700&display=swap');

    :root {
        --bg-base: #05070d;
        --bg-panel: rgba(12, 16, 29, 0.88);
        --bg-elevated: rgba(15, 22, 37, 0.88);
        --stroke: rgba(148, 163, 184, 0.26);
        --text-main: #f8fafc;
        --text-soft: #cbd5e1;
        --text-muted: #94a3b8;
        --accent: #f97316;
        --accent-soft: #fb923c;
        --positive: #34d399;
        --negative: #fb7185;
    }

    .stApp {
        background-color: var(--bg-base);
        background-image:
            radial-gradient(circle at 8% 8%, rgba(249, 115, 22, 0.16), transparent 30%),
            radial-gradient(circle at 88% 14%, rgba(56, 189, 248, 0.14), transparent 28%),
            radial-gradient(circle at 75% 85%, rgba(236, 72, 153, 0.12), transparent 34%),
            linear-gradient(180deg, #04060b 0%, #080c17 42%, #0a1220 100%);
        color: var(--text-main);
        font-family: 'Sora', sans-serif;
        animation: bgShift 14s ease-in-out infinite alternate;
    }

    header[data-testid="stHeader"] { background: transparent !important; }

    .glass-card {
        background: var(--bg-panel);
        border: 1px solid var(--stroke);
        border-radius: 14px;
        padding: 1.05rem 1.1rem;
        margin-bottom: 1rem;
        box-shadow: 0 14px 28px rgba(0, 0, 0, 0.35);
        transition: transform 0.2s ease, border-color 0.2s ease;
        animation: fadeUp 0.55s ease both;
    }

    .glass-card:hover {
        transform: translateY(-3px);
        border-color: rgba(251, 146, 60, 0.52);
    }

    .hero-section {
        background:
            linear-gradient(130deg, rgba(10, 13, 25, 0.9) 0%, rgba(25, 17, 34, 0.86) 100%),
            radial-gradient(circle at 92% 18%, rgba(249, 115, 22, 0.2), transparent 38%);
        border: 1px solid var(--stroke);
        padding: 1.4rem 1.5rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 24px 48px rgba(0, 0, 0, 0.42);
        position: relative;
        overflow: hidden;
        animation: heroIn 0.7s ease both;
    }

    .hero-section::after {
        content: "";
        position: absolute;
        right: -60px;
        top: -70px;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(249, 115, 22, 0.35) 0%, rgba(249, 115, 22, 0) 70%);
        animation: orbFloat 6.5s ease-in-out infinite;
        pointer-events: none;
    }

    .hero-kicker {
        color: var(--accent);
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .hero-section h1 {
        font-family: 'Oswald', sans-serif;
        font-size: 2.1rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        margin: 0;
        color: var(--text-main);
    }

    .hero-section p {
        font-size: 0.94rem;
        margin: 0.4rem 0 0 0;
        color: var(--text-soft);
        max-width: 58rem;
    }

    .meta-strip {
        border: 1px solid var(--stroke);
        background: var(--bg-panel);
        border-radius: 12px;
        margin-bottom: 0.9rem;
        padding: 0.55rem 0.8rem;
        color: var(--text-soft);
        font-size: 0.82rem;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
        animation: fadeUp 0.65s ease both;
    }

    .pulse-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 999px;
        margin-right: 0.4rem;
        vertical-align: middle;
        background: var(--accent-soft);
        box-shadow: 0 0 0 rgba(251, 146, 60, 0.5);
        animation: pulse 1.8s infinite;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.62rem;
        border: 1px solid var(--stroke);
        border-radius: 999px;
        background: rgba(15, 22, 37, 0.82);
        margin-right: 0.35rem;
        margin-top: 0.15rem;
        font-size: 0.74rem;
        color: var(--text-soft);
    }

    .metric-label {
        color: var(--text-soft);
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .metric-value {
        color: var(--text-main);
        font-size: 1.62rem;
        font-weight: 600;
        margin-top: 0.2rem;
    }

    .delta-up { color: var(--positive); }
    .delta-down { color: var(--negative); }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #080b15 0%, #0c1324 100%) !important;
        border-right: 1px solid var(--stroke);
    }

    [data-testid="stSidebar"] > div:first-child { background: transparent; }
    [data-testid="stSidebar"] * { color: #dbe7f6; }

    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [role="slider"] {
        background-color: var(--accent-soft);
        border: 2px solid #ffffff;
        box-shadow: 0 0 0 3px rgba(251, 146, 60, 0.2);
    }

    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div {
        background: linear-gradient(90deg, var(--accent) 0%, var(--accent-soft) 100%);
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.01em;
        color: #f8fafc;
    }

    .sidebar-brand .icon {
        width: 2rem;
        height: 2rem;
        border-radius: 8px;
        display: grid;
        place-items: center;
        background: linear-gradient(140deg, rgba(249, 115, 22, 0.28), rgba(56, 189, 248, 0.18));
        border: 1px solid rgba(251, 146, 60, 0.35);
        color: #ffe9dc;
        font-weight: 800;
    }

    .sidebar-note {
        background: rgba(11, 16, 29, 0.9);
        border: 1px solid var(--stroke);
        border-radius: 12px;
        padding: 0.95rem;
        line-height: 1.6;
        color: #cbd5e1;
    }

    .panel-title {
        margin: 0.1rem 0 0.65rem 0;
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #f8fafc;
    }

    .section-card {
        background: var(--bg-elevated);
        border: 1px solid var(--stroke);
        border-radius: 14px;
        padding: 0.95rem 1rem 0.45rem 1rem;
        box-shadow: 0 12px 26px rgba(0, 0, 0, 0.32);
        animation: fadeUp 0.7s ease both;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
        border-bottom: 1px solid var(--stroke);
    }

    .stTabs [data-baseweb="tab"] {
        height: 40px;
        white-space: nowrap;
        background-color: rgba(13, 20, 36, 0.9);
        border-radius: 8px 8px 0 0;
        color: #cbd5e1;
        border: 1px solid var(--stroke);
        border-bottom: none;
        padding: 0 16px;
        min-width: 92px;
        font-size: 0.86rem;
        font-weight: 700;
        line-height: 1;
        transition: transform 0.18s ease, border-color 0.18s ease, color 0.18s ease;
    }

    .stTabs [data-baseweb="tab"]:hover {
        transform: translateY(-2px);
        border-color: rgba(251, 146, 60, 0.45);
        color: #f8fafc;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, rgba(249, 115, 22, 0.22), rgba(236, 72, 153, 0.2)) !important;
        color: #f8fafc !important;
        border-color: rgba(251, 146, 60, 0.5);
    }

    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] p,
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricValue"] {
        color: #e5edf8 !important;
    }

    div[role="radiogroup"] > label {
        border: 1px solid var(--stroke);
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
        background: rgba(13, 20, 36, 0.82);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }

    div[role="radiogroup"] > label:hover {
        transform: translateY(-1px);
        border-color: rgba(251, 146, 60, 0.5);
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--text-soft) !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
    }

    .block-container {
        padding-top: 0.65rem;
        max-width: 1360px;
    }

    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(9px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes heroIn {
        from { opacity: 0; transform: translateY(10px) scale(0.995); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }

    @keyframes orbFloat {
        0%, 100% { transform: translate(0, 0); }
        50% { transform: translate(-10px, 12px); }
    }

    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(251, 146, 60, 0.55); }
        70% { box-shadow: 0 0 0 8px rgba(251, 146, 60, 0); }
        100% { box-shadow: 0 0 0 0 rgba(251, 146, 60, 0); }
    }

    @keyframes bgShift {
        from { background-position: 0% 0%, 100% 0%, 80% 100%, 0% 0%; }
        to { background-position: 10% 5%, 90% 8%, 74% 95%, 0% 0%; }
    }

    @media (prefers-reduced-motion: reduce) {
        .stApp,
        .glass-card,
        .hero-section,
        .meta-strip,
        .section-card,
        .pulse-dot,
        .hero-section::after {
            animation: none !important;
        }
        .stTabs [data-baseweb="tab"],
        div[role="radiogroup"] > label {
            transition: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_ndvi_data(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        data = pd.read_csv(path)
        return data.sort_values("Year")
    return pd.DataFrame()


def extract_year_from_name(file_name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", file_name)
    return int(match.group(0)) if match else None


def get_available_analysis_years() -> list[int]:
    years_by_index: list[set[int]] = []
    for index_name in INDEX_OPTIONS:
        folder = resolve_path("output", index_name)
        if not os.path.isdir(folder):
            continue
        years: set[int] = set()
        for file_name in os.listdir(folder):
            if not file_name.lower().endswith((".tif", ".tiff")):
                continue
            year = extract_year_from_name(file_name)
            if year is not None:
                years.add(year)
        if years:
            years_by_index.append(years)

    if not years_by_index:
        return []
    common = set.intersection(*years_by_index)
    return sorted(common)


@st.cache_data(show_spinner=False)
def load_index_timeseries(index_name: str) -> pd.DataFrame:
    csv_path = resolve_path(f"{index_name.lower()}_timeseries.csv")
    if os.path.exists(csv_path):
        data = pd.read_csv(csv_path)
        if "Year" not in data.columns:
            return pd.DataFrame()

        value_col = index_name if index_name in data.columns else None
        if value_col is None:
            numeric_cols = [c for c in data.columns if c != "Year"]
            if numeric_cols:
                value_col = numeric_cols[0]

        if value_col:
            out = data[["Year", value_col]].rename(columns={value_col: "Value"})
            out["Year"] = pd.to_numeric(out["Year"], errors="coerce")
            out["Value"] = pd.to_numeric(out["Value"], errors="coerce")
            out = out.dropna(subset=["Year", "Value"]).sort_values("Year")
            return out

    raster_dir = resolve_path("output", index_name)
    if not os.path.isdir(raster_dir):
        return pd.DataFrame()

    try:
        import rasterio
    except Exception:
        return pd.DataFrame()

    records: list[dict[str, float]] = []
    for file_name in os.listdir(raster_dir):
        if not file_name.lower().endswith((".tif", ".tiff")):
            continue
        year = extract_year_from_name(file_name)
        if year is None:
            continue

        file_path = os.path.join(raster_dir, file_name)
        try:
            with rasterio.open(file_path) as src:
                arr = src.read(1).astype("float32")
                nodata = src.nodata
                if nodata is not None:
                    arr[arr == nodata] = np.nan
                value = float(np.nanmean(arr))
                if np.isnan(value):
                    continue
                records.append({"Year": year, "Value": value})
        except Exception:
            continue

    if not records:
        return pd.DataFrame()

    out = pd.DataFrame(records).sort_values("Year")
    out = out.groupby("Year", as_index=False)["Value"].mean()
    return out


@st.cache_data(show_spinner=False)
def load_index_coverage_timeseries(index_name: str, threshold: float = INDEX_THRESHOLD) -> pd.DataFrame:
    folder = resolve_path("output", index_name)
    if not os.path.isdir(folder):
        return pd.DataFrame()

    years: list[int] = []
    for file_name in os.listdir(folder):
        if not file_name.lower().endswith((".tif", ".tiff")):
            continue
        year = extract_year_from_name(file_name)
        if year is not None:
            years.append(year)

    if not years:
        return pd.DataFrame()

    records: list[dict[str, float]] = []
    for year in sorted(set(years)):
        coverage = compute_index_coverage(index_name, year, threshold)
        if np.isfinite(coverage):
            records.append({"Year": year, "Value": coverage})

    return pd.DataFrame(records)


def index_image_path(index_name: str, year: int) -> str:
    return resolve_path("visual", index_name, f"{index_name}_{year}.png")


@st.cache_data(show_spinner=False)
def load_raster_array(path: str) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    try:
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read(1).astype("float32")
            nodata = src.nodata
            if nodata is not None:
                arr[arr == nodata] = np.nan
            return arr
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def compute_index_coverage(index_name: str, year: int, threshold: float = INDEX_THRESHOLD) -> float:
    arr = load_raster_array(index_raster_path(index_name, year))
    if arr is None:
        return float("nan")

    valid = np.isfinite(arr)
    if not np.any(valid):
        return float("nan")

    return float(((arr[valid] > threshold).sum() / valid.sum()) * 100.0)


def show_image_with_container(path: str, caption: str) -> None:
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.warning(f"Map data for {caption} is currently being processed or missing.")


def show_index_map(index_name: str, year: int, caption: str) -> None:
    png_path = index_image_path(index_name, year)
    if os.path.exists(png_path):
        st.image(png_path, caption=caption, width="stretch")
        return

    tif_path = index_raster_path(index_name, year)
    arr = load_raster_array(tif_path)
    if arr is None:
        st.warning(f"Map data for {caption} is currently being processed or missing.")
        return

    colorscale = {
        "NDVI": "RdYlGn",
        "NDWI": "Blues",
        "NDBI": "Greys",
    }.get(index_name, "Viridis")

    fig = px.imshow(
        arr,
        color_continuous_scale=colorscale,
        zmin=-1,
        zmax=1,
        aspect="equal",
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=30, b=0),
        title=caption,
        font_color="#f8fafc",
        title_font=dict(size=18, color="#f8fafc"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_colorbar=dict(title=index_name),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(fig, width="stretch")


def show_projection_change_map(year: int, base_year: int = 2025) -> None:
    prediction_path = projection_raster_path(year)
    prediction = load_raster_array(prediction_path)
    if prediction is None:
        show_image_with_container(projection_image_path(year), f"Predicted Urban Map {year}")
        return

    base_ndbi = load_raster_array(index_raster_path("NDBI", base_year))
    predicted_urban = prediction > 0.5

    if base_ndbi is None or base_ndbi.shape != predicted_urban.shape:
        fig = px.imshow(predicted_urban.astype(np.uint8), color_continuous_scale="gray", zmin=0, zmax=1)
        fig.update_layout(
            title=f"Predicted Urban Map {year}",
            margin=dict(l=0, r=0, t=35, b=0),
            font_color="#f8fafc",
            title_font=dict(size=18, color="#f8fafc"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        st.plotly_chart(fig, width="stretch")
        return

    valid_mask = np.isfinite(base_ndbi)
    base_urban = (base_ndbi > URBAN_THRESHOLD) & valid_mask
    predicted_urban_valid = predicted_urban & valid_mask
    new_growth = (~base_urban) & predicted_urban_valid

    # Class IDs: 0=no-data, 1=non-urban, 2=existing urban, 3=new urban
    classes = np.zeros_like(predicted_urban, dtype=np.uint8)
    classes[valid_mask] = 1
    classes[base_urban] = 2
    classes[new_growth] = 3

    scale = [
        [0.0, "#0b1220"],
        [0.24, "#0b1220"],
        [0.25, "#1e293b"],
        [0.49, "#1e293b"],
        [0.5, "#94a3b8"],
        [0.74, "#94a3b8"],
        [0.75, "#f59e0b"],
        [1.0, "#f59e0b"],
    ]

    fig = px.imshow(classes, color_continuous_scale=scale, zmin=0, zmax=3)
    fig.update_layout(
        title=f"Urban Growth {year} (orange = new)",
        margin=dict(l=0, r=0, t=40, b=0),
        font_color="#f8fafc",
        title_font=dict(size=18, color="#f8fafc"),
        title_x=0.02,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    valid_area = valid_mask.sum()
    new_growth_pct = float(new_growth.sum() / valid_area * 100.0) if valid_area else 0.0
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        f"""
        <div style="display:flex;flex-wrap:wrap;gap:14px 18px;margin:0.2rem 0 0.35rem 0;font-size:0.92rem;color:#cbd5e1;">
            <span style="display:flex;align-items:center;gap:8px;"><span style="width:12px;height:12px;border-radius:2px;background:#0b1220;border:1px solid rgba(148,163,184,0.45);"></span>No-data / masked</span>
            <span style="display:flex;align-items:center;gap:8px;"><span style="width:12px;height:12px;border-radius:2px;background:#1e293b;border:1px solid rgba(148,163,184,0.45);"></span>Non-urban (incl. water/vegetation/open land)</span>
            <span style="display:flex;align-items:center;gap:8px;"><span style="width:12px;height:12px;border-radius:2px;background:#94a3b8;border:1px solid rgba(148,163,184,0.45);"></span>Existing urban ({base_year})</span>
            <span style="display:flex;align-items:center;gap:8px;"><span style="width:12px;height:12px;border-radius:2px;background:#f59e0b;border:1px solid rgba(148,163,184,0.45);"></span>New urban by {year}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"New urban growth compared to {base_year}: {new_growth_pct:.2f}% of valid area")


# Hero Section
st.markdown(
    f"""
    <div class="hero-section">
        <div class="hero-kicker">Land Use Analysis System</div>
        <h1>Mumbai Land Use Analysis</h1>
        <p>Map-based monitoring of NDVI, NDWI, and NDBI for 2013-2025 with projected urban expansion for 2030-2050.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Data Loading
index_options = INDEX_OPTIONS
index_labels = {
    "NDVI": "NDVI (Vegetation)",
    "NDWI": "NDWI (Water)",
    "NDBI": "NDBI (Built-up)",
}
series_by_index = {idx: load_index_coverage_timeseries(idx) for idx in index_options}
available_years = get_available_analysis_years()
year_span = f"{available_years[0]}-{available_years[-1]}" if available_years else "No shared years"
st.markdown(
    f"""
    <div class="meta-strip">
        Coverage Window: {year_span} | Forecast Horizons: {len(PREDICTION_YEARS)} | Indices: {", ".join(index_options)}
    </div>
    <div>
        <span class="status-pill"><span class="pulse-dot"></span>Live Dashboard</span>
        <span class="status-pill">NDVI/NDWI/NDBI Layers</span>
        <span class="status-pill">CA + ML Projection</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar UI
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="icon">LU</div>
            <div>Land Use Monitor</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<h2 class="panel-title">Settings</h2>', unsafe_allow_html=True)
    if available_years:
        selected_year = st.select_slider(
            "Analysis Year",
            options=available_years,
            value=available_years[-1],
        )
    else:
        selected_year = st.number_input("Analysis Year", value=2025, step=1)
    st.divider()
    st.markdown(
        """
        <div class="sidebar-note">
            The dashboard visualizes NDVI (Vegetation), NDWI (Water), and NDBI (Built-up)
            indices derived from satellite imagery.
        </div>
        """,
        unsafe_allow_html=True,
    )

selected_index = st.radio(
    "Index",
    options=index_options,
    format_func=lambda item: index_labels[item],
    horizontal=True,
)
selected_series = series_by_index.get(selected_index, pd.DataFrame())

# Metrics Display
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f'<div class="glass-card"><div class="metric-label">Target Year</div><div class="metric-value">{selected_year}</div></div>', unsafe_allow_html=True)

if available_years:
    selected_year_int = int(selected_year)
    current_coverage = compute_index_coverage(selected_index, selected_year_int)
    if selected_year_int in available_years:
        year_pos = available_years.index(selected_year_int)
    else:
        year_pos = len(available_years) - 1
    prev_year = available_years[year_pos - 1] if year_pos > 0 else None
    prev_coverage = compute_index_coverage(selected_index, prev_year) if prev_year else float("nan")
    delta = current_coverage - prev_coverage if np.isfinite(prev_coverage) else float("nan")
    delta_class = "delta-up" if (np.isfinite(delta) and delta >= 0) else "delta-down"

    with m2:
        value = str(prev_year) if prev_year else "N/A"
        st.markdown(f'<div class="glass-card"><div class="metric-label">Comparison Year</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
    with m3:
         metric_val = f"{current_coverage:.2f}%" if np.isfinite(current_coverage) else "N/A"
         st.markdown(f'<div class="glass-card"><div class="metric-label">{selected_index} Area > 0</div><div class="metric-value">{metric_val}</div></div>', unsafe_allow_html=True)
    with m4:
         delta_text = f"{delta:+.2f}%" if np.isfinite(delta) else "N/A"
         st.markdown(f'<div class="glass-card"><div class="metric-label">Change vs Prev</div><div class="metric-value {delta_class}">{delta_text}</div></div>', unsafe_allow_html=True)
else:
    for col in [m2, m3, m4]:
        with col:
            st.markdown('<div class="glass-card"><div class="metric-label">Status</div><div class="metric-value">N/A</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main Content Tabs
col_main, col_sidebar = st.columns([2, 1], gap="large")

with col_main:
    st.subheader("Geospatial Index Maps")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    captions = {
        "NDVI": "Vegetation Density",
        "NDWI": "Water Content",
        "NDBI": "Built-up Index",
    }
    show_index_map(
        selected_index,
        int(selected_year),
        f"{selected_index} - {captions[selected_index]} ({selected_year})",
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col_sidebar:
    st.subheader("Trend Analysis")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    if not selected_series.empty:
        fig = px.line(selected_series, x="Year", y="Value", markers=True)
        fig.update_traces(
            line_color="#fb923c",
            line_width=2.8,
            line_shape="linear",
            marker=dict(size=7, color="#fb923c", line=dict(width=1.0, color="#0b1220")),
        )
        fig.update_layout(
            title=f"{selected_index} Coverage Trend (% area > 0)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#f8fafc",
            margin=dict(l=0, r=0, t=34, b=4),
            height=320,
            xaxis=dict(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.18)",
                tickmode="linear",
                title="Year",
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="rgba(148,163,184,0.2)",
                zeroline=False,
                title="Coverage %",
            ),
        )
        fig.add_vline(x=int(selected_year), line_dash="dot", line_color="rgba(251,146,60,0.45)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info(f"{selected_index} timeseries data not found.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("Future Projections (2030, 2035, 2040, 2045, 2050)")
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    projection_tabs = st.tabs([str(year) for year in PREDICTION_YEARS])
    for year, tab in zip(PREDICTION_YEARS, projection_tabs):
        with tab:
            show_projection_change_map(year, base_year=2025)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #94a3b8; font-size: 0.8rem; padding: 20px;">
        Mumbai Land Use Change Dashboard | Built with Streamlit and Geo-Spatial Analysis
    </div>
    """, 
    unsafe_allow_html=True
)


