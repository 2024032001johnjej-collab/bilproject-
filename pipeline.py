import os
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_DIR = "input"
OUTPUT_DIR = "output"
INDICES_DIR = os.path.join(OUTPUT_DIR, "indices_npy")
VIS_DIR = os.path.join(OUTPUT_DIR, "visual_predictions")

YEARS = [2013, 2016, 2019, 2022, 2025]
FUTURE_YEARS = [2030, 2035, 2040, 2045, 2050]

URBAN_NDBI_THRESHOLD = 0.1
WATER_NDWI_THRESHOLD = 0.2
URBAN_PROB_THRESHOLD = 0.5
ANNUAL_GROWTH_RATE = 0.004


def safe_index(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Safe index computation with NaN handling and divide-by-zero protection."""
    out = np.full(numerator.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-6)
    np.divide(numerator, denominator, out=out, where=valid)
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def year_from_name(file_name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", file_name)
    return int(match.group(0)) if match else None


def detect_band_positions(src: rasterio.io.DatasetReader) -> dict[str, int]:
    """
    Detect Green/Red/NIR/SWIR positions automatically.

    Priority:
    1) Use band descriptions when available.
    2) Fallback for common Landsat stack patterns.
    """
    descriptions = [d.lower().strip() if d else "" for d in src.descriptions]

    alias_map = {
        "green": ["green", "b3", "band3"],
        "red": ["red", "b4", "band4"],
        "nir": ["nir", "b5", "band5", "near infrared", "near_infrared"],
        "swir": ["swir", "swir1", "b6", "band6", "shortwave infrared"],
    }

    found: dict[str, int] = {}
    for idx, desc in enumerate(descriptions, start=1):
        if not desc:
            continue
        for key, aliases in alias_map.items():
            if key in found:
                continue
            if any(alias in desc for alias in aliases):
                found[key] = idx

    if all(k in found for k in ("green", "red", "nir", "swir")):
        return found

    if src.count >= 6:
        return {"green": 3, "red": 4, "nir": 5, "swir": 6}
    if src.count >= 5:
        return {"green": 2, "red": 3, "nir": 4, "swir": 5}

    raise ValueError(
        f"{src.name} has {src.count} bands. Need at least 5 bands (Blue, Green, Red, NIR, SWIR)."
    )


def load_images(input_dir: str = INPUT_DIR) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, Any]], int]:
    """STEP 1: Read TIFF images and extract Green/Red/NIR/SWIR bands."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input folder not found: {os.path.abspath(input_dir)}")

    files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith((".tif", ".tiff")))
    if not files:
        raise FileNotFoundError("No TIFF files found in input/.")

    data_by_year: dict[int, dict[str, np.ndarray]] = {}
    profile_by_year: dict[int, dict[str, Any]] = {}

    for file_name in files:
        year = year_from_name(file_name)
        if year is None:
            continue

        path = os.path.join(input_dir, file_name)
        with rasterio.open(path) as src:
            bands = detect_band_positions(src)
            green = src.read(bands["green"]).astype(np.float32)
            red = src.read(bands["red"]).astype(np.float32)
            nir = src.read(bands["nir"]).astype(np.float32)
            swir = src.read(bands["swir"]).astype(np.float32)

            nodata = src.nodata
            if nodata is not None:
                green[green == nodata] = np.nan
                red[red == nodata] = np.nan
                nir[nir == nodata] = np.nan
                swir[swir == nodata] = np.nan

            data_by_year[year] = {
                "green": green,
                "red": red,
                "nir": nir,
                "swir": swir,
            }
            profile_by_year[year] = src.profile.copy()

    if not data_by_year:
        raise ValueError("No valid year-based TIFFs were found in input/.")

    latest_year = max(data_by_year.keys())
    return dict(sorted(data_by_year.items())), profile_by_year, latest_year


def compute_density(index_arr: np.ndarray, valid_mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Compute neighborhood mean using valid-pixel weighted filtering."""
    cleaned = np.where(valid_mask, index_arr, 0.0).astype(np.float32)
    val = uniform_filter(cleaned, size=size, mode="nearest")
    wgt = uniform_filter(valid_mask.astype(np.float32), size=size, mode="nearest")

    out = np.full(index_arr.shape, np.nan, dtype=np.float32)
    np.divide(val, wgt, out=out, where=wgt > 0)
    return out


def compute_indices(data_by_year: dict[int, dict[str, np.ndarray]]) -> dict[int, dict[str, np.ndarray]]:
    """STEP 2 and STEP 3: Compute indices and neighborhood density features."""
    os.makedirs(INDICES_DIR, exist_ok=True)

    feature_by_year: dict[int, dict[str, np.ndarray]] = {}
    for year, bands in data_by_year.items():
        green = bands["green"]
        red = bands["red"]
        nir = bands["nir"]
        swir = bands["swir"]

        ndvi = safe_index(nir - red, nir + red)
        ndwi = safe_index(green - nir, green + nir)
        ndbi = safe_index(swir - nir, swir + nir)

        valid = np.isfinite(ndvi) & np.isfinite(ndwi) & np.isfinite(ndbi)
        built_up_density = compute_density(ndbi, valid, size=3)
        vegetation_density = compute_density(ndvi, valid, size=3)

        feature_by_year[year] = {
            "NDVI": ndvi,
            "NDWI": ndwi,
            "NDBI": ndbi,
            "BuiltUpDensity": built_up_density,
            "VegetationDensity": vegetation_density,
        }

        np.save(os.path.join(INDICES_DIR, f"NDVI_{year}.npy"), ndvi)
        np.save(os.path.join(INDICES_DIR, f"NDWI_{year}.npy"), ndwi)
        np.save(os.path.join(INDICES_DIR, f"NDBI_{year}.npy"), ndbi)
        np.save(os.path.join(INDICES_DIR, f"BuiltUpDensity_{year}.npy"), built_up_density)
        np.save(os.path.join(INDICES_DIR, f"VegetationDensity_{year}.npy"), vegetation_density)

    return feature_by_year


def prepare_dataset(feature_by_year: dict[int, dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """STEP 4: Build training matrix X and target y from year-to-year transitions."""
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    years = sorted(feature_by_year.keys())
    if len(years) < 2:
        raise ValueError("Need at least two years to build transition training samples.")

    for year, next_year in zip(years[:-1], years[1:]):
        f = feature_by_year[year]
        f_next = feature_by_year[next_year]
        ndvi = f["NDVI"]
        ndwi = f["NDWI"]
        ndbi = f["NDBI"]
        built = f["BuiltUpDensity"]
        veg = f["VegetationDensity"]

        urban = (f_next["NDBI"] > URBAN_NDBI_THRESHOLD).astype(np.uint8)

        stack = np.stack([ndvi, ndwi, ndbi, built, veg], axis=-1)
        valid = np.isfinite(stack).all(axis=-1)

        x_local = stack[valid]
        year_col = np.full((x_local.shape[0], 1), float(year), dtype=np.float32)
        x_local = np.hstack([x_local, year_col]).astype(np.float32)
        y_local = urban[valid].astype(np.uint8)

        x_parts.append(x_local)
        y_parts.append(y_local)

    if not x_parts:
        raise ValueError("No valid training samples were created after NaN filtering.")

    x = np.vstack(x_parts)
    y = np.hstack(y_parts)
    return x, y


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    max_train_samples: int = 400_000,
) -> tuple[Pipeline, np.ndarray, np.ndarray]:
    """STEP 5: Train RF model and report accuracy/confusion matrix."""
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    if max_train_samples is not None and x_train.shape[0] > max_train_samples:
        rng = np.random.default_rng(42)
        class0_idx = np.flatnonzero(y_train == 0)
        class1_idx = np.flatnonzero(y_train == 1)

        n1 = min(class1_idx.size, max_train_samples // 2)
        n0 = min(class0_idx.size, max_train_samples - n1)
        if n0 > 0 and n1 > 0:
            idx0 = rng.choice(class0_idx, size=n0, replace=False)
            idx1 = rng.choice(class1_idx, size=n1, replace=False)
            keep = np.concatenate([idx0, idx1])
            rng.shuffle(keep)
            x_train = x_train[keep]
            y_train = y_train[keep]
            print(f"Subsampled training set to {x_train.shape[0]} samples.")

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=80,
                    max_depth=20,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    return model, y_test, y_pred


def predict_future(
    model: Pipeline,
    latest_features: dict[str, np.ndarray],
    years: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """STEP 6: Predict urban probabilities and class maps with iterative CA-style updates."""
    ndvi_state = latest_features["NDVI"].copy()
    ndwi_state = latest_features["NDWI"].copy()
    ndbi_state = latest_features["NDBI"].copy()
    h, w = ndvi_state.shape

    valid_2d = np.isfinite(ndvi_state) & np.isfinite(ndwi_state) & np.isfinite(ndbi_state)
    urban_state = (ndbi_state > URBAN_NDBI_THRESHOLD) & valid_2d

    prob_maps: dict[int, np.ndarray] = {}
    class_maps: dict[int, np.ndarray] = {}

    for step_idx, year in enumerate(years):
        built_state = compute_density(ndbi_state, valid_2d, size=3)
        veg_state = compute_density(ndvi_state, valid_2d, size=3)

        base = np.stack([ndvi_state, ndwi_state, ndbi_state, built_state, veg_state], axis=-1).reshape(-1, 5)
        valid = np.isfinite(base).all(axis=1)

        year_col = np.full((base.shape[0], 1), float(year), dtype=np.float32)
        x_future = np.hstack([base, year_col]).astype(np.float32)

        prob_flat = np.zeros(base.shape[0], dtype=np.float32)
        if np.any(valid):
            prob_flat[valid] = model.predict_proba(x_future[valid])[:, 1]
        prob_map = prob_flat.reshape(h, w)

        # CA-style neighborhood pressure from current urban pattern.
        urban_ratio = uniform_filter(urban_state.astype(np.float32), size=3, mode="nearest")
        growth_score = 0.7 * prob_map + 0.3 * urban_ratio + (0.01 * step_idx)

        candidate_mask = (~urban_state) & valid_2d & (ndwi_state <= WATER_NDWI_THRESHOLD)
        candidate_count = int(np.sum(candidate_mask))

        new_urban = np.zeros_like(urban_state, dtype=bool)
        if candidate_count > 0:
            growth_count = max(1, int(candidate_count * ANNUAL_GROWTH_RATE))
            candidate_idx = np.flatnonzero(candidate_mask.ravel())
            candidate_scores = growth_score.ravel()[candidate_idx]
            growth_count = min(growth_count, candidate_idx.size)
            top_idx_local = np.argpartition(candidate_scores, -growth_count)[-growth_count:]
            selected_idx = candidate_idx[top_idx_local]
            new_urban.ravel()[selected_idx] = True

        urban_state = urban_state | new_urban

        classes = np.full((h, w), 1, dtype=np.uint8)
        classes[(ndwi_state > WATER_NDWI_THRESHOLD) & valid_2d] = 0
        classes[urban_state] = 2
        classes[~valid_2d] = 255

        # Update states so later years evolve rather than repeating the same map.
        ndbi_state[new_urban] = np.maximum(ndbi_state[new_urban], 0.2)
        ndbi_state[urban_state & valid_2d] = np.clip(ndbi_state[urban_state & valid_2d] + 0.01, -1.0, 1.0)
        ndvi_state[urban_state & valid_2d] = np.clip(ndvi_state[urban_state & valid_2d] - 0.01, -1.0, 1.0)
        ndvi_state[(~urban_state) & valid_2d] = np.clip(ndvi_state[(~urban_state) & valid_2d] + 0.002, -1.0, 1.0)

        prob_maps[year] = prob_map
        class_maps[year] = classes

    return prob_maps, class_maps


def save_raster(output_path: str, arr: np.ndarray, profile: dict[str, Any], nodata: int = 255) -> None:
    """Write single-band raster preserving geospatial metadata."""
    out_profile = profile.copy()
    out_profile.update(
        count=1,
        dtype=rasterio.uint8,
        nodata=nodata,
        compress="lzw",
    )

    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(arr.astype(np.uint8), 1)


def visualize_maps(class_maps: dict[int, np.ndarray], output_dir: str = OUTPUT_DIR) -> pd.DataFrame:
    """STEP 8: Save prediction maps and urban growth trend graphs."""
    os.makedirs(VIS_DIR, exist_ok=True)

    years = sorted(class_maps.keys())
    stats_records: list[dict[str, float]] = []

    cmap = ListedColormap(["#1f78b4", "#33a02c", "#e31a1c", "#000000"])

    for year in years:
        arr = class_maps[year]
        valid = arr != 255
        total = int(np.sum(valid)) if np.any(valid) else 1

        water = int(np.sum((arr == 0) & valid))
        veg = int(np.sum((arr == 1) & valid))
        urban = int(np.sum((arr == 2) & valid))

        stats_records.append(
            {
                "Year": year,
                "WaterPct": (water / total) * 100.0,
                "VegetationPct": (veg / total) * 100.0,
                "UrbanPct": (urban / total) * 100.0,
            }
        )

        disp = arr.copy()
        disp[disp == 255] = 3

        fig, ax = plt.subplots(figsize=(7.5, 6))
        ax.imshow(disp, cmap=cmap, vmin=0, vmax=3)
        ax.set_title(f"Predicted Land-Use {year}")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(VIS_DIR, f"prediction_map_{year}.png"), dpi=160)
        plt.close(fig)

    stats_df = pd.DataFrame(stats_records).sort_values("Year")
    stats_csv = os.path.join(output_dir, "urban_growth_trend.csv")
    stats_df.to_csv(stats_csv, index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(stats_df["Year"], stats_df["UrbanPct"], marker="o", color="#e31a1c", linewidth=2)
    ax.set_title("Urban Growth Trend (Predicted)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Urban Area (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(VIS_DIR, "urban_growth_trend.png"), dpi=160)
    plt.close(fig)

    return stats_df


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("STEP 1 - Loading images...")
    data_by_year, profiles, latest_year = load_images(INPUT_DIR)

    print("STEP 2/3 - Computing indices and neighborhood features...")
    feature_by_year = compute_indices(data_by_year)

    print("STEP 4 - Preparing dataset...")
    x, y = prepare_dataset(feature_by_year)
    print(f"Dataset -> X: {x.shape}, y: {y.shape}")

    print("STEP 5 - Training model...")
    model, _, _ = train_model(x, y)

    print("STEP 6 - Predicting future years...")
    latest_features = feature_by_year[latest_year]
    _, class_maps = predict_future(model, latest_features, FUTURE_YEARS)

    print("STEP 7 - Saving raster maps...")
    ref_profile = profiles[latest_year]
    for year in FUTURE_YEARS:
        out_path = os.path.join(OUTPUT_DIR, f"predicted_{year}.tif")
        save_raster(out_path, class_maps[year], ref_profile)
        print(f"Saved {out_path}")

    print("STEP 8 - Creating map visuals and trend graph...")
    stats_df = visualize_maps(class_maps, OUTPUT_DIR)
    print("Urban area percentages:")
    print(stats_df[["Year", "UrbanPct"]].to_string(index=False))
    print("Pipeline complete.")


if __name__ == "__main__":
    main()