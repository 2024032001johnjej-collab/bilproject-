import os
import re
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_DIR = "input"
OUTPUT_DIR = "output"
PREDICTION_YEARS = [2030, 2035, 2040, 2045, 2050]
URBAN_THRESHOLD_NDBI = 0.1
URBAN_PROB_THRESHOLD = 0.5


@dataclass
class YearData:
    year: int
    indices: dict[str, np.ndarray]


def safe_index(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Compute a safe normalized difference index with NaN handling."""
    out = np.full(numerator.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-6)
    np.divide(numerator, denominator, out=out, where=valid)
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def year_from_filename(file_name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", file_name)
    return int(match.group(0)) if match else None


def detect_band_map(src: rasterio.io.DatasetReader) -> dict[str, int]:
    """
    Select Landsat-like band positions.
    Supports common 5-band stack (Blue, Green, Red, NIR, SWIR) and
    common 6+ band stack where Green, Red, NIR, SWIR1 are 3, 4, 5, 6.
    """
    if src.count >= 6:
        return {"green": 3, "red": 4, "nir": 5, "swir": 6}
    if src.count >= 5:
        return {"green": 2, "red": 3, "nir": 4, "swir": 5}
    raise ValueError(
        f"File {src.name} has {src.count} bands. Need at least 5 for Green/Red/NIR/SWIR."
    )


def load_images(input_dir: str = INPUT_DIR) -> dict[int, dict[str, np.ndarray]]:
    """Load required bands for each yearly TIFF."""
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input folder not found: {os.path.abspath(input_dir)}")

    image_files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(".tif"))
    if not image_files:
        raise FileNotFoundError(f"No .tif files found in: {os.path.abspath(input_dir)}")

    band_data: dict[int, dict[str, np.ndarray]] = {}
    for name in image_files:
        year = year_from_filename(name)
        if year is None:
            continue

        path = os.path.join(input_dir, name)
        with rasterio.open(path) as src:
            band_map = detect_band_map(src)
            green = src.read(band_map["green"]).astype(np.float32)
            red = src.read(band_map["red"]).astype(np.float32)
            nir = src.read(band_map["nir"]).astype(np.float32)
            swir = src.read(band_map["swir"]).astype(np.float32)

        band_data[year] = {"green": green, "red": red, "nir": nir, "swir": swir}

    if not band_data:
        raise ValueError("No valid year-tagged TIFF files were loaded.")

    return dict(sorted(band_data.items()))


def compute_indices(
    band_data: dict[int, dict[str, np.ndarray]],
    output_dir: str = OUTPUT_DIR,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute NDVI, NDWI, NDBI and save as .npy arrays."""
    indices_dir = os.path.join(output_dir, "indices_npy")
    os.makedirs(indices_dir, exist_ok=True)

    indices_by_year: dict[int, dict[str, np.ndarray]] = {}
    for year, bands in band_data.items():
        green = bands["green"]
        red = bands["red"]
        nir = bands["nir"]
        swir = bands["swir"]

        ndvi = safe_index(nir - red, nir + red)
        ndwi = safe_index(green - nir, green + nir)
        ndbi = safe_index(swir - nir, swir + nir)

        indices_by_year[year] = {"NDVI": ndvi, "NDWI": ndwi, "NDBI": ndbi}

        np.save(os.path.join(indices_dir, f"NDVI_{year}.npy"), ndvi)
        np.save(os.path.join(indices_dir, f"NDWI_{year}.npy"), ndwi)
        np.save(os.path.join(indices_dir, f"NDBI_{year}.npy"), ndbi)

    return indices_by_year


def prepare_dataset(
    indices_by_year: dict[int, dict[str, np.ndarray]],
    threshold: float = URBAN_THRESHOLD_NDBI,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build pixel-level samples with features [NDVI, NDWI, NDBI, Year].
    Target uses NDBI threshold from the next available year.
    """
    years = sorted(indices_by_year.keys())
    if len(years) < 2:
        raise ValueError("Need at least two years of indices to prepare training data.")

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for current_year, next_year in zip(years[:-1], years[1:]):
        current = indices_by_year[current_year]
        next_data = indices_by_year[next_year]

        ndvi = current["NDVI"]
        ndwi = current["NDWI"]
        ndbi = current["NDBI"]
        target_urban = (next_data["NDBI"] > threshold).astype(np.uint8)

        if ndvi.shape != ndwi.shape or ndvi.shape != ndbi.shape or ndvi.shape != target_urban.shape:
            raise ValueError(f"Raster shape mismatch between years {current_year} and {next_year}.")

        feature_stack = np.stack([ndvi, ndwi, ndbi], axis=-1)
        valid_mask = np.isfinite(feature_stack).all(axis=-1)

        valid_features = feature_stack[valid_mask]
        valid_year = np.full((valid_features.shape[0], 1), current_year, dtype=np.float32)
        valid_x = np.hstack([valid_features, valid_year]).astype(np.float32)
        valid_y = target_urban[valid_mask].astype(np.uint8)

        x_parts.append(valid_x)
        y_parts.append(valid_y)

    x = np.vstack(x_parts)
    y = np.hstack(y_parts)
    return x, y


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    model_type: str = "rf",
    random_state: int = 42,
    max_train_samples: int = 400_000,
) -> tuple[Pipeline, np.ndarray, np.ndarray, np.ndarray]:
    """Train model with normalization and return predictions on test split."""
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    if max_train_samples is not None and x_train.shape[0] > max_train_samples:
        # Subsample training set to keep runtime/memory stable on large rasters.
        rng = np.random.default_rng(random_state)
        class0_idx = np.flatnonzero(y_train == 0)
        class1_idx = np.flatnonzero(y_train == 1)

        n1 = min(class1_idx.size, max_train_samples // 2)
        n0 = min(class0_idx.size, max_train_samples - n1)

        if n0 > 0 and n1 > 0:
            chosen0 = rng.choice(class0_idx, size=n0, replace=False)
            chosen1 = rng.choice(class1_idx, size=n1, replace=False)
            keep = np.concatenate([chosen0, chosen1])
            rng.shuffle(keep)
            x_train = x_train[keep]
            y_train = y_train[keep]

        print(
            "Subsampled training data to "
            f"{x_train.shape[0]} samples for efficient model fitting."
        )

    if model_type.lower() == "mlp":
        from sklearn.neural_network import MLPClassifier

        estimator = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=60,
            random_state=random_state,
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=120,
            max_depth=18,
            n_jobs=-1,
            random_state=random_state,
            class_weight="balanced_subsample",
        )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("estimator", estimator),
    ])

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", cm)

    return model, y_test, y_pred, cm


def predict_future(
    model: Pipeline,
    latest_indices: dict[str, np.ndarray],
    prediction_years: list[int] | None = None,
    prob_threshold: float = URBAN_PROB_THRESHOLD,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """
    Predict future urban probability and class maps using latest indices.
    Returns (probability_maps, class_maps) keyed by year.
    Class map codes: 0=water, 1=vegetation, 2=urban.
    """
    if prediction_years is None:
        prediction_years = PREDICTION_YEARS

    ndvi = latest_indices["NDVI"]
    ndwi = latest_indices["NDWI"]
    ndbi = latest_indices["NDBI"]
    shape = ndvi.shape

    valid_mask_2d = np.isfinite(ndvi) & np.isfinite(ndwi) & np.isfinite(ndbi)
    flat_valid = valid_mask_2d.ravel()

    base = np.stack([ndvi, ndwi, ndbi], axis=-1).reshape(-1, 3)

    prob_maps: dict[int, np.ndarray] = {}
    class_maps: dict[int, np.ndarray] = {}

    for year in prediction_years:
        year_col = np.full((base.shape[0], 1), year, dtype=np.float32)
        x_future = np.hstack([base, year_col]).astype(np.float32)

        probs_flat = np.zeros(base.shape[0], dtype=np.float32)
        if np.any(flat_valid):
            probs_flat[flat_valid] = model.predict_proba(x_future[flat_valid])[:, 1]

        probs = probs_flat.reshape(shape)

        classes = np.full(shape, 1, dtype=np.uint8)
        classes[ndwi > 0.2] = 0
        classes[probs >= prob_threshold] = 2
        classes[~valid_mask_2d] = 255

        prob_maps[year] = probs
        class_maps[year] = classes

    return prob_maps, class_maps


def save_raster(
    output_path: str,
    array: np.ndarray,
    reference_profile: dict,
    dtype: str,
    nodata: float | int | None = None,
) -> None:
    """Save a single-band raster preserving geospatial metadata."""
    profile = reference_profile.copy()
    profile.update(count=1, dtype=dtype, compress="lzw")
    if nodata is not None:
        profile.update(nodata=nodata)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array, 1)


def visualize_maps(
    class_maps: dict[int, np.ndarray],
    prob_maps: dict[int, np.ndarray],
    output_dir: str = OUTPUT_DIR,
) -> None:
    """Plot class maps and urban growth trend chart."""
    vis_dir = os.path.join(output_dir, "visual_predictions")
    os.makedirs(vis_dir, exist_ok=True)

    cmap = ListedColormap(["#1f78b4", "#33a02c", "#e31a1c", "#000000"])
    years = sorted(class_maps.keys())
    urban_share = []

    for year in years:
        classes = class_maps[year]
        probs = prob_maps[year]

        valid = classes != 255
        urban_pixels = np.sum((classes == 2) & valid)
        valid_pixels = np.sum(valid)
        urban_share.append(100.0 * urban_pixels / max(valid_pixels, 1))

        display = classes.copy()
        display[display == 255] = 3

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].imshow(display, cmap=cmap, vmin=0, vmax=3)
        axes[0].set_title(f"Predicted Land-Use {year}\n(Blue=Water, Green=Vegetation, Red=Urban)")
        axes[0].axis("off")

        im = axes[1].imshow(probs, cmap="magma", vmin=0, vmax=1)
        axes[1].set_title(f"Urban Expansion Probability {year}")
        axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig.savefig(os.path.join(vis_dir, f"prediction_map_{year}.png"), dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(years, urban_share, marker="o", linewidth=2)
    ax.set_title("Urban Growth Trend (Predicted)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Urban Area Share (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(vis_dir, "urban_growth_trend.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    print("Step 1: Loading Landsat TIFF images...")
    band_data = load_images(INPUT_DIR)

    print("Step 2: Computing NDVI/NDWI/NDBI and saving as NumPy arrays...")
    indices_by_year = compute_indices(band_data, OUTPUT_DIR)

    print("Step 3: Preparing training dataset from raster pixels...")
    x, y = prepare_dataset(indices_by_year)
    print(f"Dataset shape -> X: {x.shape}, y: {y.shape}")

    print("Step 4: Training prediction model...")
    model, _, _, _ = train_model(x, y, model_type="rf")

    latest_year = max(indices_by_year.keys())
    latest_indices = indices_by_year[latest_year]

    print("Step 5: Predicting future urban growth probabilities...")
    prob_maps, class_maps = predict_future(model, latest_indices, PREDICTION_YEARS)

    print("Step 6: Saving predicted GeoTIFF maps...")
    ref_tif = sorted(f for f in os.listdir(INPUT_DIR) if str(latest_year) in f and f.lower().endswith(".tif"))
    if not ref_tif:
        raise FileNotFoundError(f"No reference TIFF found for year {latest_year} in input folder.")

    with rasterio.open(os.path.join(INPUT_DIR, ref_tif[0])) as src:
        profile = src.profile.copy()

    for year in PREDICTION_YEARS:
        out_tif = f"predicted_{year}.tif"
        save_raster(out_tif, class_maps[year].astype(np.uint8), profile, dtype=rasterio.uint8, nodata=255)
        print(f"Saved {out_tif}")

    print("Step 7: Generating visualization maps and trend graph...")
    visualize_maps(class_maps, prob_maps, OUTPUT_DIR)

    print("Step 8 complete: Full geospatial prediction pipeline executed.")


if __name__ == "__main__":
    main()