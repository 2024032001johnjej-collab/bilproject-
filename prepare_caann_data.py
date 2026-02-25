import os
import re
import rasterio
import numpy as np


NDVI_DIR = "output/NDVI"
NDWI_DIR = "output/NDWI"
NDBI_DIR = "output/NDBI"
URBAN_THRESHOLD = 0.1


def year_from_name(file_name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", file_name)
    return int(match.group(0)) if match else None


def raster_path(index_dir: str, index_name: str, year: int) -> str:
    return os.path.join(index_dir, f"{index_name}_{year}.tif")


def get_common_years() -> list[int]:
    ndvi_years = {
        year_from_name(name)
        for name in os.listdir(NDVI_DIR)
        if name.lower().endswith(".tif")
    }
    ndwi_years = {
        year_from_name(name)
        for name in os.listdir(NDWI_DIR)
        if name.lower().endswith(".tif")
    }
    ndbi_years = {
        year_from_name(name)
        for name in os.listdir(NDBI_DIR)
        if name.lower().endswith(".tif")
    }

    years = sorted((ndvi_years & ndwi_years & ndbi_years) - {None})
    if len(years) < 2:
        raise ValueError("Need at least 2 common years across NDVI/NDWI/NDBI to train.")
    return years


def prepare_dataset() -> tuple[np.ndarray, np.ndarray]:
    years = get_common_years()
    x_data: list[np.ndarray] = []
    y_data: list[np.ndarray] = []

    for current_year, next_year in zip(years[:-1], years[1:]):
        with rasterio.open(raster_path(NDVI_DIR, "NDVI", current_year)) as ndvi_src, \
             rasterio.open(raster_path(NDWI_DIR, "NDWI", current_year)) as ndwi_src, \
             rasterio.open(raster_path(NDBI_DIR, "NDBI", current_year)) as ndbi_src, \
             rasterio.open(raster_path(NDBI_DIR, "NDBI", next_year)) as target_src:

            ndvi_img = ndvi_src.read(1).astype(np.float32)
            ndwi_img = ndwi_src.read(1).astype(np.float32)
            ndbi_img = ndbi_src.read(1).astype(np.float32)
            target_img = target_src.read(1).astype(np.float32)

        if ndvi_img.shape != ndwi_img.shape or ndvi_img.shape != ndbi_img.shape or ndvi_img.shape != target_img.shape:
            raise ValueError(f"Raster shape mismatch for years {current_year} -> {next_year}")

        features = np.stack([ndvi_img, ndwi_img, ndbi_img], axis=-1)
        target = (target_img > URBAN_THRESHOLD).astype(np.float32)

        valid_mask = np.isfinite(features).all(axis=-1) & np.isfinite(target)
        x_data.append(features[valid_mask])
        y_data.append(target[valid_mask])

    x_train = np.vstack(x_data)
    y_train = np.hstack(y_data)
    return x_train, y_train


if __name__ == "__main__":
    if not (os.path.isdir(NDVI_DIR) and os.path.isdir(NDWI_DIR) and os.path.isdir(NDBI_DIR)):
        raise FileNotFoundError("Run process_indices.py first to generate index rasters.")

    x_train, y_train = prepare_dataset()
    np.save("X_caann.npy", x_train)
    np.save("Y_caann.npy", y_train)

    print(f"Training dataset ready: X={x_train.shape}, Y={y_train.shape}")