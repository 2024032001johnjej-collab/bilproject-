import os
import re
import rasterio
import numpy as np
from joblib import load
from scipy.ndimage import convolve

TARGET_YEARS = [2030, 2035, 2040, 2045, 2050]
ANNUAL_GROWTH_RATE = 0.004
NDBI_DIR = "output/NDBI"
NDVI_DIR = "output/NDVI"
NDWI_DIR = "output/NDWI"


def extract_year(name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", name)
    return int(match.group(0)) if match else None


def latest_ndbi_file() -> tuple[int, str]:
    if not os.path.isdir(NDBI_DIR):
        raise FileNotFoundError("NDBI output folder not found. Run process_indices.py first.")

    candidates: list[tuple[int, str]] = []
    for file_name in os.listdir(NDBI_DIR):
        if not file_name.lower().endswith(".tif"):
            continue
        year = extract_year(file_name)
        if year is None:
            continue
        candidates.append((year, os.path.join(NDBI_DIR, file_name)))

    if not candidates:
        raise FileNotFoundError("No NDBI TIFF files found in output/NDBI")

    return sorted(candidates, key=lambda item: item[0])[-1]


def file_for_year(index_dir: str, index_name: str, year: int) -> str:
    path = os.path.join(index_dir, f"{index_name}_{year}.tif")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}")
    return path

print("Loading trained model...")
model = load("caann_model.pkl")

base_year, base_file = latest_ndbi_file()
print(f"Reading base urban map from {base_year}: {base_file}")
with rasterio.open(base_file) as src:
    ndbi_dynamic = src.read(1).astype(np.float32)
    urban = (ndbi_dynamic > 0.1).astype(np.uint8)
    profile = src.profile

with rasterio.open(file_for_year(NDVI_DIR, "NDVI", base_year)) as src:
    ndvi_base = src.read(1).astype(np.float32)

with rasterio.open(file_for_year(NDWI_DIR, "NDWI", base_year)) as src:
    ndwi_base = src.read(1).astype(np.float32)

# neighborhood kernel (Cellular Automata)
kernel = np.array([[1,1,1],
                   [1,0,1],
                   [1,1,1]])

print("Simulating future growth...")

for year in range(base_year + 1, max(TARGET_YEARS) + 1):

    neighbors = convolve(urban, kernel, mode='constant')

    features = np.stack([ndvi_base, ndwi_base, ndbi_dynamic], axis=-1)
    flat_features = features.reshape(-1, 3)
    valid_mask = np.isfinite(flat_features).all(axis=1)

    suitability = np.zeros(flat_features.shape[0], dtype=np.float32)
    if np.any(valid_mask):
        suitability[valid_mask] = model.predict_proba(flat_features[valid_mask])[:, 1]
    suitability = suitability.reshape(urban.shape)

    score = suitability * (neighbors / 8.0)
    candidate_mask = (urban == 0) & (neighbors >= 2)

    growth = np.zeros_like(urban, dtype=bool)
    candidate_count = int(candidate_mask.sum())

    if candidate_count > 0:
        growth_count = max(1, int(candidate_count * ANNUAL_GROWTH_RATE))
        candidate_indices = np.flatnonzero(candidate_mask.ravel())
        candidate_scores = score.ravel()[candidate_indices]

        growth_count = min(growth_count, candidate_indices.size)

        selected_order = np.argpartition(candidate_scores, -growth_count)[-growth_count:]
        selected_indices = candidate_indices[selected_order]
        growth.ravel()[selected_indices] = True

    urban[growth] = 1
    ndbi_dynamic[growth] = np.maximum(ndbi_dynamic[growth], 0.2)
    print("Simulated:", year)

    if year in TARGET_YEARS:
        profile.update(dtype=rasterio.uint8, count=1)
        out_tif = f"predicted_{year}.tif"
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(urban, 1)
        print(f"Saved: {out_tif}")

print("\nSUCCESS: predicted_2030.tif, predicted_2035.tif, predicted_2040.tif, predicted_2045.tif, predicted_2050.tif created")