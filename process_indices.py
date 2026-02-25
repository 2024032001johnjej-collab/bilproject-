import os
import re
import rasterio
import numpy as np
import pandas as pd


INPUT_DIR = "input"
OUTPUT_DIR = "output"
INDEX_NAMES = ("NDVI", "NDWI", "NDBI")


def get_year_from_name(file_name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", file_name)
    return int(match.group(0)) if match else None


def safe_index(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full_like(numerator, np.nan, dtype=np.float32)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-3)
    np.divide(
        numerator,
        denominator,
        out=result,
        where=valid,
    )
    result[~np.isfinite(result)] = np.nan
    return np.clip(result, -1.0, 1.0).astype(np.float32)


def ensure_output_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for index_name in INDEX_NAMES:
        os.makedirs(os.path.join(OUTPUT_DIR, index_name), exist_ok=True)


def build_index_rasters() -> dict[str, list[tuple[int, float]]]:
    if not os.path.isdir(INPUT_DIR):
        raise FileNotFoundError(f"Input folder not found: {os.path.abspath(INPUT_DIR)}")

    input_files = sorted(f for f in os.listdir(INPUT_DIR) if f.lower().endswith(".tif"))
    if not input_files:
        raise FileNotFoundError(f"No TIFF files found in: {os.path.abspath(INPUT_DIR)}")

    records: dict[str, list[tuple[int, float]]] = {name: [] for name in INDEX_NAMES}

    for file_name in input_files:
        year = get_year_from_name(file_name)
        if year is None:
            print(f"Skipping {file_name}: year not found in filename")
            continue

        file_path = os.path.join(INPUT_DIR, file_name)
        print(f"Processing {file_name} (year {year})")

        with rasterio.open(file_path) as src:
            if src.count < 6:
                raise ValueError(
                    f"{file_name} has {src.count} bands. At least 6 are required "
                    "(B3=Green, B4=Red, B5=NIR, B6=SWIR1)."
                )

            green = src.read(3).astype(np.float32)
            red = src.read(4).astype(np.float32)
            nir = src.read(5).astype(np.float32)
            swir1 = src.read(6).astype(np.float32)

            ndvi = safe_index(nir - red, nir + red)
            ndwi = safe_index(green - nir, green + nir)
            ndbi = safe_index(swir1 - nir, swir1 + nir)

            profile = src.profile
            profile.update(dtype=rasterio.float32, count=1)

        index_arrays = {"NDVI": ndvi, "NDWI": ndwi, "NDBI": ndbi}

        for index_name, array in index_arrays.items():
            out_path = os.path.join(OUTPUT_DIR, index_name, f"{index_name}_{year}.tif")
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(array, 1)

            mean_value = float(np.nanmean(array))
            records[index_name].append((year, mean_value))

    return records


def save_timeseries(records: dict[str, list[tuple[int, float]]]) -> None:
    for index_name, values in records.items():
        if not values:
            continue
        data = pd.DataFrame(values, columns=["Year", index_name]).sort_values("Year")
        csv_path = f"{index_name.lower()}_timeseries.csv"
        data.to_csv(csv_path, index=False)
        print(f"Saved {csv_path}")


if __name__ == "__main__":
    ensure_output_dirs()
    index_records = build_index_rasters()
    save_timeseries(index_records)
    print("Index rasters + time-series generated successfully")