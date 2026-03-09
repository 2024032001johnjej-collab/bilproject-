# BIL Mini Project: Mumbai Urban Growth Prediction

This project predicts urban growth and land-use change in Mumbai from multi-year Landsat imagery using a CA-ANN-inspired machine learning workflow.

The current primary workflow is:
1. `pipeline.py` for end-to-end processing and prediction
2. `app.py` for interactive Streamlit visualization

## Features

- Loads multi-band TIFFs and auto-detects Green, Red, NIR, SWIR bands.
- Computes NDVI, NDWI, NDBI with safe NaN handling.
- Builds neighborhood features:
	- BuiltUpDensity (3x3 mean NDBI)
	- VegetationDensity (3x3 mean NDVI)
- Trains `RandomForestClassifier` with `StandardScaler`.
- Predicts future urban maps for:
	- 2030, 2035, 2040, 2045, 2050
- Saves GeoTIFF outputs while preserving geospatial metadata.
- Creates trend charts and visualization PNGs.
- Streamlit dashboard supports:
	- Year-wise NDVI/NDWI/NDBI display
	- Historical year-vs-year index comparison
	- Predicted map comparison between future years
	- Urban/Vegetation/Water statistics and trend table

## Project Structure

- `input/`: Raw Landsat TIFF files (year in filename).
- `pipeline.py`: Main prediction pipeline.
- `app.py`: Streamlit dashboard.
- `output/`: Generated outputs.
	- `output/predicted_2030.tif` to `output/predicted_2050.tif`
	- `output/visual_predictions/` (maps + trend chart)
	- `output/indices_npy/` (saved NDVI/NDWI/NDBI and density arrays)
	- Optional `output/NDVI`, `output/NDWI`, `output/NDBI` if available

Legacy scripts (`process_indices.py`, `prepare_caann_data.py`, `train_caann.py`, etc.) are still present but not required for the new main workflow.

## Requirements

Python 3.10+ recommended.

Install dependencies:

```bash
pip install numpy pandas rasterio matplotlib scikit-learn scipy streamlit
```

## Input Data Requirements

- Put source TIFFs in `input/`.
- Include year in each filename, for example:
	- `Mumbai_2013.tif`
	- `Mumbai_2016.tif`
	- `Mumbai_2019.tif`
	- `Mumbai_2022.tif`
	- `Mumbai_2025.tif`
- Band stack should include at least:
	- Blue, Green, Red, NIR, SWIR

Band detection logic:
- Uses band descriptions if available
- Falls back to common Landsat-style positions

## Run Pipeline

From project root:

```bash
python pipeline.py
```

This will:
- Build training dataset
- Train the model
- Generate future predictions
- Save trend CSV and map visualizations

## Run Dashboard

```bash
streamlit run app.py
```

If default port is busy:

```bash
streamlit run app.py --server.port 8515
```

## Dashboard Tabs

- `Prediction Overview`: Selected future-year map + trend + stats
- `Indices By Year`: NDVI, NDWI, NDBI maps for chosen historical year
- `Compare Index Years`: Year A vs Year B with change map
- `Compare Predicted Years`: Side-by-side predicted maps and changed pixel count
- `Prediction Quality`: Model limitation notes and suggested improvements

## Outputs

- Predicted rasters:
	- `output/predicted_2030.tif`
	- `output/predicted_2035.tif`
	- `output/predicted_2040.tif`
	- `output/predicted_2045.tif`
	- `output/predicted_2050.tif`
- Trend table:
	- `output/urban_growth_trend.csv`
- Visual assets:
	- `output/visual_predictions/prediction_map_*.png`
	- `output/visual_predictions/urban_growth_trend.png`

## Notes on Prediction Quality

- Perfect prediction is not realistic in urban-growth forecasting.
- Better performance usually needs additional explanatory variables, such as:
	- distance to roads
	- distance to existing urban core
	- slope/elevation
	- population density
	- planning/zoning constraints

## Troubleshooting

- If predicted maps are missing, run `python pipeline.py`.
- If dashboard shows old values, click `Reload Latest Outputs` in sidebar.
- If Streamlit port is occupied, launch with a different `--server.port`.

