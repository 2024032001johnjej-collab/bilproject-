# BIL Mini Project: Mumbai Land Use Prediction

This project processes multi-band satellite TIFF images to compute land-cover indices (NDVI, NDWI, NDBI), trains a CA-ANN style urban growth model, simulates future urban expansion, and visualizes outputs.

## What This Project Does

- Extracts NDVI, NDWI, and NDBI rasters from input satellite images.
- Builds yearly index time-series CSV files.
- Prepares training data from historical raster stacks.
- Trains an MLP classifier (`caann_model.pkl`) for urban suitability.
- Simulates future urban maps for `2030, 2035, 2040, 2045, 2050`.
- Converts raster outputs to PNG previews.
- Provides a Streamlit dashboard (`app.py`) for interactive exploration.

## Project Structure

- `input/`: Raw multi-band satellite TIFF files (year in filename).
- `output/NDVI`, `output/NDWI`, `output/NDBI`: Generated index rasters.
- `visual/NDVI`, `visual/NDWI`, `visual/NDBI`: PNG visual maps.
- `process_indices.py`: Generates index rasters + time-series CSVs.
- `prepare_caann_data.py`: Creates `X_caann.npy` and `Y_caann.npy`.
- `train_caann.py`: Trains and saves `caann_model.pkl`.
- `simulate_2030.py`: Simulates future urban maps and writes `predicted_*.tif`.
- `convert_prediction_to_png.py`: Converts predicted TIFF maps to PNG.
- `make_visual_maps.py`: Creates PNG previews for NDVI/NDWI/NDBI outputs.
- `qa_check.py`: Quick quality checks for index and prediction outputs.
- `app.py`: Streamlit app for visualization and trend analysis.

## Requirements

Python 3.10+ recommended.

Install dependencies:

```bash
pip install numpy pandas rasterio matplotlib scikit-learn scipy joblib streamlit plotly
```

## Input Data Requirements

- Place source TIFF files in `input/`.
- Each file should include a year in the filename (for example `Mumbai_2020.tif`).
- TIFFs must contain at least 6 bands:
	- Band 3: Green
	- Band 4: Red
	- Band 5: NIR
	- Band 6: SWIR1

## Recommended Execution Order

Run these commands from the project root:

```bash
python process_indices.py
python prepare_caann_data.py
python train_caann.py
python simulate_2030.py
python convert_prediction_to_png.py
python make_visual_maps.py
python qa_check.py
```

Launch dashboard:

```bash
streamlit run app.py
```

## Key Outputs

- Time-series CSVs:
	- `ndvi_timeseries.csv`
	- `ndwi_timeseries.csv`
	- `ndbi_timeseries.csv`
- Trained model/data:
	- `X_caann.npy`, `Y_caann.npy`
	- `caann_model.pkl`
- Future maps:
	- `predicted_2030.tif` to `predicted_2050.tif`
	- `predicted_2030.png` to `predicted_2050.png`

## Notes

- `simulate_2030.py` auto-detects the latest available NDBI year as its base year.
- Urban class threshold is currently based on `NDBI > 0.1` in preprocessing/simulation scripts.
- `train_caann.py` currently reports training accuracy on the training data only.

## Troubleshooting

- If `output/*` folders are missing, run `python process_indices.py` first.
- If model file is missing, run `python train_caann.py`.
- If prediction TIFFs are missing, run `python simulate_2030.py`.
- If Streamlit cannot find files, make sure you run it from the project root.

