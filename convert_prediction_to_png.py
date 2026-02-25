import rasterio
import matplotlib.pyplot as plt
import numpy as np
import os

for year in [2030, 2035, 2040, 2045, 2050]:
    tif_path = f"predicted_{year}.tif"
    if not os.path.exists(tif_path):
        print(f"Skipped: {tif_path} not found")
        continue

    with rasterio.open(tif_path) as src:
        img = src.read(1)

    plt.imshow(img, cmap="gray")
    plt.title(f"Predicted Urban Map {year}")
    plt.axis("off")

    png_path = f"predicted_{year}.png"
    plt.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"Prediction image created: {png_path}")