import os
import rasterio
import numpy as np
import pandas as pd

folder = "output/NDVI"

data = []

for file in sorted(os.listdir(folder)):
    if file.endswith(".tif"):
        year = int(file.split("_")[1].split(".")[0])

        with rasterio.open(os.path.join(folder,file)) as src:
            ndvi = src.read(1)
            mean_ndvi = np.nanmean(ndvi)

        data.append([year, mean_ndvi])

df = pd.DataFrame(data, columns=["Year","NDVI"])
print(df)

df.to_csv("ndvi_timeseries.csv", index=False)