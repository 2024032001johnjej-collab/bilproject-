import rasterio
import matplotlib.pyplot as plt
import numpy as np

file = "input/Mumbai_2020.tif"

with rasterio.open(file) as src:
    red = src.read(4)
    green = src.read(3)
    blue = src.read(2)

rgb = np.dstack((red, green, blue))
rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())

plt.imshow(rgb)
plt.title("Mumbai Satellite Image")
plt.axis("off")
plt.show()