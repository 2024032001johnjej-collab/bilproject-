import os
import rasterio
import matplotlib.pyplot as plt

def convert_folder(input_folder, output_folder, cmap):
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        if file.endswith(".tif"):

            path = os.path.join(input_folder,file)

            with rasterio.open(path) as src:
                img = src.read(1)

            plt.imshow(img, cmap=cmap)
            plt.colorbar()
            plt.axis('off')

            out = os.path.join(output_folder,file.replace(".tif",".png"))
            plt.savefig(out, bbox_inches='tight', dpi=150)
            plt.close()

# NDVI (green vegetation)
convert_folder("output/NDVI","visual/NDVI","RdYlGn")

# NDWI (water blue)
convert_folder("output/NDWI","visual/NDWI","Blues")

# NDBI (urban gray)
convert_folder("output/NDBI","visual/NDBI","gray")

print("All preview images created successfully")