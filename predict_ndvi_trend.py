import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = pd.read_csv("ndvi_timeseries.csv")

X = data["Year"].values.reshape(-1,1)
y = data["NDVI"].values

model = LinearRegression()
model.fit(X,y)

future_years = np.arange(2025,2031).reshape(-1,1)
predictions = model.predict(future_years)

print("\nPredicted NDVI values:\n")
for yr,val in zip(future_years.flatten(),predictions):
    print(yr,"->",round(val,3))

plt.scatter(X,y,label="Actual")
plt.plot(future_years,predictions,color='red',label="Predicted")
plt.xlabel("Year")
plt.ylabel("NDVI")
plt.legend()
plt.show()