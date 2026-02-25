import numpy as np
from sklearn.neural_network import MLPClassifier
from joblib import dump

X=np.load("X_caann.npy")
Y=np.load("Y_caann.npy")

model = MLPClassifier(
	hidden_layer_sizes=(32, 16),
	activation="relu",
	solver="adam",
	batch_size=2048,
	learning_rate_init=1e-3,
	max_iter=30,
	random_state=42,
	verbose=True,
)

model.fit(X, Y)
train_acc = float(model.score(X, Y))

dump(model, "caann_model.pkl")
print(f"Model trained. Train accuracy: {train_acc:.4f}")