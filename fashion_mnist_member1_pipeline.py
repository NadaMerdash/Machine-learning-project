import numpy as np
from tensorflow.keras.datasets import fashion_mnist

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def to_one_hot(y, n_classes=10):
    return np.eye(n_classes, dtype=np.float32)[np.asarray(y, dtype=np.int64)]


def load_fashion_mnist(val_size=6000, seed=42, flip_train=False):
    # Load raw train (60k) and test (10k) sets
    (X_train_all, y_train_all), (X_test, y_test) = fashion_mnist.load_data()

    # Validate finiteness and 28x28 shape
    assert np.isfinite(X_train_all).all() and np.isfinite(X_test).all()
    assert X_train_all.shape[1:] == (28, 28) and X_test.shape[1:] == (28, 28)

    # Deterministic train/val split
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_train_all))
    val_idx, train_idx = idx[:val_size], idx[val_size:]

    X_train, y_train = X_train_all[train_idx], y_train_all[train_idx].astype(np.int64)
    X_val, y_val = X_train_all[val_idx], y_train_all[val_idx].astype(np.int64)
    y_test = y_test.astype(np.int64)

    # Optional train-only horizontal flip
    if flip_train:
        mask = rng.random(len(X_train)) < 0.5
        X_train = X_train.copy()
        X_train[mask] = X_train[mask, :, ::-1]

    # Normalize pixels to [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_val = X_val.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    return X_train, y_train, X_val, y_val, X_test, y_test, CLASS_NAMES
