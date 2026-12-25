
import os
import json
import time
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
N_CLASSES = 10

IMG_SIZE = (96, 96)
FEATURES_FILE = "fashion_mnist_features.npz"

EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE_SCRATCH = 0.05
LEARNING_RATE_BUILTIN = 0.001
HIDDEN_LAYERS = [256, 128]
SCRATCH_ACTIVATION = "relu"

# Set True only if you intentionally want to extract all features again.
FORCE_REEXTRACT_FEATURES = False

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

_backbone = None


# ============================================================
# 2. DATA LOADING AND PREPROCESSING
# ============================================================

def load_fashion_mnist(val_size=6000, seed=SEED, flip_train=False):
    """
    Load Fashion-MNIST, create a deterministic train/validation split,
    optionally augment training images, and normalize pixels to [0, 1].
    """
    (X_train_all, y_train_all), (X_test, y_test) = fashion_mnist.load_data()

    if not np.isfinite(X_train_all).all() or not np.isfinite(X_test).all():
        raise ValueError("Dataset contains non-finite pixel values.")

    if X_train_all.shape[1:] != (28, 28) or X_test.shape[1:] != (28, 28):
        raise ValueError("Unexpected Fashion-MNIST image dimensions.")

    if not 0 < val_size < len(X_train_all):
        raise ValueError("val_size must be between 1 and the training set size.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X_train_all))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    X_train = X_train_all[train_indices]
    y_train = y_train_all[train_indices].astype(np.int64)

    X_val = X_train_all[val_indices]
    y_val = y_train_all[val_indices].astype(np.int64)

    y_test = y_test.astype(np.int64)

    # Optional horizontal-flip augmentation is applied to training data only.
    if flip_train:
        mask = rng.random(len(X_train)) < 0.5
        X_train = X_train.copy()
        X_train[mask] = X_train[mask, :, ::-1]

    X_train = X_train.astype(np.float32) / 255.0
    X_val = X_val.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        CLASS_NAMES,
    )


# ============================================================
# 3. PRETRAINED FEATURE EXTRACTION - MobileNetV2
# ============================================================

def get_backbone():
    """Create and cache a frozen pretrained MobileNetV2 feature extractor."""
    global _backbone

    if _backbone is None:
        _backbone = MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        )
        _backbone.trainable = False

    return _backbone


def extract_features(images, batch_size=128):
    """
    Extract a 1280-dimensional feature vector for each Fashion-MNIST image.

    Accepts:
        One grayscale image: (28, 28)
        A batch of grayscale images: (N, 28, 28)
        A batch with channel dimension: (N, 28, 28, 1)
    """
    imgs = np.asarray(images, dtype=np.float32)

    if imgs.ndim == 2:
        # One grayscale image: (28, 28) -> (1, 28, 28, 1)
        imgs = imgs[np.newaxis, ..., np.newaxis]
    elif imgs.ndim == 3:
        # Batch (N, H, W) -> (N, H, W, 1)
        # Single image (H, W, C) -> (1, H, W, C)
        if imgs.shape[-1] in (1, 3):
            imgs = imgs[np.newaxis, ...]
        else:
            imgs = imgs[..., np.newaxis]
    elif imgs.ndim != 4:
        raise ValueError("Input images must have 2, 3, or 4 dimensions.")

    if len(imgs) == 0:
        raise ValueError("Cannot extract features from an empty image array.")

    # load_fashion_mnist returns pixels in [0, 1].
    # MobileNetV2 preprocess_input expects pixel values in [0, 255].
    needs_scaling = float(np.max(imgs)) <= 1.0

    model = get_backbone()
    extracted_batches = []

    for start in range(0, len(imgs), batch_size):
        batch = tf.convert_to_tensor(imgs[start:start + batch_size])

        if needs_scaling:
            batch = batch * 255.0

        if batch.shape[-1] == 1:
            batch = tf.image.grayscale_to_rgb(batch)

        batch = tf.image.resize(batch, IMG_SIZE)
        batch = preprocess_input(batch)

        features = model(batch, training=False).numpy()
        extracted_batches.append(features)

    return np.vstack(extracted_batches).astype(np.float32)


def normalize_features(X, mean, std):
    """Normalize extracted features using training-set statistics."""
    return ((X - mean) / std).astype(np.float32)


def load_or_extract_features(
    cache_path=FEATURES_FILE,
    flip_train=False,
    force_reextract=FORCE_REEXTRACT_FEATURES,
):
    """
    Load cached features if available; otherwise extract and save them.
    Mean and standard deviation are calculated from training features only.
    """
    required_keys = {
        "X_train", "y_train", "X_val", "y_val",
        "X_test", "y_test", "mean", "std", "class_names",
    }

    if os.path.exists(cache_path) and not force_reextract:
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if required_keys.issubset(set(data.files)):
                    return {
                        "X_train": data["X_train"].astype(np.float32),
                        "y_train": data["y_train"].astype(np.int64),
                        "X_val": data["X_val"].astype(np.float32),
                        "y_val": data["y_val"].astype(np.int64),
                        "X_test": data["X_test"].astype(np.float32),
                        "y_test": data["y_test"].astype(np.int64),
                        "mean": data["mean"].astype(np.float32),
                        "std": data["std"].astype(np.float32),
                        "class_names": data["class_names"].tolist(),
                    }
        except (OSError, ValueError, KeyError):
            print("Cached feature file is invalid. Features will be extracted again.")

    print("\nLoading Fashion-MNIST...")
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        class_names,
    ) = load_fashion_mnist(flip_train=flip_train)

    print("\nExtracting training features...")
    X_train_features = extract_features(X_train)

    print("Extracting validation features...")
    X_val_features = extract_features(X_val)

    print("Extracting testing features...")
    X_test_features = extract_features(X_test)

    # Avoid data leakage: calculate normalization statistics on training only.
    mean = X_train_features.mean(axis=0).astype(np.float32)
    std = (X_train_features.std(axis=0) + 1e-8).astype(np.float32)

    np.savez_compressed(
        cache_path,
        X_train=X_train_features,
        y_train=y_train,
        X_val=X_val_features,
        y_val=y_val,
        X_test=X_test_features,
        y_test=y_test,
        mean=mean,
        std=std,
        class_names=np.asarray(class_names),
    )

    print(f"Feature cache saved to: {cache_path}")

    return {
        "X_train": X_train_features,
        "y_train": y_train,
        "X_val": X_val_features,
        "y_val": y_val,
        "X_test": X_test_features,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "class_names": class_names,
    }


# ============================================================
# 4. HELPER FUNCTIONS FOR THE FROM-SCRATCH NETWORK
# ============================================================

def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(np.float32)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_values = np.exp(z)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def to_one_hot(y, n_classes=N_CLASSES):
    return np.eye(n_classes, dtype=np.float32)[np.asarray(y, dtype=np.int64)]


def cross_entropy(probabilities, targets):
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    return float(np.mean(-np.sum(targets * np.log(probabilities), axis=1)))


def accuracy(probabilities, targets):
    predicted = np.argmax(probabilities, axis=1)
    actual = np.argmax(targets, axis=1)
    return float(np.mean(predicted == actual))


# ============================================================
# 5. NEURAL NETWORK FROM SCRATCH - NUMPY
# ============================================================

class NeuralNetwork:
    """Fully connected neural network implemented using NumPy."""

    def __init__(self, layer_sizes, activation="relu", seed=0):
        if activation not in ("relu", "sigmoid"):
            raise ValueError("activation must be 'relu' or 'sigmoid'.")

        self.layer_sizes = list(layer_sizes)
        self.activation = activation

        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []

        for i in range(len(self.layer_sizes) - 1):
            size_in = self.layer_sizes[i]
            size_out = self.layer_sizes[i + 1]

            if activation == "relu":
                scale = np.sqrt(2.0 / size_in)  # He initialization
            else:
                scale = np.sqrt(2.0 / (size_in + size_out))  # Xavier-style

            self.weights.append(
                rng.randn(size_in, size_out).astype(np.float32) * scale
            )
            self.biases.append(np.zeros((1, size_out), dtype=np.float32))

        self.z_values = []
        self.activations = []

    def _act(self, z):
        return relu(z) if self.activation == "relu" else sigmoid(z)

    def _act_derivative(self, z):
        return (
            relu_derivative(z)
            if self.activation == "relu"
            else sigmoid_derivative(z)
        )

    def forward(self, X):
        self.z_values = []
        self.activations = [X]
        current = X
        last_layer = len(self.weights) - 1

        for i in range(len(self.weights)):
            z = current @ self.weights[i] + self.biases[i]

            if i == last_layer:
                current = softmax(z)
            else:
                current = self._act(z)

            self.z_values.append(z)
            self.activations.append(current)

        return current

    def backward(self, Y):
        m = Y.shape[0]
        number_of_layers = len(self.weights)

        grad_w = [None] * number_of_layers
        grad_b = [None] * number_of_layers

        # Derivative of softmax + cross-entropy.
        dz = (self.activations[-1] - Y) / m

        for i in reversed(range(number_of_layers)):
            grad_w[i] = self.activations[i].T @ dz
            grad_b[i] = np.sum(dz, axis=0, keepdims=True)

            if i > 0:
                dz = (
                    dz @ self.weights[i].T
                ) * self._act_derivative(self.z_values[i - 1])

        return grad_w, grad_b

    def update_parameters(self, grad_w, grad_b, learning_rate):
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * grad_w[i]
            self.biases[i] -= learning_rate * grad_b[i]

    def fit(
        self,
        X_train,
        Y_train,
        X_val,
        Y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE_SCRATCH,
        verbose=True,
    ):
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
        }

        number_of_samples = X_train.shape[0]

        for epoch in range(1, epochs + 1):
            order = np.random.permutation(number_of_samples)

            for start in range(0, number_of_samples, batch_size):
                batch_indices = order[start:start + batch_size]

                self.forward(X_train[batch_indices])
                grad_w, grad_b = self.backward(Y_train[batch_indices])
                self.update_parameters(grad_w, grad_b, learning_rate)

            train_probabilities = self.forward(X_train)
            val_probabilities = self.forward(X_val)

            history["train_loss"].append(
                cross_entropy(train_probabilities, Y_train)
            )
            history["val_loss"].append(
                cross_entropy(val_probabilities, Y_val)
            )
            history["train_accuracy"].append(
                accuracy(train_probabilities, Y_train)
            )
            history["val_accuracy"].append(
                accuracy(val_probabilities, Y_val)
            )

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {history['train_loss'][-1]:.4f} | "
                    f"Val Loss: {history['val_loss'][-1]:.4f} | "
                    f"Train Acc: {history['train_accuracy'][-1]:.4f} | "
                    f"Val Acc: {history['val_accuracy'][-1]:.4f}"
                )

        return history

    def predict_classes(self, X):
        return np.argmax(self.forward(X), axis=1)

    def gradient_check(self, X, Y, checks_per_matrix=5, epsilon=1e-5):
        """Numerically compare selected analytical gradients."""
        self.forward(X)
        grad_w, grad_b = self.backward(Y)

        rng = np.random.RandomState(1)
        worst_difference = 0.0

        for parameters, gradients in (
            (self.weights, grad_w),
            (self.biases, grad_b),
        ):
            for layer_index in range(len(parameters)):
                matrix = parameters[layer_index]

                for _ in range(checks_per_matrix):
                    row = rng.randint(0, matrix.shape[0])
                    col = rng.randint(0, matrix.shape[1])
                    original_value = matrix[row, col]

                    matrix[row, col] = original_value + epsilon
                    loss_plus = cross_entropy(self.forward(X), Y)

                    matrix[row, col] = original_value - epsilon
                    loss_minus = cross_entropy(self.forward(X), Y)

                    matrix[row, col] = original_value

                    numerical_gradient = (
                        loss_plus - loss_minus
                    ) / (2.0 * epsilon)

                    analytical_gradient = gradients[layer_index][row, col]

                    relative_difference = abs(
                        numerical_gradient - analytical_gradient
                    ) / max(
                        1e-8,
                        abs(numerical_gradient) + abs(analytical_gradient),
                    )

                    worst_difference = max(
                        worst_difference, relative_difference
                    )

        passed = worst_difference < 1e-5

        print(
            f"Gradient check: worst relative difference = "
            f"{worst_difference:.2e} -> {'PASSED' if passed else 'FAILED'}"
        )

        return passed


def train_scratch_model(data):
    """Train and return the best from-scratch model using validation accuracy."""
    X_train = normalize_features(data["X_train"], data["mean"], data["std"])
    X_val = normalize_features(data["X_val"], data["mean"], data["std"])
    X_test = normalize_features(data["X_test"], data["mean"], data["std"])

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    Y_train = to_one_hot(y_train)
    Y_val = to_one_hot(y_val)
    Y_test = to_one_hot(y_test)

    input_dim = X_train.shape[1]

    print("\n========== FROM-SCRATCH MODEL ==========")
    print("Training features:", X_train.shape)
    print("Validation features:", X_val.shape)
    print("Testing features:", X_test.shape)

    # Check the backpropagation implementation on a small batch.
    check_network = NeuralNetwork(
        [input_dim, 16, N_CLASSES],
        activation=SCRATCH_ACTIVATION,
        seed=SEED,
    )
    check_network.gradient_check(X_train[:5], Y_train[:5])

    model = NeuralNetwork(
        [input_dim] + HIDDEN_LAYERS + [N_CLASSES],
        activation=SCRATCH_ACTIVATION,
        seed=SEED,
    )

    start_time = time.time()

    history = model.fit(
        X_train,
        Y_train,
        X_val,
        Y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE_SCRATCH,
    )

    print(f"Scratch training time: {time.time() - start_time:.1f} seconds")

    test_probabilities = model.forward(X_test)
    y_pred = np.argmax(test_probabilities, axis=1)
    test_loss = cross_entropy(test_probabilities, Y_test)
    test_accuracy = float(np.mean(y_pred == y_test))

    print(f"Scratch Test Loss: {test_loss:.4f}")
    print(f"Scratch Test Accuracy: {test_accuracy:.4f}")

    # Save model parameters and training history.
    weights_to_save = {
        "mean": data["mean"],
        "std": data["std"],
        "activation": np.asarray(model.activation),
        "layer_sizes": np.asarray(model.layer_sizes),
    }

    for i, weight in enumerate(model.weights):
        weights_to_save[f"W{i}"] = weight
    for i, bias in enumerate(model.biases):
        weights_to_save[f"b{i}"] = bias

    np.savez("scratch_model_weights.npz", **weights_to_save)

    np.savez_compressed(
        "scratch_model_results.npz",
        y_test=y_test,
        y_pred=y_pred,
        test_loss=test_loss,
        test_accuracy=test_accuracy,
        train_loss=np.asarray(history["train_loss"]),
        val_loss=np.asarray(history["val_loss"]),
        train_accuracy=np.asarray(history["train_accuracy"]),
        val_accuracy=np.asarray(history["val_accuracy"]),
    )

    with open("scratch_best_config.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "hidden_layers": HIDDEN_LAYERS,
                "learning_rate": LEARNING_RATE_SCRATCH,
                "activation": SCRATCH_ACTIVATION,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "test_accuracy": test_accuracy,
            },
            file,
            indent=4,
        )

    return model, history, y_pred, test_loss, test_accuracy


# ============================================================
# 6. BUILT-IN NEURAL NETWORK - TENSORFLOW / KERAS
# ============================================================

def build_builtin_model(input_dim, num_classes=N_CLASSES):
    model = tf.keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE_BUILTIN
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_builtin_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
):
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1,
    )

    return history


def train_and_evaluate_builtin(data):
    X_train = normalize_features(data["X_train"], data["mean"], data["std"])
    X_val = normalize_features(data["X_val"], data["mean"], data["std"])
    X_test = normalize_features(data["X_test"], data["mean"], data["std"])

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    print("\n========== BUILT-IN MODEL ==========")
    print("Training features:", X_train.shape)
    print("Validation features:", X_val.shape)
    print("Testing features:", X_test.shape)

    model = build_builtin_model(X_train.shape[1])
    model.summary()

    start_time = time.time()

    history = train_builtin_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    print(f"Built-in training time: {time.time() - start_time:.1f} seconds")

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=1,
    )

    probabilities = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    print(f"Built-in Test Loss: {test_loss:.4f}")
    print(f"Built-in Test Accuracy: {test_accuracy:.4f}")

    np.savez_compressed(
        "builtin_model_results.npz",
        y_test=y_test,
        y_pred=y_pred,
        test_loss=test_loss,
        test_accuracy=test_accuracy,
        train_loss=np.asarray(history.history["loss"]),
        val_loss=np.asarray(history.history["val_loss"]),
        train_accuracy=np.asarray(history.history["accuracy"]),
        val_accuracy=np.asarray(history.history["val_accuracy"]),
    )

    model.save("builtin_fashion_model.keras")

    return model, history, y_pred, float(test_loss), float(test_accuracy)


# ============================================================
# 7. PLOTTING TRAINING AND VALIDATION RESULTS
# ============================================================

def plot_results(history, model_name, output_prefix):
    """
    Plot training/validation loss and accuracy in separate figures.
    Supports both the NumPy history dictionary and Keras History object.
    """
    if hasattr(history, "history"):
        history_data = history.history
        train_loss = history_data["loss"]
        val_loss = history_data["val_loss"]
        train_accuracy = history_data["accuracy"]
        val_accuracy = history_data["val_accuracy"]
    else:
        history_data = history
        train_loss = history_data["train_loss"]
        val_loss = history_data["val_loss"]
        train_accuracy = history_data["train_accuracy"]
        val_accuracy = history_data["val_accuracy"]

    epochs_range = range(1, len(train_loss) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title(f"{model_name}: Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_loss.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_accuracy, label="Training Accuracy")
    plt.plot(epochs_range, val_accuracy, label="Validation Accuracy")
    plt.title(f"{model_name}: Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_accuracy.png", dpi=300)
    plt.close()

    print(
        f"Saved plots: {output_prefix}_loss.png and "
        f"{output_prefix}_accuracy.png"
    )


# ============================================================
# 8. PREDICTION AND MODEL LOADING
# ============================================================

def load_trained_scratch_model(
    weights_path="scratch_model_weights.npz",
):
    with np.load(weights_path, allow_pickle=False) as data:
        layer_sizes = data["layer_sizes"].astype(int).tolist()
        activation = str(data["activation"].item())
        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)

        model = NeuralNetwork(
            layer_sizes,
            activation=activation,
            seed=SEED,
        )

        for i in range(len(model.weights)):
            model.weights[i] = data[f"W{i}"].copy()
            model.biases[i] = data[f"b{i}"].copy()

    return model, mean, std


def predict(
    test_sample,
    model,
    mean,
    std,
    class_names=CLASS_NAMES,
    actual_class=None,
):
    """Predict the class of one raw Fashion-MNIST image using the scratch model."""
    features = extract_features(test_sample)
    features = normalize_features(features, mean, std)

    probabilities = model.forward(features)

    predicted_index = int(np.argmax(probabilities[0]))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[0, predicted_index])

    print("\n========== SINGLE IMAGE PREDICTION ==========")
    print("Predicted Class:", predicted_class)
    print(f"Probability: {confidence * 100:.2f}%")

    if actual_class is not None:
        print("Actual Class:", actual_class)

    return predicted_index, predicted_class, probabilities


# ============================================================
# 9. EVALUATION FROM SCRATCH
# ============================================================

def to_class_indices(y):
    y = np.asarray(y)

    if y.ndim == 2:
        return np.argmax(y, axis=1)

    return y.astype(int).reshape(-1)


def accuracy_from_labels(y_true, y_pred):
    y_true = to_class_indices(y_true)
    y_pred = to_class_indices(y_pred)

    if len(y_true) == 0:
        return 0.0

    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, num_classes=N_CLASSES):
    y_true = to_class_indices(y_true)
    y_pred = to_class_indices(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    if np.any((y_true < 0) | (y_true >= num_classes)):
        raise ValueError("Invalid class index in y_true.")

    if np.any((y_pred < 0) | (y_pred >= num_classes)):
        raise ValueError("Invalid class index in y_pred.")

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)

    return matrix


def precision_recall_f1(y_true, y_pred, num_classes=N_CLASSES):
    matrix = confusion_matrix(y_true, y_pred, num_classes)

    true_positive = np.diag(matrix)
    false_positive = np.sum(matrix, axis=0) - true_positive
    false_negative = np.sum(matrix, axis=1) - true_positive

    precision = np.divide(
        true_positive,
        true_positive + false_positive,
        out=np.zeros(num_classes, dtype=float),
        where=(true_positive + false_positive) != 0,
    )

    recall = np.divide(
        true_positive,
        true_positive + false_negative,
        out=np.zeros(num_classes, dtype=float),
        where=(true_positive + false_negative) != 0,
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=float),
        where=(precision + recall) != 0,
    )

    return {
        "confusion_matrix": matrix,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
    }


def evaluate_predictions(y_true, y_pred, num_classes=N_CLASSES):
    metrics = precision_recall_f1(y_true, y_pred, num_classes)
    metrics["accuracy"] = accuracy_from_labels(y_true, y_pred)
    return metrics


def print_classification_report(y_true, y_pred, class_names):
    """Print a classification report without relying on sklearn."""
    metrics = evaluate_predictions(y_true, y_pred, len(class_names))

    print("\nClassification Report")
    print(
        f"{'Class':<16}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>12}"
    )

    matrix = metrics["confusion_matrix"]
    support = np.sum(matrix, axis=1)

    for i, class_name in enumerate(class_names):
        print(
            f"{class_name:<16}"
            f"{metrics['precision_per_class'][i]:>12.4f}"
            f"{metrics['recall_per_class'][i]:>12.4f}"
            f"{metrics['f1_per_class'][i]:>12.4f}"
            f"{support[i]:>12d}"
        )

    print("-" * 64)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1-score: {metrics['macro_f1']:.4f}")

    return metrics


def plot_confusion_matrix(matrix, class_names, title, output_path):
    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    tick_positions = np.arange(len(class_names))
    plt.xticks(tick_positions, class_names, rotation=45, ha="right")
    plt.yticks(tick_positions, class_names)

    threshold = matrix.max() / 2.0 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
                fontsize=8,
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved confusion matrix: {output_path}")


def save_comparison_report(
    scratch_metrics,
    builtin_metrics,
    scratch_loss,
    builtin_loss,
):
    """Save the numerical comparison to a text file for the PDF report."""
    lines = [
        "FASHION-MNIST MODEL COMPARISON",
        "=" * 55,
        "",
        "FROM-SCRATCH NEURAL NETWORK",
        f"Test Loss: {scratch_loss:.6f}",
        f"Accuracy: {scratch_metrics['accuracy']:.6f}",
        f"Macro Precision: {scratch_metrics['macro_precision']:.6f}",
        f"Macro Recall: {scratch_metrics['macro_recall']:.6f}",
        f"Macro F1-score: {scratch_metrics['macro_f1']:.6f}",
        "",
        "BUILT-IN TENSORFLOW/KERAS NEURAL NETWORK",
        f"Test Loss: {builtin_loss:.6f}",
        f"Accuracy: {builtin_metrics['accuracy']:.6f}",
        f"Macro Precision: {builtin_metrics['macro_precision']:.6f}",
        f"Macro Recall: {builtin_metrics['macro_recall']:.6f}",
        f"Macro F1-score: {builtin_metrics['macro_f1']:.6f}",
        "",
        "BEST MODEL (based on test accuracy):",
    ]

    if scratch_metrics["accuracy"] > builtin_metrics["accuracy"]:
        lines.append("From-Scratch Neural Network")
    elif builtin_metrics["accuracy"] > scratch_metrics["accuracy"]:
        lines.append("Built-in TensorFlow/Keras Neural Network")
    else:
        lines.append("Both models achieved the same test accuracy.")

    with open("model_comparison_report.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\n" + "\n".join(lines))
    print("\nSaved comparison text to model_comparison_report.txt")


# ============================================================
# 10. MAIN - RUN THE COMPLETE PROJECT
# ============================================================

def main():
    print("=" * 65)
    print("FASHION-MNIST COURSE PROJECT")
    print("Theoretical Foundation of Machine Learning")
    print("=" * 65)

    # Step 1: Load or extract the features.
    data = load_or_extract_features()

    print("\nDataset and feature shapes:")
    print("Train:", data["X_train"].shape)
    print("Validation:", data["X_val"].shape)
    print("Test:", data["X_test"].shape)
    print("Number of extracted features:", data["X_train"].shape[1])

    # Step 2: Train the from-scratch model.
    scratch_model, scratch_history, scratch_predictions, scratch_loss, scratch_accuracy = (
        train_scratch_model(data)
    )

    # Step 3: Train the built-in TensorFlow/Keras model.
    builtin_model, builtin_history, builtin_predictions, builtin_loss, builtin_accuracy = (
        train_and_evaluate_builtin(data)
    )

    # Step 4: Plot loss and accuracy for both models.
    plot_results(
        scratch_history,
        "From-Scratch Neural Network",
        "scratch",
    )
    plot_results(
        builtin_history,
        "Built-in Neural Network",
        "builtin",
    )

    # Step 5: Evaluate both models on the same test labels.
    y_test = data["y_test"]
    class_names = data["class_names"]

    print("\n" + "=" * 65)
    print("FROM-SCRATCH MODEL EVALUATION")
    scratch_metrics = print_classification_report(
        y_test,
        scratch_predictions,
        class_names,
    )

    print("\n" + "=" * 65)
    print("BUILT-IN MODEL EVALUATION")
    builtin_metrics = print_classification_report(
        y_test,
        builtin_predictions,
        class_names,
    )

    # Step 6: Plot confusion matrices.
    plot_confusion_matrix(
        scratch_metrics["confusion_matrix"],
        class_names,
        "From-Scratch Model Confusion Matrix",
        "scratch_confusion_matrix.png",
    )

    plot_confusion_matrix(
        builtin_metrics["confusion_matrix"],
        class_names,
        "Built-in Model Confusion Matrix",
        "builtin_confusion_matrix.png",
    )

    # Step 7: Predict one raw test image using the from-scratch model.
    raw_test_images = None
    (
        _, _, _, _, raw_test_images, raw_test_labels, _
    ) = load_fashion_mnist()

    predict(
        raw_test_images[0],
        scratch_model,
        data["mean"],
        data["std"],
        class_names,
        actual_class=class_names[int(raw_test_labels[0])],
    )

    # Step 8: Save a direct comparison of both models.
    save_comparison_report(
        scratch_metrics,
        builtin_metrics,
        scratch_loss,
        builtin_loss,
    )

    print("\n" + "=" * 65)
    print("PROJECT COMPLETED")
    print("Generated files:")
    print("- fashion_mnist_features.npz")
    print("- scratch_model_weights.npz")
    print("- scratch_model_results.npz")
    print("- scratch_best_config.json")
    print("- builtin_fashion_model.keras")
    print("- builtin_model_results.npz")
    print("- scratch_loss.png")
    print("- scratch_accuracy.png")
    print("- builtin_loss.png")
    print("- builtin_accuracy.png")
    print("- scratch_confusion_matrix.png")
    print("- builtin_confusion_matrix.png")
    print("- model_comparison_report.txt")
    print("=" * 65)


if __name__ == "__main__":
    main()
