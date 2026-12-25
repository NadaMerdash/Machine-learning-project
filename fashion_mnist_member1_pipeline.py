import numpy as np
import json
import time
from tensorflow.keras.datasets import fashion_mnist


FEATURES_FILE = "fashion_mnist_features.npz"
N_CLASSES = 10
SEED = 42

LEARNING_RATES = [0.05]
HIDDEN_LAYER_OPTIONS = [[256, 128]]
ACTIVATIONS = ["relu"]                           # add "sigmoid" to compare
EPOCHS = 30
BATCH_SIZE = 128

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

#Helper functions 

def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def to_one_hot(y, n_classes=10):
    return np.eye(n_classes)[np.asarray(y, dtype=np.int64)]


def cross_entropy(probs, Y):
    return np.mean(-np.sum(Y * np.log(probs + 1e-12), axis=1))


def accuracy(probs, Y):
    return np.mean(np.argmax(probs, axis=1) == np.argmax(Y, axis=1))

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


#==============================
#MEMBER 3
#==============================
class NeuralNetwork:
    def __init__(self, layer_sizes, activation="relu", seed=0):
        self.layer_sizes = layer_sizes
        self.activation = activation
        rng = np.random.RandomState(seed)
        self.weights, self.biases = [], []
        for i in range(len(layer_sizes) - 1):
            size_in, size_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu":
                scale = np.sqrt(2.0 / size_in)                  # He
            else:
                scale = np.sqrt(2.0 / (size_in + size_out))     # Xavier
            self.weights.append(rng.randn(size_in, size_out) * scale)
            self.biases.append(np.zeros((1, size_out)))
        self.z_values, self.activations = [], []

    def _act(self, z):
        return relu(z) if self.activation == "relu" else sigmoid(z)

    def _act_derivative(self, z):
        return relu_derivative(z) if self.activation == "relu" else sigmoid_derivative(z)

    def forward(self, X):
        self.z_values, self.activations = [], [X]
        current = X
        last = len(self.weights) - 1
        for i in range(len(self.weights)):
            z = current @ self.weights[i] + self.biases[i]
            current = softmax(z) if i == last else self._act(z)
            self.z_values.append(z)
            self.activations.append(current)
        return current

    def backward(self, Y):
        m = Y.shape[0]
        n_layers = len(self.weights)
        grad_w, grad_b = [None] * n_layers, [None] * n_layers
        dz = (self.activations[-1] - Y) / m
        for i in reversed(range(n_layers)):
            grad_w[i] = self.activations[i].T @ dz
            grad_b[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                dz = (dz @ self.weights[i].T) * self._act_derivative(self.z_values[i - 1])
        return grad_w, grad_b

    def update_parameters(self, grad_w, grad_b, learning_rate):
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * grad_w[i]
            self.biases[i] -= learning_rate * grad_b[i]

    def fit(self, X_train, Y_train, X_val, Y_val, epochs=30, batch_size=64,
            learning_rate=0.05, verbose=True):
        history = {"train_loss": [], "val_loss": [],
                   "train_accuracy": [], "val_accuracy": []}
        n = X_train.shape[0]
        for epoch in range(1, epochs + 1):
            order = np.random.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                self.forward(X_train[idx])
                grad_w, grad_b = self.backward(Y_train[idx])
                self.update_parameters(grad_w, grad_b, learning_rate)
            p_tr, p_val = self.forward(X_train), self.forward(X_val)
            history["train_loss"].append(float(cross_entropy(p_tr, Y_train)))
            history["val_loss"].append(float(cross_entropy(p_val, Y_val)))
            history["train_accuracy"].append(float(accuracy(p_tr, Y_train)))
            history["val_accuracy"].append(float(accuracy(p_val, Y_val)))
            if verbose and (epoch == 1 or epoch % 10 == 0):
                print(f"  epoch {epoch:3d}/{epochs} | loss {history['train_loss'][-1]:.4f}"
                      f" | val loss {history['val_loss'][-1]:.4f}"
                      f" | val acc {history['val_accuracy'][-1]:.3f}")
        return history

    def predict_classes(self, X):
        return np.argmax(self.forward(X), axis=1)

    def gradient_check(self, X, Y, checks_per_matrix=5, epsilon=1e-5):
        self.forward(X)
        grad_w, grad_b = self.backward(Y)
        rng = np.random.RandomState(1)
        worst = 0.0
        for params, grads in ((self.weights, grad_w), (self.biases, grad_b)):
            for layer in range(len(params)):
                M = params[layer]
                for _ in range(checks_per_matrix):
                    r, c = rng.randint(0, M.shape[0]), rng.randint(0, M.shape[1])
                    old = M[r, c]
                    M[r, c] = old + epsilon
                    up = cross_entropy(self.forward(X), Y)
                    M[r, c] = old - epsilon
                    down = cross_entropy(self.forward(X), Y)
                    M[r, c] = old
                    num = (up - down) / (2 * epsilon)
                    ana = grads[layer][r, c]
                    worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
        print(f"Gradient check: worst relative difference = {worst:.2e} ->",
              "PASSED" if worst < 1e-5 else "FAILED")
        return worst < 1e-5

def load_features(path=FEATURES_FILE):
    data = np.load(path, allow_pickle=True)
    mean, std = data["mean"], data["std"]          # computed on TRAIN
    def norm(X):
        return ((X - mean) / std).astype(np.float32)
    return (norm(data["X_train"]), data["y_train"],
            norm(data["X_val"]), data["y_val"],
            norm(data["X_test"]), data["y_test"],
            mean, std, data["class_names"].tolist())

def main():
    np.random.seed(SEED)
    X_tr, y_tr, X_val, y_val, X_te, y_te, mean, std, class_names = load_features()
    n_features = X_tr.shape[1]                      # 1280 here
    print(f"features: train {X_tr.shape}, val {X_val.shape}, test {X_te.shape}")

    Y_tr, Y_val, Y_te = (to_one_hot(y, N_CLASSES) for y in (y_tr, y_val, y_te))

    # 1) Gradient check on a tiny batch with the REAL input size
    NeuralNetwork([n_features, 16, N_CLASSES], seed=SEED).gradient_check(X_tr[:5], Y_tr[:5])

    # 2) Tuning: choose the configuration with the best VALIDATION accuracy
    best = {"val_acc": -1}
    for activation in ACTIVATIONS:
        for hidden in HIDDEN_LAYER_OPTIONS:
            for lr in LEARNING_RATES:
                print(f"\nTrying hidden={hidden} activation={activation} lr={lr}")
                t0 = time.time()
                net = NeuralNetwork([n_features] + hidden + [N_CLASSES],
                                    activation=activation, seed=SEED)
                hist = net.fit(X_tr, Y_tr, X_val, Y_val, epochs=EPOCHS,
                               batch_size=BATCH_SIZE, learning_rate=lr)
                print(f"  done in {time.time() - t0:.0f}s, "
                      f"final val acc {hist['val_accuracy'][-1]:.4f}")
                if hist["val_accuracy"][-1] > best["val_acc"]:
                    best = {"val_acc": hist["val_accuracy"][-1], "net": net, "hist": hist,
                            "hidden": hidden, "lr": lr, "activation": activation}

    print(f"\nBEST: hidden={best['hidden']} lr={best['lr']} "
          f"activation={best['activation']} val_acc={best['val_acc']:.4f}")

    # 3) Test set is used ONCE, for the best model only
    net, hist = best["net"], best["hist"]
    test_probs = net.forward(X_te)
    y_pred = np.argmax(test_probs, axis=1)
    test_loss = float(cross_entropy(test_probs, Y_te))
    test_accuracy = float(np.mean(y_pred == y_te))
    print(f"TEST loss {test_loss:.4f} | TEST accuracy {test_accuracy:.4f}")

    # 4) Save results, weights, and best config for later use
    np.savez_compressed(
        "scratch_model_results.npz",
        y_test=y_te, y_pred=y_pred,
        test_loss=test_loss, test_accuracy=test_accuracy,
        train_loss=np.array(hist["train_loss"]), val_loss=np.array(hist["val_loss"]),
        train_accuracy=np.array(hist["train_accuracy"]),
        val_accuracy=np.array(hist["val_accuracy"]),
    )
    # weights (+ normalization stats) so predict() can reload the network
    np.savez("scratch_model_weights.npz", mean=mean, std=std,
             activation=best["activation"], layer_sizes=np.array(net.layer_sizes),
             **{f"W{i}": W for i, W in enumerate(net.weights)},
             **{f"b{i}": b for i, b in enumerate(net.biases)})
    with open("scratch_best_config.json", "w") as f:
        json.dump({"hidden": best["hidden"], "lr": best["lr"],
                   "activation": best["activation"], "epochs": EPOCHS,
                   "batch_size": BATCH_SIZE, "val_acc": best["val_acc"],
                   "test_acc": test_accuracy}, f, indent=2)
    print("saved: scratch_model_results.npz, scratch_model_weights.npz, scratch_best_config.json")


if __name__ == "__main__":
    main()
    
    
    
    
    
#==============================
#MEMBER 4
#==============================

# 1. Convert Labels to Class Indices


def to_class_indices(y):
    y = np.asarray(y)

    if y.ndim == 2:
        return np.argmax(y, axis=1)

    return y.astype(int).reshape(-1)


# 2. Accuracy


def accuracy_from_labels(y_true, y_pred):
    y_true = to_class_indices(y_true)
    y_pred = to_class_indices(y_pred)

    if len(y_true) == 0:
        return 0.0

    return np.mean(y_true == y_pred)


# 3. Confusion Matrix


def confusion_matrix(y_true, y_pred, num_classes=10):

    y_true = to_class_indices(y_true)
    y_pred = to_class_indices(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    if np.any((y_true < 0) | (y_true >= num_classes)):
        raise ValueError("Invalid class index in y_true")

    if np.any((y_pred < 0) | (y_pred >= num_classes)):
        raise ValueError("Invalid class index in y_pred")

    matrix = np.zeros((num_classes, num_classes), dtype=int)

    np.add.at(matrix, (y_true, y_pred), 1)

    return matrix



# 4. Precision, Recall and F1-Score


def precision_recall_f1(y_true, y_pred, num_classes=10):

    matrix = confusion_matrix(y_true, y_pred, num_classes)

    true_positive = np.diag(matrix)

    false_positive = np.sum(matrix, axis=0) - true_positive

    false_negative = np.sum(matrix, axis=1) - true_positive

    precision = np.divide(
        true_positive,
        true_positive + false_positive,
        out=np.zeros(num_classes, dtype=float),
        where=(true_positive + false_positive) != 0
    )

    recall = np.divide(
        true_positive,
        true_positive + false_negative,
        out=np.zeros(num_classes, dtype=float),
        where=(true_positive + false_negative) != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=float),
        where=(precision + recall) != 0
    )

    return {
        "confusion_matrix": matrix,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1,
        "macro_precision": np.mean(precision),
        "macro_recall": np.mean(recall),
        "macro_f1": np.mean(f1)
    }

# 5. Evaluate Predictions


def evaluate_predictions(y_true, y_pred, num_classes=10):

    metrics = precision_recall_f1(
        y_true,
        y_pred,
        num_classes
    )

    metrics["accuracy"] = accuracy_from_labels(
        y_true,
        y_pred
    )

    return metrics


# 6. Load Trained Model


def load_trained_model(NeuralNetwork, weights_path="scratch_model_weights.npz"):

    with np.load(weights_path, allow_pickle=True) as data:

        layer_sizes = data["layer_sizes"].astype(int).tolist()

        activation = data["activation"].item()

        mean = data["mean"].astype(np.float32)

        std = data["std"].astype(np.float32)

        model = NeuralNetwork(
            layer_sizes,
            activation=activation,
            seed=0
        )

        for i in range(len(model.weights)):

            model.weights[i] = data[f"W{i}"].copy()

            model.biases[i] = data[f"b{i}"].copy()

    return model, mean, std



def predict(test_sample, model, extract_features, mean, std, class_names, actual_class=None):
    features = extract_features(test_sample)
    features = np.asarray(features, dtype=np.float32)

    if features.ndim == 1:
        features = features.reshape(1, -1)

    features = ((features - mean) / std).astype(np.float32)

    probabilities = model.forward(features)

    predicted_index = int(np.argmax(probabilities[0]))
    predicted_class = class_names[predicted_index]
    probability = float(probabilities[0, predicted_index])

    print("Predicted Class:", predicted_class)
    print(f"Probability: {probability * 100:.2f}%")

    if actual_class is not None:
        print("Actual Class:", actual_class)

    return predicted_index, predicted_class, probabilities
    
    
    
    
    
# 1. Load the trained model
model, mean, std = load_trained_model(NeuralNetwork)

# 2. Load test data
_, _, _, _, X_test, y_test, CLASS_NAMES = load_fashion_mnist()

# 3. Test prediction on one image
predict(
    X_test[3], model, extract_features,
    mean, std, CLASS_NAMES,
    actual_class=CLASS_NAMES[int(y_test[3])]
)

# 4. Evaluate the whole test set
X_test_features = extract_features(X_test)
X_test_features = ((X_test_features - mean) / std).astype(np.float32)

probabilities = model.forward(X_test_features)
y_pred = np.argmax(probabilities, axis=1)

metrics = evaluate_predictions(y_test, y_pred, len(CLASS_NAMES))


print("\nEvaluation Results:")
print("Accuracy:", metrics["accuracy"])
print("Macro Precision:", metrics["macro_precision"])
print("Macro Recall:", metrics["macro_recall"])
print("Macro F1:", metrics["macro_f1"])



