# Fashion-MNIST Course Project

Loads Fashion-MNIST (28x28 grayscale images, 10 classes), checks that values and shapes are valid, splits the training set into 54k train and 6k validation (seed 42), adds optional horizontal flip on train only, and scales pixels to `[0, 1]`. Labels are integers (`0–9`), with `to_one_hot` if needed.

## Team Roles

| Member | Main Task | Supporting Task |
| :--- | :--- | :--- |
| Member 1 (Data) | Load, clean, split (54k/6k/10k), normalize, and optionally augment Fashion-MNIST | Help test `predict()` on new samples |
| Member 2 (Features) | Implement `extract_features()` with a pretrained backbone (e.g., ResNet/VGG) | Cache features so others do not re-run extraction |
| Member 3 (Scratch NN Core) | Adapt the Assignment #2 network (forward, backprop, updates, training loop) | Tune hyperparameters (lr, layers, epochs) |
| Member 4 (Scratch NN Support) | Implement `predict()`, activations, softmax/loss, and evaluation metrics | Help debug Member 3's gradients and training |
| Member 5 (Built-in + Plots) | Train a TensorFlow/PyTorch model on the same features | Write `plot_results()` from scratch (loss & accuracy) |
| Member 6 (Report + Integration) | Generate classification reports & confusion matrices and build the PDF report | Merge into one `.py` file, name it properly, and run end-to-end |

## Data Contract
- `X_train`, `X_val`, `X_test`: `(54000, 28, 28)`, `(6000, 28, 28)`, `(10000, 28, 28)` in `float32` `[0, 1]`
- `y_train`, `y_val`, `y_test`: integer labels `0–9` (`to_one_hot()` helper available)
- `CLASS_NAMES`: 10 Fashion-MNIST class names

## Usage
```python
from fashion_mnist_member1_pipeline_v3 import load_fashion_mnist, to_one_hot

X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_fashion_mnist()
y_train_oh = to_one_hot(y_train)
