import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (96, 96)
CACHE_FILE = "fashion_mnist_features.npz"

_backbone = None


def get_backbone():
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
    imgs = np.asarray(images, dtype=np.float32)

    # handle single image (28, 28) or batch (N, 28, 28)
    if imgs.ndim == 2:
        imgs = imgs[np.newaxis, ..., np.newaxis]
    elif imgs.ndim == 3:
        imgs = imgs[np.newaxis, ...] if imgs.shape[-1] in (1, 3) else imgs[..., np.newaxis]

    # Member 1 scales pixels to [0, 1], MobileNetV2 preprocess_input expects [0, 255]
    needs_scaling = imgs.max() <= 1.0

    model = get_backbone()
    features = []

    for i in range(0, len(imgs), batch_size):
        batch = tf.convert_to_tensor(imgs[i : i + batch_size])
        if needs_scaling:
            batch = batch * 255.0
        if batch.shape[-1] == 1:
            batch = tf.image.grayscale_to_rgb(batch)

        batch = tf.image.resize(batch, IMG_SIZE)
        batch = preprocess_input(batch)

        out = model(batch, training=False).numpy()
        features.append(out)

    return np.vstack(features).astype(np.float32)


def normalize_features(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


def load_or_extract_features(cache_path=CACHE_FILE, flip_train=False):
    if os.path.exists(cache_path):
        data = np.load(cache_path)
        return {
            "X_train": data["X_train"],
            "y_train": data["y_train"],
            "X_val": data["X_val"],
            "y_val": data["y_val"],
            "X_test": data["X_test"],
            "y_test": data["y_test"],
            "mean": data["mean"],
            "std": data["std"],
            "class_names": data["class_names"].tolist(),
        }

    from fashion_mnist_member1_pipeline import load_fashion_mnist

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_fashion_mnist(
        flip_train=flip_train
    )

    print("Extracting train features...")
    X_train_f = extract_features(X_train)
    print("Extracting val features...")
    X_val_f = extract_features(X_val)
    print("Extracting test features...")
    X_test_f = extract_features(X_test)

    # compute stats on train split
    mean = X_train_f.mean(axis=0).astype(np.float32)
    std = (X_train_f.std(axis=0) + 1e-8).astype(np.float32)

    np.savez_compressed(
        cache_path,
        X_train=X_train_f,
        y_train=y_train,
        X_val=X_val_f,
        y_val=y_val,
        X_test=X_test_f,
        y_test=y_test,
        mean=mean,
        std=std,
        class_names=np.array(class_names),
    )
    print(f"Saved cached features to {cache_path}")

    return {
        "X_train": X_train_f,
        "y_train": y_train,
        "X_val": X_val_f,
        "y_val": y_val,
        "X_test": X_test_f,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "class_names": class_names,
    }


if __name__ == "__main__":
    data = load_or_extract_features()
    print("Train:", data["X_train"].shape, data["X_train"].dtype)
    print("Val:  ", data["X_val"].shape, data["X_val"].dtype)
    print("Test: ", data["X_test"].shape, data["X_test"].dtype)

    # quick check for single-sample extraction (for predict())
    from fashion_mnist_member1_pipeline import load_fashion_mnist

    _, _, _, _, X_test_raw, _, _ = load_fashion_mnist()
    sample_feat = extract_features(X_test_raw[0])
    print("Single sample:", sample_feat.shape)
    assert np.allclose(sample_feat[0], data["X_test"][0], atol=1e-4)




# MEMBER 5

import matplotlib.pyplot as plt



def build_builtin_model(input_dim, num_classes=10):

    model = tf.keras.Sequential([

        layers.Input(shape=(input_dim,)),

        layers.Dense(256, activation='relu'),

        layers.Dropout(0.3),

        layers.Dense(128, activation='relu'),

        layers.Dropout(0.2),

        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_builtin_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=30,
    batch_size=128
):

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )

    return history


def plot_results(history):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['loss'],
        label='Training Loss'
    )

    plt.plot(
        history.history['val_loss'],
        label='Validation Loss'
    )

    plt.title('Training vs Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('builtin_loss.png')
    plt.show()

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['accuracy'],
        label='Training Accuracy'
    )

    plt.plot(
        history.history['val_accuracy'],
        label='Validation Accuracy'
    )

    plt.title('Training vs Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('builtin_accuracy.png')
    plt.show()


if __name__ == "__main__":

    print("\n========== LOADING FEATURES ==========")

    data = load_or_extract_features()

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    mean = data["mean"]
    std = data["std"]

    X_train = normalize_features(X_train, mean, std)
    X_val = normalize_features(X_val, mean, std)
    X_test = normalize_features(X_test, mean, std)

    print("Training Features:", X_train.shape)
    print("Validation Features:", X_val.shape)
    print("Testing Features:", X_test.shape)

    input_dim = X_train.shape[1]

    print("\nInput Dimension:", input_dim)

    print("\n========== BUILDING MODEL ==========")

    model = build_builtin_model(input_dim)

    model.summary()

    print("\n========== TRAINING MODEL ==========")

    history = train_builtin_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=30,
        batch_size=128
    )

    print("\n========== PLOTTING RESULTS ==========")

    plot_results(history)

    print("\n========== TEST EVALUATION ==========")

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_accuracy)

    print("\n========== GENERATING PREDICTIONS ==========")

    predictions = model.predict(X_test)

    y_pred = np.argmax(predictions, axis=1)

    print("Predictions Shape:", y_pred.shape)

    np.savez_compressed(
        "builtin_model_results.npz",

        y_test=y_test,
        y_pred=y_pred,

        test_loss=test_loss,
        test_accuracy=test_accuracy,

        train_loss=np.array(history.history['loss']),
        val_loss=np.array(history.history['val_loss']),

        train_accuracy=np.array(history.history['accuracy']),
        val_accuracy=np.array(history.history['val_accuracy'])
    )

    model.save("builtin_fashion_model.keras")

    print("\n========== COMPLETED ==========")
    print("Results saved successfully!")
    print("Model saved successfully!")

    