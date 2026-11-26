import gzip
import os
import sys
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

tf.get_logger().setLevel("ERROR")
sys.stderr = open(os.devnull, "w")


def _load_idx_images(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def _load_idx_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def load_mnist_local():
    npz_candidates = [
        "mnist.npz",
        os.path.expanduser("~/.keras/datasets/mnist.npz"),
    ]
    for p in npz_candidates:
        if os.path.exists(p):
            d = np.load(p)
            return (d["x_train"], d["y_train"]), (d["x_test"], d["y_test"])

    idx_candidates = [
        ("./mnist_data", "train_images.gz", "train_labels.gz", "test_images.gz", "test_labels.gz"),
        ("./mnist_data", "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
    ]
    for folder, tr_i, tr_l, te_i, te_l in idx_candidates:
        paths = [os.path.join(folder, f) for f in (tr_i, tr_l, te_i, te_l)]
        if all(os.path.exists(p) for p in paths):
            return (
                (_load_idx_images(paths[0]), _load_idx_labels(paths[1])),
                (_load_idx_images(paths[2]), _load_idx_labels(paths[3])),
            )

    raise FileNotFoundError(
        "Local MNIST file not found. Place 'mnist.npz' in the current folder "
        "or put the 4 MNIST .gz files inside './mnist_data/'."
    )


def print_kernels(layer, title):
    weights, biases = layer.get_weights()
    print(f"\n--- {title} ---")
    for i in range(weights.shape[-1]):
        print(f"Kernel {i} (bias={biases[i]:.4f}):")
        print(np.round(weights[:, :, 0, i], 4))


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist_local()

    x_train = (x_train.astype("float32") / 255.0)[..., None]
    x_test = (x_test.astype("float32") / 255.0)[..., None]

    num_input_features = x_train[0].size
    print(f"Input features per image: {num_input_features} (shape {x_train.shape})")

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(8, (3, 3), activation="relu", name="conv1"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(16, (3, 3), activation="relu", name="conv2"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    conv1 = model.get_layer("conv1")
    print_kernels(conv1, "Initial Conv1 Kernels")

    model.fit(x_train, y_train, epochs=5, batch_size=64, verbose=0)

    print_kernels(conv1, "Learned Conv1 Kernels")

    _, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()