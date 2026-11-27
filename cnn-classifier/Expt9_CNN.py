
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
# sys.stderr = open(os.devnull, "w")


# Load images from compressed IDX files
def read_images(file_path):
    with gzip.open(file_path, "rb") as file:
        images = np.frombuffer(file.read(), dtype=np.uint8, offset=16)

    return images.reshape(-1, 28, 28)


# Load labels from compressed IDX files
def read_labels(file_path):
    with gzip.open(file_path, "rb") as file:
        labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8)

    return labels


# Load MNIST dataset from local storage or download if missing
def get_dataset():

    files = [
        "mnist.npz",
        os.path.join(os.path.dirname(__file__), "mnist.npz"),
        os.path.expanduser("~/.keras/datasets/mnist.npz")
    ]

    for path in files:
        if os.path.exists(path):
            data = np.load(path)

            return (
                (data["x_train"], data["y_train"]),
                (data["x_test"], data["y_test"])
            )

    folders = [
        ("train_images.gz", "train_labels.gz",
         "test_images.gz", "test_labels.gz"),

        ("train-images-idx3-ubyte.gz",
         "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz",
         "t10k-labels-idx1-ubyte.gz")
    ]

    for names in folders:
        paths = [os.path.join("./mnist_data", name) for name in names]

        if all(os.path.exists(path) for path in paths):

            return (
                (read_images(paths[0]), read_labels(paths[1])),
                (read_images(paths[2]), read_labels(paths[3]))
            )

    try:
        return tf.keras.datasets.mnist.load_data()
    except Exception:
        raise FileNotFoundError("MNIST dataset not found locally and could not be downloaded.")


# Display convolution kernels and their biases
def show_filters(conv_layer, heading):

    weights, biases = conv_layer.get_weights()

    print("\n---", heading, "---")

    for index in range(weights.shape[-1]):

        print(f"Kernel {index} (bias={biases[index]:.4f}):")

        print(np.round(weights[:, :, 0, index], 4))


# Main program
def run_cnn():

    # Load training and testing data
    (train_images, train_labels), (test_images, test_labels) = get_dataset()

    # Normalize image pixels
    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0

    # Add grayscale channel
    train_images = train_images[..., np.newaxis]
    test_images = test_images[..., np.newaxis]

    print(
        f"Input features per image: {train_images[0].size} "
        f"(shape {train_images.shape})"
    )

    # Define CNN architecture
    cnn = models.Sequential([

        layers.Input(shape=(28, 28, 1)),

        layers.Conv2D(8, (3, 3), activation="relu", name="conv1"),

        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Conv2D(16, (3, 3), activation="relu", name="conv2"),

        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Flatten(),

        layers.Dense(64, activation="relu"),

        layers.Dense(10, activation="softmax")
    ])

    # Compile the model
    cnn.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Display initial convolution kernels
    first_layer = cnn.get_layer("conv1")

    show_filters(first_layer, "Initial Conv1 Kernels")

    # Train the CNN
    cnn.fit(
        train_images,
        train_labels,
        epochs=5,
        batch_size=64,
        verbose=0
    )

    # Display learned convolution kernels
    show_filters(first_layer, "Learned Conv1 Kernels")

    # Test model performance
    loss, accuracy = cnn.evaluate(
        test_images,
        test_labels,
        verbose=0
    )

    print(f"\nTest accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    run_cnn()
