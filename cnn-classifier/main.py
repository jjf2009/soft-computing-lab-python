"""Convolutional Neural Network (CNN) Classifier for Handwritten Digits (MNIST).

Soft Computing Lab - Experiment 10.
Architecture: Conv2D -> MaxPooling2D -> Conv2D -> MaxPooling2D -> Flatten -> Dense -> Softmax.
"""

import gzip
import os
import sys
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


def _load_idx_images(path):
  with gzip.open(path, "rb") as f:
    data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
  return data.reshape(-1, 28, 28)


def _load_idx_labels(path):
  with gzip.open(path, "rb") as f:
    return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def load_mnist_data():
  """Load MNIST from local cache if present, otherwise download via Keras."""
  # 1. Check local npz
  npz_candidates = [
      "mnist.npz",
      os.path.join(os.path.dirname(__file__), "mnist.npz"),
      os.path.expanduser("~/.keras/datasets/mnist.npz"),
  ]
  for p in npz_candidates:
    if os.path.exists(p):
      d = np.load(p)
      return (d["x_train"], d["y_train"]), (d["x_test"], d["y_test"])

  # 2. Check local idx files
  idx_candidates = [
      (
          "./mnist_data",
          "train_images.gz",
          "train_labels.gz",
          "test_images.gz",
          "test_labels.gz",
      ),
      (
          "./mnist_data",
          "train-images-idx3-ubyte.gz",
          "train-labels-idx1-ubyte.gz",
          "t10k-images-idx3-ubyte.gz",
          "t10k-labels-idx1-ubyte.gz",
      ),
  ]
  for folder, tr_i, tr_l, te_i, te_l in idx_candidates:
    paths = [os.path.join(folder, f) for f in (tr_i, tr_l, te_i, te_l)]
    if all(os.path.exists(p) for p in paths):
      return (
          (_load_idx_images(paths[0]), _load_idx_labels(paths[1])),
          (_load_idx_images(paths[2]), _load_idx_labels(paths[3])),
      )

  # 3. Fallback to automated fetch
  return tf.keras.datasets.mnist.load_data()


def build_model():
  model = models.Sequential([
      layers.Input(shape=(28, 28, 1)),
      layers.Conv2D(32, (3, 3), activation="relu", name="conv1"),
      layers.MaxPooling2D((2, 2)),
      layers.Conv2D(64, (3, 3), activation="relu", name="conv2"),
      layers.MaxPooling2D((2, 2)),
      layers.Flatten(),
      layers.Dense(64, activation="relu"),
      layers.Dropout(0.3),
      layers.Dense(10, activation="softmax"),
  ])
  model.compile(
      optimizer="adam",
      loss="sparse_categorical_crossentropy",
      metrics=["accuracy"],
  )
  return model


def main():
  print("=" * 60)
  print("MNIST Handwritten Digit Classifier (CNN)")
  print("=" * 60)

  (x_train, y_train), (x_test, y_test) = load_mnist_data()

  x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
  x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

  print(f"Training samples: {len(x_train)} | Test samples: {len(x_test)}")
  model = build_model()
  model.summary()

  print("\nTraining CNN for 5 epochs...")
  model.fit(
      x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=1
  )

  loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
  print("\n" + "=" * 60)
  print(f"Test Loss: {loss:.4f}")
  print(f"Test Accuracy: {accuracy * 100:.2f}%")
  print("=" * 60)


if __name__ == "__main__":
  main()
