"""Backpropagation Neural Network implementation.

Experiment 4: Multilayer Perceptron training with Backpropagation algorithm.
Architecture: 2 Input neurons -> 2 Hidden neurons (sigmoid) -> 1 Output neuron (sigmoid).
"""

import math
from typing import Tuple


def sigmoid(net: float) -> float:
  """Compute standard logistic sigmoid activation."""
  return 1.0 / (1.0 + math.exp(-net))


def sigmoid_grad(y: float) -> float:
  """Derivative of logistic sigmoid function with respect to net input."""
  return y * (1.0 - y)


def get_float(prompt: str, default: float) -> float:
  """Helper to read float input with fallback default value."""
  val = input(f"{prompt} [{default}]: ").strip()
  if not val:
    return default
  return float(val)


def train_step(
    x1: float,
    x2: float,
    v11: float,
    v12: float,
    v21: float,
    v22: float,
    w1: float,
    w2: float,
    target: float,
    alpha: float,
) -> Tuple[float, float, float, float, float, float, float, float, float]:
  """Perform one forward pass, error computation, and gradient backpropagation update."""
  # Forward pass to hidden layer
  h1_in = x1 * v11 + x2 * v12
  h1 = sigmoid(h1_in)

  h2_in = x1 * v21 + x2 * v22
  h2 = sigmoid(h2_in)

  # Forward pass to output layer
  out_in = h1 * w1 + h2 * w2
  out = sigmoid(out_in)

  # Mean Squared Error for single pattern
  error = 0.5 * (target - out) ** 2

  # Error gradients (delta terms)
  grad_out = (target - out) * sigmoid_grad(out)
  grad_h1 = w1 * grad_out * sigmoid_grad(h1)
  grad_h2 = w2 * grad_out * sigmoid_grad(h2)

  # Weight updates
  w1_new = w1 + alpha * grad_out * h1
  w2_new = w2 + alpha * grad_out * h2

  v11_new = v11 + alpha * grad_h1 * x1
  v12_new = v12 + alpha * grad_h1 * x2
  v21_new = v21 + alpha * grad_h2 * x1
  v22_new = v22 + alpha * grad_h2 * x2

  return out, error, v11_new, v12_new, v21_new, v22_new, w1_new, w2_new, out


def main():
  print("=" * 60)
  print("Backpropagation Neural Network (2-2-1 Architecture)")
  print("Press Enter to accept standard sample parameters.")
  print("=" * 60)

  try:
    in1 = get_float("Enter x1", 0.05)
    in2 = get_float("Enter x2", 0.10)

    a11 = get_float("Enter v11 (input1 -> hidden1)", 0.15)
    a12 = get_float("Enter v12 (input2 -> hidden1)", 0.20)
    a21 = get_float("Enter v21 (input1 -> hidden2)", 0.25)
    a22 = get_float("Enter v22 (input2 -> hidden2)", 0.30)

    b1 = get_float("Enter w1 (hidden1 -> output)", 0.40)
    b2 = get_float("Enter w2 (hidden2 -> output)", 0.50)

    alpha = get_float("Enter learning rate alpha", 0.5)
    target = get_float("Enter target output", 0.01)
    tol = get_float("Enter error tolerance threshold", 0.001)
  except (ValueError, EOFError):
    print("\nUsing standard defaults due to non-interactive environment.")
    in1, in2 = 0.05, 0.10
    a11, a12, a21, a22 = 0.15, 0.20, 0.25, 0.30
    b1, b2 = 0.40, 0.50
    alpha, target, tol = 0.5, 0.01, 0.001

  itr = 0
  err = float("inf")
  out = 0.0

  while err > tol and itr < 10000:
    itr += 1
    out, err, a11, a12, a21, a22, b1, b2, out = train_step(
        in1, in2, a11, a12, a21, a22, b1, b2, target, alpha
    )

    if itr <= 5 or itr % 100 == 0 or err <= tol:
      print(f"\nEpoch {itr}")
      print(f"Output = {out:.6f} | Error = {err:.6f}")
      print(f"Hidden weights V: v11={a11:.4f}, v12={a12:.4f}, v21={a21:.4f}, v22={a22:.4f}")
      print(f"Output weights W: w1={b1:.4f}, w2={b2:.4f}")

  print("\n" + "=" * 60)
  print("Training Complete!")
  print(f"Total Epochs: {itr}")
  print(f"Final Output: {out:.6f} (Target: {target:.6f})")
  print(f"Final Error: {err:.8f}")
  print(f"Final Hidden Weights V: [{a11:.4f}, {a12:.4f}, {a21:.4f}, {a22:.4f}]")
  print(f"Final Output Weights W: [{b1:.4f}, {b2:.4f}]")
  print("=" * 60)


if __name__ == "__main__":
  main()
