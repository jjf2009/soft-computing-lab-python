# McCulloch-Pitts Artificial Neuron

## Overview
Implementation of the foundational threshold logic unit proposed by Warren McCulloch and Walter Pitts (1943). The neuron computes a weighted aggregation of binary inputs and fires if the sum reaches or exceeds a preset threshold $\theta$:

$$y = \begin{cases} 1 & \text{if } \sum_{i=1}^n w_i x_i \ge \theta \\ 0 & \text{otherwise} \end{cases}$$

## Implemented Gate Models
- **AND Gate**: Requires all excitatory inputs active; higher threshold ($\theta = n$).
- **OR Gate**: Fires when at least one input is active; low threshold ($\theta = 1$).
- **NAND / NOR Gates**: Constructed using an excitatory primary stage followed by an inhibitory inverter stage.
- **XOR Gate**: Demonstrates the linear separability constraint; computed using a two-layer compound network.

## Execution
```bash
python mcculloch-pitts/main.py
```
*(Also accessible via legacy path `expt1/main.py`)*
