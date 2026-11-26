# Multilayer Perceptron & Backpropagation

## Overview
Implementation of the error backpropagation algorithm for training feedforward artificial neural networks with non-linear sigmoid activation functions.

## Network Topology (2-2-1)
- **Input Layer**: 2 features ($x_1, x_2$)
- **Hidden Layer**: 2 neurons ($h_1, h_2$) with hidden weight matrix $V$
- **Output Layer**: 1 neuron with output weight vector $W$
- **Activation Function**: Logistic sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$
- **Derivative**: $\sigma'(z) = y(1 - y)$

## Mathematical Workflow
1. **Forward Propagation**:
   $$h_j = \sigma\left(\sum_i x_i v_{ij}\right), \quad \hat{y} = \sigma\left(\sum_j h_j w_j\right)$$
2. **Error Calculation**:
   $$E = \frac{1}{2} (y_{\text{target}} - \hat{y})^2$$
3. **Gradient Computation**:
   $$\delta_{\text{out}} = (y_{\text{target}} - \hat{y}) \cdot \hat{y}(1 - \hat{y})$$
   $$\delta_{h_j} = \left(w_j \cdot \delta_{\text{out}}\right) \cdot h_j(1 - h_j)$$
4. **Weight Updates**:
   $$w_j \leftarrow w_j + \alpha \cdot \delta_{\text{out}} \cdot h_j$$
   $$v_{ij} \leftarrow v_{ij} + \alpha \cdot \delta_{h_j} \cdot x_i$$

## Execution
```bash
python backpropagation/main.py
```
*(Also accessible via legacy path `expt3/main.py`)*
