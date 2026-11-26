# Perceptron Learning Algorithm

## Overview
Implementation of Frank Rosenblatt's discrete Perceptron learning rule (1958) showing step-by-step vector weight adaptations.

## Learning Rule Formulation
For input vector $x$ and target label $d \in \{-1, +1\}$:
1. Compute linear activation:
   $$\text{net} = w^T x$$
2. Evaluate bipolar step function:
   $$y = \text{sgn}(\text{net}) = \begin{cases} +1 & \text{if } \text{net} \ge 0 \\ -1 & \text{if } \text{net} < 0 \end{cases}$$
3. Weight modification:
   - If $y = d$: No update ($\Delta w = 0$).
   - If $d = +1$ and $y = -1$: $w \leftarrow w + 2c x$
   - If $d = -1$ and $y = +1$: $w \leftarrow w - 2c x$

where $c > 0$ denotes the learning rate.

## Execution
```bash
python perceptron/main.py
```
*(Also accessible via legacy path `expt2/main.py`)*
