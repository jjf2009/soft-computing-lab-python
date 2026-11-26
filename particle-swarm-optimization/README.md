# Particle Swarm Optimization (PSO)

## Overview
This module demonstrates stochastic population-based optimization modeled after coordinated collective behavior (flocking).

## Dynamics
Each particle updates its velocity vector and position at discrete step $t$:

$$v_i(t+1) = w \cdot v_i(t) + c_1 r_1 (p_{\text{best}, i} - x_i(t)) + c_2 r_2 (g_{\text{best}} - x_i(t))$$
$$x_i(t+1) = x_i(t) + v_i(t+1)$$

- $w$: Inertia weight regulating momentum.
- $c_1$: Cognitive acceleration coefficient.
- $c_2$: Social swarm attraction coefficient.
- $r_1, r_2 \sim U(0, 1)$: Uniform stochastic factors.

## Included Benchmarks
1. **Multidimensional Sphere Minimization (`main.py`)**:
   $$f(x) = \sum_{j=1}^D x_j^2 \quad \text{optimum at origin } (0, 0)$$
2. **1D Multimodal Maximization (`main2.py`)**:
   $$f(x) = x \cdot \sin(10\pi x) + 2$$

## Execution
```bash
# Run 2D Sphere minimization
python particle-swarm-optimization/main.py

# Run 1D multimodal maximization
python particle-swarm-optimization/main2.py
```
