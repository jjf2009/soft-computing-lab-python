# Genetic Algorithm for Multimodal Optimization

## Overview
This module demonstrates an evolutionary search algorithm applied to non-linear continuous optimization. It maximizes the multimodal objective function:

$$f(x) = x \cdot \sin(10\pi x) + 2 \quad \text{for } x \in [0, 1]$$

## Encoding and Operators
- **Chromosome Representation**: 10-bit binary genotype decoded to real values in the range $[0, 1]$.
- **Fitness Evaluation**: Objective evaluation with positive scaling.
- **Selection**: Roulette-wheel proportionate selection mechanism.
- **Crossover**: Single-point crossover with probability $p_c = 0.8$.
- **Mutation**: Bit-flip mutation with rate $p_m = 1 / L$ ($0.10$).
- **Elitism**: Best individual preserved directly across generations.

## Execution
```bash
python genetic-algorithm/main.py
```
