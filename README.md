# Soft Computing: Neural Networks, Fuzzy Logic, Evolutionary Optimization & Urban Drainage Analytics

[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](#environment-setup)
[![Frameworks](https://img.shields.io/badge/Stack-NumPy%20%7C%20TensorFlow%20%7C%20PySWMM%20%7C%20pymoo-orange.svg)](#environment-setup)
[![Field](https://img.shields.io/badge/Domain-Soft%20Computing%20%26%20Bio--Inspired%20AI-green.svg)](#overview)

A complete computational intelligence repository containing foundational implementations of artificial neural networks, fuzzy logic systems, metaheuristic algorithms, deep learning classifiers, and a real-world multi-objective evolutionary optimization project for urban drainage networks.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure & Syllabus Map](#repository-structure--syllabus-map)
- [Algorithmic Comparison Matrix](#algorithmic-comparison-matrix)
- [Environment Setup & Activation](#environment-setup--activation)
- [Module Highlights & Run Commands](#module-highlights--run-commands)
  - [1. McCulloch-Pitts Neuron](#1-mcculloch-pitts-neuron)
  - [2. Hebbian Learning Network](#2-hebbian-learning-network)
  - [3. Perceptron Learning Algorithm](#3-perceptron-learning-algorithm)
  - [4. Multilayer Perceptron & Backpropagation](#4-multilayer-perceptron--backpropagation)
  - [5. Fuzzy Set Operations](#5-fuzzy-set-operations)
  - [6. Mamdani Fuzzy Inference System](#6-mamdani-fuzzy-inference-system)
  - [7. Genetic Algorithm for Continuous Optimization](#7-genetic-algorithm-for-continuous-optimization)
  - [8. Particle Swarm Optimization (PSO)](#8-particle-swarm-optimization-pso)
  - [9. Traveling Salesperson Problem via Permutation GA](#9-traveling-salesperson-problem-via-permutation-ga)
  - [10. Convolutional Neural Network (CNN) Classifier](#10-convolutional-neural-network-cnn-classifier)
  - [Featured Project: Drainage Network Optimization](#featured-project-drainage-network-optimization)
- [Frequently Asked Questions (FAQ)](#frequently-asked-questions-faq)
- [References & Citations](#references--citations)

---

## Overview

**Soft Computing** combines tolerant, biologically-inspired methodologies to solve complex, non-linear, and computationally hard real-world problems. Unlike hard computing which demands exact analytical precision, soft computing leverages:

1. **Neural Networks**: Approximating complex mapping and learning from iterative feedback.
2. **Fuzzy Inference**: Reasoning under uncertainty, vagueness, and continuous linguistic variables.
3. **Evolutionary & Swarm Optimization**: Global heuristic search across high-dimensional, multi-modal landscapes.

Each module in this repository is designed to be transparent, exposing step-by-step mathematical computations (weight vectors, activation potentials, delta corrections, and Pareto fronts) rather than acting as a black box.

---

## Repository Structure & Syllabus Map

All practical experiments follow standard soft computing course outcomes (ANNs, Fuzzy Systems, Genetic & Swarm Heuristics, Deep Learning).

| Exp # | Directory | Core Topic & Implementation Scope | Primary Dependencies |
|:---:|:---|:---|:---|
| **01** | [`mcculloch-pitts/`](mcculloch-pitts) | Threshold-based binary logic gates (AND, OR, NAND, NOR, XOR network) | Pure Python Standard Library |
| **02** | [`hebb-net/`](hebb-net) | Correlation-based unsupervised associative learning with bipolar representation | Pure Python Standard Library |
| **03** | [`perceptron/`](perceptron) | Supervised linear classifier with step-by-step vector delta weight updates | NumPy |
| **04** | [`backpropagation/`](backpropagation) | Multilayer feedforward network (2-2-1) with sigmoid activation and gradient descent | Pure Python Standard Library |
| **05** | [`fuzzy-set-operations/`](fuzzy-set-operations) | Zadeh operators, algebraic sum/product, bounded sum, and max-min / max-product compositions | Pure Python Standard Library |
| **06** | [`fuzzy-inference/`](fuzzy-inference) | Mamdani FIS for service tipping: fuzzification, rule evaluation, centroid defuzzification | Pure Python Standard Library |
| **07** | [`genetic-algorithm/`](genetic-algorithm) | Binary chromosome evolution (roulette selection, single-point crossover, elitism) | Pure Python Standard Library |
| **08** | [`particle-swarm-optimization/`](particle-swarm-optimization) | Swarm velocity-position updates with cognitive/social attraction on continuous spaces | Pure Python Standard Library |
| **09** | [`tsp-genetic-algorithm/`](tsp-genetic-algorithm) | Combinatorial tour optimization with Order Crossover (OX) and tournament selection | Pure Python Standard Library |
| **10** | [`cnn-classifier/`](cnn-classifier) | Deep convolutional network classifying MNIST handwritten digits with feature inspection | TensorFlow / Keras |
| **Project** | [`drainage-network-optimization/`](drainage-network-optimization) | Multi-objective conduit pruning on the Bellinge urban network using NSGA-II, MOEA/D, and PySWMM | PySWMM, pymoo, NetworkX |

> *Note on directory naming*: Descriptive names (`mcculloch-pitts`, `perceptron`, `backpropagation`) are primary. Backward-compatible symlinks (`expt1`, `expt2`, `expt3`) are maintained to preserve existing workflows.

---

## Algorithmic Comparison Matrix

| Algorithm | Paradigm | Learning / Search Mechanism | Convergence Property | Linearity Limit |
|:---|:---|:---|:---|:---|
| **McCulloch-Pitts** | Threshold Gate | Fixed weights, manual thresholding | Instantaneous (non-adaptive) | Linearly separable only |
| **Hebb Net** | Associative Net | Unsupervised outer-product accumulation | 1-pass over patterns | Linearly separable only |
| **Perceptron** | Supervised Linear | Error-driven delta correction rule | Converges in finite steps if separable | Strictly linear hyperplanes |
| **Backpropagation** | Supervised Non-linear | Chain-rule gradient descent on MSE loss | Asymptotic convergence to local minima | Solves non-linear topologies |
| **Fuzzy Inference (Mamdani)** | Rule-based Soft Logic | Interpolative reasoning via membership grades | Deterministic continuous mapping | Non-linear fuzzy manifold |
| **Genetic Algorithm** | Evolutionary Heuristic | Population-based selection, crossover, mutation | Stochastic asymptotic global search | Global exploration (non-convex) |
| **Particle Swarm (PSO)** | Swarm Intelligence | Continuous vector trajectory modification | Rapid collaborative convergence | Global exploration (non-convex) |
| **NSGA-II / MOEA/D** | Multi-objective Evolutionary | Non-dominated sorting / Decomposition | Pareto-optimal front approximation | Multi-criterion constrained trade-offs |

---

## Environment Setup & Activation

The repository provides a consolidated Python 3.12 virtual environment configured with all necessary numerical, optimization, and hydraulic modeling libraries:

```bash
# Clone the repository
git clone https://github.com/jjf2009/soft-computing-lab-python.git
cd soft-computing-lab-python

# Activate the dedicated Python 3.12 environment
source /home/jjf2009/Desktop/Projects/College/SC/drainage-network-optimization/.venv/bin/activate

# Verify critical packages
python -c "import numpy, scipy, pymoo, pyswmm; print('All core modules loaded successfully.')"
```

To run individual experiments outside the pre-configured virtual environment, standard Python 3.9+ with `numpy` suffices for experiments 1–9. Experiment 10 requires `tensorflow`, and the drainage optimization project requires `pyswmm` and `pymoo`.

---

## Module Highlights & Run Commands

### 1. McCulloch-Pitts Neuron
- **Folder**: [`mcculloch-pitts/`](mcculloch-pitts)
- **Concept**: Computes $y = \mathbf{1}(\sum w_i x_i \ge \theta)$. Implements single-neuron models for AND and OR, and multi-layer combinations for XOR.
- **Run**:
  ```bash
  python mcculloch-pitts/main.py
  ```

### 2. Hebbian Learning Network
- **Folder**: [`hebb-net/`](hebb-net)
- **Concept**: Implements $w_i \leftarrow w_i + x_i t$ and $b \leftarrow b + t$ on bipolar inputs ($\{-1, +1\}$) for associative recall.
- **Run**:
  ```bash
  python hebb-net/main.py
  ```

### 3. Perceptron Learning Algorithm
- **Folder**: [`perceptron/`](perceptron)
- **Concept**: Adapts weights via $w \leftarrow w \pm 2c x$ upon classification error using the sign activation function.
- **Run**:
  ```bash
  python perceptron/main.py
  ```

### 4. Multilayer Perceptron & Backpropagation
- **Folder**: [`backpropagation/`](backpropagation)
- **Concept**: 2-2-1 network topology using logistic sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$, backward error propagation, and delta updates.
- **Run**:
  ```bash
  python backpropagation/main.py
  ```

### 5. Fuzzy Set Operations
- **Folder**: [`fuzzy-set-operations/`](fuzzy-set-operations)
- **Concept**: Evaluates union ($\max$), intersection ($\min$), complement ($1 - \mu$), difference, algebraic sum/product, bounded sum, and relation compositions.
- **Run**:
  ```bash
  python fuzzy-set-operations/main.py
  ```

### 6. Mamdani Fuzzy Inference System
- **Folder**: [`fuzzy-inference/`](fuzzy-inference)
- **Concept**: Maps food quality and service ratings to a restaurant gratuity using triangular membership functions, Mamdani min-max inference, and centroid defuzzification.
- **Run**:
  ```bash
  python fuzzy-inference/main.py
  ```

### 7. Genetic Algorithm for Continuous Optimization
- **Folder**: [`genetic-algorithm/`](genetic-algorithm)
- **Concept**: Binary string chromosome decoding, roulette-wheel selection, single-point crossover, bit-flip mutation, and elitism.
- **Run**:
  ```bash
  python genetic-algorithm/main.py
  ```

### 8. Particle Swarm Optimization (PSO)
- **Folder**: [`particle-swarm-optimization/`](particle-swarm-optimization)
- **Concept**: Simulates cognitive ($c_1$) and social ($c_2$) acceleration weights governing particle movement towards global best positions.
- **Run**:
  ```bash
  python particle-swarm-optimization/main.py
  # Alternate 1D multimodal benchmark:
  python particle-swarm-optimization/main2.py
  ```

### 9. Traveling Salesperson Problem via Permutation GA
- **Folder**: [`tsp-genetic-algorithm/`](tsp-genetic-algorithm)
- **Concept**: Permutation-encoded Genetic Algorithm utilizing Order Crossover (OX), swap mutation, and tournament selection for TSP tour minimization.
- **Run**:
  ```bash
  python tsp-genetic-algorithm/main.py
  ```

### 10. Convolutional Neural Network (CNN) Classifier
- **Folder**: [`cnn-classifier/`](cnn-classifier)
- **Concept**: 2D convolution and max-pooling pipelines for 10-class handwritten digit recognition on MNIST, featuring layer kernel analysis.
- **Run**:
  ```bash
  python cnn-classifier/main.py
  ```

---

### Featured Project: Drainage Network Optimization

Located in [`drainage-network-optimization/`](drainage-network-optimization), this research mini-project applies evolutionary multi-objective optimization to prune redundant conduits in the Bellinge stormwater drainage network.

- **Objective 1 ($f_1$)**: Network footprint (active conduits + node overhead).
- **Objective 2 ($f_2$)**: Total infrastructure conduit length.
- **Objective 3 ($f_3$)**: Hydrodynamic flood volume and surcharge hours simulated via **EPA SWMM / PySWMM**.
- **Algorithms**: Comparative benchmark of Genetic Algorithm (GA), NSGA-II, and MOEA/D with Hypervolume indicator validation.

To run the pipeline smoke test:
```bash
cd drainage-network-optimization
python -m src.common
```

---

## Frequently Asked Questions (FAQ)

### What distinguishes Soft Computing from Classical Hard Computing?
Hard computing requires exact analytical formulations, precise numerical inputs, and yields binary true/false solutions. Soft computing tolerates imprecision, uncertainty, partial truth, and non-differentiable landscapes to achieve robust, low-cost solutions for complex systems.

### Why does a single-layer Perceptron fail on the XOR gate?
The XOR logic function is not linearly separable; no single straight decision boundary (hyperplane) can divide inputs into correct classification regions. Multilayer architectures (such as the 2-2-1 network in [`backpropagation/`](backpropagation)) introduce non-linear activations in hidden layers to resolve non-linear geometries.

### How does Order Crossover (OX) preserve validity in TSP chromosomes?
Standard crossover produces duplicate cities and omitted stops in permutation chromosomes. Order Crossover copies a consecutive sub-segment from the first parent, then fills remaining city slots in the relative order of appearance from the second parent, ensuring every city appears exactly once.

### What is the role of PySWMM in the drainage network project?
PySWMM provides Python bindings to the EPA Storm Water Management Model (SWMM) computational engine. In the optimization loop, candidate conduit configurations are converted to `.inp` hydraulic models and evaluated dynamically against design rainfall storms to measure flood volume.

---

## References & Citations

1. McCulloch, W. S., & Pitts, W. (1943). *A logical calculus of the ideas immanent in nervous activity*. The Bulletin of Mathematical Biophysics, 5(4), 115-133.
2. Hebb, D. O. (1949). *The Organization of Behavior*. John Wiley & Sons.
3. Rosenblatt, F. (1958). *The perceptron: A probabilistic model for information storage and organization in the brain*. Psychological Review, 65(6), 386-408.
4. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). *Learning representations by back-propagating errors*. Nature, 323(6088), 533-536.
5. Zadeh, L. A. (1965). *Fuzzy sets*. Information and Control, 8(3), 338-353.
6. Mamdani, E. H. (1974). *Application of fuzzy algorithms for control of simple dynamic plant*. Proceedings of the Institution of Electrical Engineers, 121(12), 1585-1588.
7. Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). *A fast and elitist multiobjective genetic algorithm: NSGA-II*. IEEE Transactions on Evolutionary Computation, 6(2), 182-197.
8. Rossman, L. A. (2015). *Storm Water Management Model User's Manual Version 5.1*. U.S. Environmental Protection Agency.
