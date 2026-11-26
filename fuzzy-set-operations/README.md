# Fuzzy Set Operations & Relational Compositions

## Overview
This module implements core operations and fuzzy relational compositions on discrete fuzzy sets where elements have continuous membership values $\mu(x) \in [0, 1]$.

## Mathematical Operations
1. **Union ($A \cup B$)**: $\mu_{A \cup B}(x) = \max(\mu_A(x), \mu_B(x))$
2. **Intersection ($A \cap B$)**: $\mu_{A \cap B}(x) = \min(\mu_A(x), \mu_B(x))$
3. **Complement ($\bar{A}$)**: $\mu_{\bar{A}}(x) = 1 - \mu_A(x)$
4. **Difference ($A - B$)**: $\mu_{A - B}(x) = \min(\mu_A(x), 1 - \mu_B(x))$
5. **Algebraic Sum ($A \oplus B$)**: $\mu_A(x) + \mu_B(x) - \mu_A(x)\mu_B(x)$
6. **Algebraic Product ($A \cdot B$)**: $\mu_A(x) \cdot \mu_B(x)$
7. **Bounded Sum**: $\min(1, \mu_A(x) + \mu_B(x))$

## Fuzzy Compositions
- **Max-Min Composition ($R \circ S$)**:
  $$(R \circ S)(i, j) = \max_k \min(R(i, k), S(k, j))$$
- **Max-Product Composition**:
  $$(R \circ S)(i, j) = \max_k (R(i, k) \cdot S(k, j))$$

## Execution
```bash
python fuzzy-set-operations/main.py
```
