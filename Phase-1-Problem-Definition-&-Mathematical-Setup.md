# Phase 1 --- Problem Definition & Mathematical Setup {#phase-1-problem-definition-mathematical-setup .unnumbered}

This phase establishes the precise mathematical formulation needed to
train a one-hidden-layer neural network using BFGS and L-BFGS.
Completing this phase ensures that the optimization algorithms receive a
correct and well-defined objective function and gradient.

# Model Architecture

## Input and Output Dimensions

-   Input dimension: $784$ (flattened MNIST image)

-   Hidden layer size: $H$ (typically $H = 50$ or $H = 100$)

-   Output dimension: $10$ (digit classes)

## Activation and Output Functions

Hidden-layer activation: $$h = \tanh(z_1)$$

Output-layer activation (softmax):
$$\hat{y}_k = \frac{\exp(z_{2k})}{\sum_{j=1}^{10} \exp(z_{2j}}}$$

Architecture summary: $$x \in \mathbb{R}^{784}
\rightarrow \tanh(W_1 x + b_1)
\rightarrow \text{softmax}(W_2 h + b_2)$$

# Parameter Vectorization

## Parameter Shapes

$$W_1 \in \mathbb{R}^{H \times 784}, \quad b_1 \in \mathbb{R}^{H},$$
$$W_2 \in \mathbb{R}^{10 \times H}, \quad b_2 \in \mathbb{R}^{10}$$

## Total Parameter Count

$$p = H(784 + 1) + 10(H + 1)$$

## Flattening Order

Define the parameter vector $w \in \mathbb{R}^p$ as: $$w =
\begin{bmatrix}
\mathrm{vec}(W_1) \\
b_1 \\
\mathrm{vec}(W_2) \\
b_2
\end{bmatrix}$$

# Forward Pass

## Hidden Layer

$$z_1 = W_1 x + b_1$$ $$h = \tanh(z_1)$$

## Output Layer

$$z_2 = W_2 h + b_2$$
$$\hat{y}_k = \frac{\exp(z_{2k})}{\sum_{j=1}^{10} \exp(z_{2j})}$$

## Cross-Entropy Loss

For one sample:
$$\ell(\hat{y}, y) = -\sum_{k=1}^{10} y_k \log(\hat{y}_k)$$

Average over $N$ samples:
$$E(w) = \frac{1}{N} \sum_{i=1}^N \ell(\hat{y}_i, y_i)$$

# Gradient Derivation

## Output Layer Gradients

Derivative w.r.t. softmax inputs: $$\nabla_{z_2} \ell = \hat{y} - y$$

Weight gradients:
$$\nabla_{W_2} E = \frac{1}{N} \sum_i (\hat{y}_i - y_i) h_i^T$$

Bias gradients:
$$\nabla_{b_2} E = \frac{1}{N} \sum_i (\hat{y}_i - y_i)$$

## Hidden Layer Gradients

Backprop into hidden activations: $$\nabla_h = W_2^T (\hat{y} - y)$$

Backprop through $\tanh$: $$\nabla_{z_1} = \nabla_h \odot (1 - h^2)$$

Weight gradients:
$$\nabla_{W_1} E = \frac{1}{N} \sum_i \nabla_{z_1}^{(i)} x_i^T$$

Bias gradients:
$$\nabla_{b_1} E = \frac{1}{N} \sum_i \nabla_{z_1}^{(i)}$$

## Final Flattened Gradient

$$\nabla E(w) =
\begin{bmatrix}
\mathrm{vec}(\nabla_{W_1}) \\
\nabla_{b_1} \\
\mathrm{vec}(\nabla_{W_2}) \\
\nabla_{b_2}
\end{bmatrix}$$

# Gradient Verification

## Numerical Gradient

For coordinate direction $e_j$: $$g_j^{\mathrm{num}} = 
\frac{E(w + \varepsilon e_j) - E(w - \varepsilon e_j)}{2\varepsilon}$$

Typical choice: $$\varepsilon = 10^{-6}$$

## Correctness Test

$$\frac{\lVert g - g^{\mathrm{num}} \rVert}{\lVert g \rVert + \lVert g^{\mathrm{num}} \rVert}
< 10^{-4}$$

# Initialization and Reproducibility

## Xavier Initialization (for tanh)

$$W \sim U\!\left(-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}},
\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right)$$

## Initial Weight Vector

Flatten all initialized weights and biases into:
$$w_0 = \mathrm{vec}(W_1, b_1, W_2, b_2)$$

## Random Seeds

Fix seeds for all relevant libraries:

-   NumPy

-   Python's random module

-   (Optional) PyTorch or JAX if used for data loading

# Final Optimization Problem

## Objective

$$\min_{w \in \mathbb{R}^p} E(w)$$

## Inputs to BFGS / L-BFGS

-   Objective function $E(w)$

-   Gradient function $\nabla E(w)$

-   Initial vector $w_0$

# Phase 1 Deliverables Checklist

-   Architecture selected

-   Parameter flattening and unflattening defined

-   Forward pass equations completed

-   Loss function fully defined

-   Full gradient derived

-   Gradient checker implemented

-   Initialization method selected

-   Random seeds fixed

-   Final problem summary compiled


