Project Wiki — Home Page

BFGS vs L-BFGS for Training a Neural Network on MNIST

A Comparative Optimization Study for MATH 320: Optimization

⸻

Welcome to the project wiki for our semester optimization project.
This wiki documents the full workflow for implementing, analyzing, and comparing the BFGS and L-BFGS optimization algorithms when training a 1-hidden-layer neural network on the MNIST dataset.

The wiki is organized into seven phases, each with its own dedicated page.

⸻

Project Phases

1. Phase 1 — Problem Definition & Mathematical Setup

Formally defines the neural network architecture, parameterization, loss function, and gradient derivations required for BFGS/L-BFGS optimization.

→ [Phase 1: Problem Definition & Mathematical Setup](https://github.com/Vance-John/MATH320-Optimization-Project/wiki/Phase-1-Problem-Definition-&-Mathematical-Setup)￼

⸻

2. Phase 2 — Data Preparation & Preprocessing

Describes how MNIST is loaded, preprocessed, normalized, and made reproducible for experiments.

→ Phase 2 wiki page (to be added)

⸻

3. Phase 3 — Implementing Optimization Algorithms

Covers implementation of BFGS and L-BFGS, including flattening/unflattening of parameters and building optimizer-compatible objective functions.

→ Phase 3 wiki page (to be added)

⸻

4. Phase 4 — Experiment Design & Evaluation Metrics

Defines the experimental protocol: dataset splits, stopping conditions, convergence metrics, logging, and memory/runtime comparisons.

→ Phase 4 wiki page (to be added)

⸻

5. Phase 5 — Running Experiments & Collecting Results

Documents how the training runs are executed, logged, and stored for both BFGS and L-BFGS.

→ Phase 5 wiki page (to be added)

⸻

6. Phase 6 — Visualization & Analysis

Presents plots and interpretations of optimizer performance, including convergence behavior, efficiency, and final accuracy.

→ Phase 6 wiki page (to be added)

⸻

7. Phase 7 — Final Report Assembly

Guides the creation of the final written paper, including structure, content, and integration of experimental results.

→ Phase 7 wiki page (to be added)

⸻

Project Overview

This project studies how two quasi-Newton methods—BFGS and L-BFGS—perform when used to train a neural network with a single hidden layer on the MNIST dataset.

The project blends machine learning and numerical optimization by:
	•	Formulating neural network training as an unconstrained optimization problem
	•	Applying quasi-Newton algorithms to estimate curvature
	•	Comparing convergence speed, memory footprint, runtime, and final model performance
	•	Demonstrating practical challenges of high-dimensional optimization

Our objective is to produce a reproducible and mathematically grounded comparison of BFGS vs L-BFGS.
 
