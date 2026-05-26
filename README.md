# DPHM: Dual-Pathway Hallucination Mitigation

This repository contains the implementation for our paper on mechanistic hallucination analysis and training-free hallucination mitigation in Large Vision-Language Models (LVLMs).

We analyze hallucinated generation from a residual-stream perspective and identify hallucination-associated attention heads and MLP neurons using the Biased Contribution Score (BC-Score). Based on these components, we perform dual-pathway suppression during inference to mitigate hallucinated object generation.

## Overview

The code supports the following steps:

1. Compute module-level contribution scores for attention and MLP modules.
2. Compute component-level BC-Scores for attention heads and MLP neurons.
3. Analyze downstream head-to-neuron effects.
4. Run head-only, neuron-only, and joint suppression experiments.
5. Visualize module-level, head-level, neuron-level, and intervention results.

## Environment Setup

We recommend using a virtual environment.

### Option 1: Using `venv`

```bash
python -m venv dphm_env
source dphm_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
