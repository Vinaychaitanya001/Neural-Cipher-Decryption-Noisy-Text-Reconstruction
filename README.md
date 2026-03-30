# INLP Assignment 3 - Dominion Cipher Decryption

## Overview
This repository contains the codebase for decrypting the Dominion's cipher transmissions, modeling their linguistic structure, and implementing an error correction pipeline to rectify ion interference in intercepted messages.

## Execution Pipeline

The project is structured around three main tasks. To run the complete pipeline:

### 1. Pre-requisites
This project uses `uv` for dependency management. Ensure you have `uv` installed, then run the following command to set up the virtual environment and install all dependencies:
```bash
uv sync
```


### 2. Execution via `main.py`
The pipeline is accessible through a unified command-line interface via `main.py`:

```bash
uv run main.py <task> [--config CONFIG_PATH] [--mode {train,evaluate,both}]
```

**Available Tasks:**
- `task1_rnn`: Train/evaluate RNN for decryption
- `task1_lstm`: Train/evaluate LSTM for decryption
- `task2_bilstm`: Train/evaluate Bi-LSTM for MLM
- `task2_ssm`: Train/evaluate SSM for NWP
- `task3_bilstm`: Error correction pipeline using bilstm
- `task3_ssm`: Error correction pipeline using ssm

**Mode Subcommands:**
- `train`: Train the model
- `evaluate`: Run inference on trained model (default)
- `both`: Train and then evaluate

**Examples:**
```bash
# Task 1: Decrypting the Cipher
uv run main.py task1_rnn --mode both
uv run main.py task1_lstm --mode evaluate

# Task 2: Linguistic Modeling
uv run main.py task2_ssm --mode both
uv run main.py task2_bilstm --mode train

# Task 3: Error Correction Pipeline
uv run main.py task3_bilstm
uv run main.py task3_ssm
```

## Assumptions Made
1. Noise labels (01, 02, 03, 04) sequentially correspond to increasingly severe corruption in the cipher transmissions.
2. We assume models can fit within typical local memory profiles or use CPU defaults if CUDA is unavailable.

## Directory Structure
- `src/`: Source code
- `outputs/`: Model evaluation generated outputs (logs, plots, results, etc.)
  - `logs/`: WandB or terminal logging files
  - `plots/`: Evaluation validation plots
  - `results/`: Output logs
- `config/`: Pipeline execution configs

## External Links
- **Models**: [Hugging Face Hub](https://huggingface.co/VinayChaitu/inlp-assignment3-models)
- **Tracking**: [WandB Project](https://wandb.ai/VinayChaitu/INLP_Assignment3)