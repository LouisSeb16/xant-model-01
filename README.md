# Tiny LLM

This repository contains a small, progressive set of language-model experiments written in Python and PyTorch. It starts with character-frequency models and ends with a compact character-level Transformer that can be trained or run with an existing checkpoint.

The examples are intentionally small and readable. Each chapter focuses on one idea, from counting transitions to attention and a complete GPT-style model.

## Project map

| Directory | Topics | Script |
| --- | --- | --- |
| `01-next-char/` | Character transition counts, bigram and trigram sampling | `main.py`, `main2.py` |
| `02-tokenizer/` | Byte Pair Encoding-style character pair merging | `tokenizer.py` |
| `03-neural-net/` | PyTorch gradients and a learned character-to-character weight matrix | `demo.py`, `net.py` |
| `04-attention/` | Positional embeddings and masked self-attention | `attention.py` |
| `05-tiny-gpt/` | Transformer blocks, multi-head attention, training, checkpointing, and interactive text generation | `gpt.py` |

Each example reads a local `data.txt` file from its own directory.

## Requirements

- Python 3.12
- PyTorch
- NumPy (used by the local environment, though the scripts themselves do not directly require it)

Create and activate the included virtual environment on Windows:

```powershell
cd C:\Users\USER\tiny-llm
.venv\Scripts\Activate.ps1
```

If you need to recreate or set up the environment in a new checkout:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch
```

## Run the examples

Run each script from the directory that contains its `data.txt`. The scripts use relative file paths and do not work correctly unless their working directory is set to the matching example folder.

### 1. Character generation

```powershell
cd 01-next-char
python main.py
python main2.py
```

- `main.py` learns a one-character/bigram model and samples the next character from observed transitions.
- `main2.py` learns a two-character/bigram-style context and stops when it reaches an unseen context.

### 2. Simple tokenizer

```powershell
cd ..\02-tokenizer
python tokenizer.py
```

This script starts with character IDs, repeatedly merges the most frequent adjacent pair up to 500 times, and prints the learned vocabulary and tokenized prefix.

### 3. Neural-network basics

```powershell
cd ..\03-neural-net
python demo.py
python net.py
```

- `demo.py` demonstrates a manually defined scalar loss and PyTorch backpropagation.
- `net.py` trains a `V x V` character transition matrix with cross-entropy loss and generates 200 characters.

### 4. Self-attention

```powershell
cd ..\04-attention
python attention.py
```

This example trains a small sequence model with token embeddings, learned positional embeddings, single-head causal self-attention, and a character prediction head.

### 5. Tiny GPT

```powershell
cd ..\05-tiny-gpt
python gpt.py
```

The script:

1. Reads `data.txt` and creates a character vocabulary.
2. Splits the text into 90% training data and 10% test data.
3. Trains a three-layer Transformer if `model.pt` is absent.
4. Saves the best test-loss checkpoint to `model.pt`.
5. Loads the checkpoint automatically on later runs.
6. Opens an interactive prompt for text generation.

At the prompt, enter a starting string and a temperature:

```text
start (or quit): once upon a time
temperature (e.g. 0.8): 0.8
```

Characters unseen in the training vocabulary are skipped. Enter `quit` to stop.

Temperature controls randomness:

- Lower values such as `0.4` make the model more conservative.
- `0.8` is the interactive default.
- Higher values produce more varied, and usually less coherent, output.

## Data and checkpoints

- `01-next-char/data.txt` through `04-attention/data.txt` contain the training text for their respective stages.
- `05-tiny-gpt/data.txt` is the tiny GPT training corpus.
- `05-tiny-gpt/data-small.txt` contains a separate small corpus.
- `05-tiny-gpt/finetune.txt` contains additional text, but is not read by `gpt.py` in its current form.
- `05-tiny-gpt/model.pt` is a saved PyTorch state dictionary. Delete it to retrain the Tiny GPT model from scratch.

Replace a directory's `data.txt` to experiment with different training text. Keep the text local and reasonably sized for fast CPU training.
