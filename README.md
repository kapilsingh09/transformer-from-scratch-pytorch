# Transformer from Scratch with PyTorch

This repository is a hands-on learning workspace for sequence models, attention, and text generation. It starts with a character-level bigram model and progressively builds toward multi-head attention and decoder-only Transformer components using PyTorch. It also includes TensorFlow/Keras and PyTorch LSTM notebooks for a recurrent-neural-network comparison.

The main corpus is `input.txt`, a 1.1 MB copy of the Tiny Shakespeare text. The Python scripts read this file at runtime and learn to predict the next character.

## What you will learn

- Character-level tokenization and the `stoi` / `itos` vocabulary maps
- Train/validation splits for language-model data
- Next-character targets and cross-entropy loss
- Scaled dot-product attention
- Causal masking for autoregressive models
- Multi-head attention and output projection
- Learned token and position embeddings
- Residual connections and layer normalization
- Feed-forward networks inside Transformer blocks
- Autoregressive text sampling
- A recurrent alternative to Transformers using LSTM layers

## Repository layout

| Path | Purpose |
| --- | --- |
| `bigram.py` | Minimal character-level language model and training loop |
| `encoder.py` | Reusable encoder-style attention components and a stack of encoder layers |
| `input.txt` | Tiny Shakespeare training corpus |
| `research papers/v2.py` | Full character-level decoder-only Transformer/GPT-style experiment |
| `next-word-predictor-using-lstm.ipynb` | Word-level next-token predictor implemented with PyTorch and an LSTM |
| `next-word-predictor-using-tf.ipynb` | Word-level next-token predictor implemented with TensorFlow/Keras and an LSTM |
| `notebooks/gpt_dev.ipynb` | Incremental GPT and attention walkthrough based on the Zero To Hero material |
| `notebooks/self_attention_and_multihead_self_attention.ipynb` | NumPy implementation of scaled dot-product and multi-head attention |
| `notebooks/Positional_Encoding_in_Transformer_neural_networks.ipynb` | Sinusoidal positional-encoding experiments |
| `notebooks/Layer_normalize.ipynb` | Custom layer-normalization implementation |
| `research papers/` | PDF references for the concepts implemented in the code |

## File guide

### `bigram.py`

This is the simplest model in the repository and is the best place to begin.

1. Reads `input.txt`.
2. Builds a character vocabulary from every character in the corpus.
3. Converts text to integer IDs and integer IDs back to text.
4. Uses 32 independent sequences in parallel.
5. Uses a context length of 8 characters.
6. Uses an embedding table of shape `vocab_size x vocab_size`.
7. Predicts the next character with cross-entropy loss.
8. Trains for 3,000 iterations with AdamW.
9. Generates 500 characters starting from a zero-valued context.

The model's lookup table takes the current character and returns logits for all possible next characters. It does not use attention or position information, but it demonstrates the complete character-language-model pipeline.

Run it from the repository root:

```bash
python bigram.py
```

### `research papers/v2.py`

This script implements a decoder-only, character-level GPT-style model. It contains the major layers below.

- **`Head`** computes one causal self-attention head.
- **`MultiHeadAttention`** runs several heads, concatenates their outputs, and applies an output projection.
- **`FeedForward`** applies a two-layer network with four times the embedding width.
- **`Block`** combines masked attention and feed-forward computation with:
  - pre-layer normalization
  - residual connections
  - dropout
- **`Decoder`** combines token embeddings, position embeddings, stacked Transformer blocks, a final normalization, and a vocabulary projection.

The training setup uses:

- 64 sequences per batch
- 256-character context window
- 384-dimensional embeddings
- 6 Transformer blocks
- 4 attention heads
- 3000 training iterations
- AdamW with learning rate `3e-4`
- dropout probability `0.2`

Generation crops the context to 256 characters, predicts the next character probability distribution, samples from it, appends the sampled character, and repeats.

> **Current status:** `n_embd = 384s` on line 15 contains a syntax typo and must be `n_embd = 384` before this script can run.

### `encoder.py`

`encoder.py` is a reusable implementation of encoder-style Transformer components. Unlike `bigram.py` and `v2.py`, it does not train or generate text; it creates and demonstrates the network modules.

Its main components are:

- **`scaled_dot_product`**

  ```text
  softmax(Q @ K^T / sqrt(d_k)) @ V
  ```

  It also accepts a mask. Boolean masks indicate positions that should be retained.

- **`MultiHeadAttention`**

  Builds combined query, key, and value projections, splits them across eight heads, calculates attention, recombines the heads, and applies a final linear projection.

- **`LayerNormalization`**

  A custom implementation of mean and variance normalization with learned `gamma` and `beta` parameters.

- **`PositionwiseFeedForward`**

  Expands from 512 to 2048 dimensions, applies ReLU and dropout, and projects back to 512 dimensions.

- **`EncoderLayer`**

  Applies attention, dropout, normalization, residual addition, feed-forward transformation, dropout, and normalization again.

- **`Encoder`**

  Adds learned token embeddings and learned position embeddings, applies dropout, and passes the result through five encoder layers.

The default configuration is:

- embedding dimension: 512
- attention heads: 8
- maximum sequence length: 200
- feed-forward width: 2048
- encoder layers: 5
- dropout: 0.2

The mask logic supports both 2D and 3D Boolean masks, as well as additive masks. The model also rejects input sequences longer than `max_seq_len`.

### `input.txt`

This is the character-level dataset used by `bigram.py`, `research papers/v2.py`, and `notebooks/gpt_dev.ipynb`. It contains approximately 1.1 MB of Tiny Shakespeare text.

The scripts build their own alphabet dynamically, so the vocabulary size equals the number of distinct characters present in the file rather than a fixed external vocabulary.

### `notebooks/gpt_dev.ipynb`

This is an educational, incremental notebook. It moves from basic character encoding into weighted aggregation, attention heads, multi-head attention, Transformer blocks, training, and text generation.

It contains:

- character-level encoding and decoding
- train/validation splitting
- a bigram baseline
- average-context examples
- attention and causal masking demonstrations
- a single attention head
- multi-head attention
- residual and feed-forward blocks
- a complete GPT-style character decoder

The notebook is based on Andrej Karpathy's “Zero to Hero” content and should be read as a learning notebook rather than a production implementation.

### `notebooks/self_attention_and_multihead_self_attention.ipynb`

This notebook uses NumPy to demonstrate the attention equation:

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

It shows why dot products should be scaled, how a causal mask prevents a decoder from reading future tokens, and how multiple attention heads change the representation.

### `notebooks/Positional_Encoding_in_Transformer_neural_networks.ipynb`

This notebook implements sinusoidal positional encoding. The even positions use sine values and odd positions use cosine values. The encoding lets a position-independent self-attention model distinguish the order of tokens.

### `notebooks/Layer_normalize.ipynb`

This notebook implements a custom `nn.Module` equivalent of layer normalization. It calculates the mean and variance for the normalized dimensions, applies `gamma` and `beta`, and compares normalization behavior with the PyTorch implementation.

### `next-word-predictor-using-lstm.ipynb`

This PyTorch notebook learns to predict the next word from a word-level dataset. It demonstrates:

- loading a JSON Lines dataset
- lowercasing and regular-expression tokenization
- special `<pad>`, `<unk>`, `<start>`, `<end>`, and `<nl>` tokens
- vocabulary and reverse-vocabulary construction
- prefix sequences for next-token training
- a custom PyTorch `Dataset`
- an embedding plus LSTM model
- next-token sampling with temperature and top-k filtering
- generation for 60 new tokens

The notebook currently assumes Google Colab paths and is not self-contained:

```text
/content/fragrant_flower_dataset.jsonl
```

Update this path to a local JSONL copy of the same dataset before running it.

### `next-word-predictor-using-tf.ipynb`

This TensorFlow/Keras notebook performs similar next-word prediction using an LSTM. It includes:

- reading a CSV dataset with pandas
- text tokenization with `Tokenizer`
- integer sequences and padding
- one-hot next-token targets
- an embedding, LSTM, and dense-vocabulary architecture
- training and validation plots
- simple text continuation

The notebook currently assumes this Kaggle path:

```text
/kaggle/input/datasets/kapilsingh99893/the-fragrant-flower-blooms-with-dignity-summary/fragrant_flower_dataset.csv
```

Download or provide the same CSV and update the path for a local or other cloud environment.

### `research papers/`

The PDFs provide background for the ideas used throughout the repository:

- *Attention Is All You Need* — Transformer architecture
- *Sequence to Sequence Learning* — encoder-decoder sequence models
- *Neural Machine Translation* — attention-based translation
- *Deep Residual Learning* — residual connections
- *Dropout* — regularization

## Data flow

The PyTorch character models follow this pipeline:

```text
input.txt
  -> build character vocabulary
  -> encode text as integer tensors
  -> split into training and validation sequences
  -> embed or project character IDs
  -> apply attention / Transformer blocks, if used
  -> predict logits for the next character
  -> minimize cross-entropy loss
  -> sample one character and repeat
```

For each model input `X` and target `Y`:

- `X[i]` contains characters in a fixed context window.
- `Y[i]` contains the character immediately following each position in `X[i]`.
- The loss compares every predicted next-character distribution with the corresponding target ID.

## Environment setup

Python 3.10 or a similar maintained version is recommended.

Install the PyTorch stack:

```bash
python -m pip install torch numpy
python -m pip install jupyter
```

Install notebook-specific dependencies when needed:

```bash
python -m pip install nltk pandas matplotlib
python -m pip install tensorflow
```

Open the notebooks with Jupyter:

```bash
jupyter notebook
```

CUDA is optional. The Python scripts choose CUDA automatically when available and otherwise use the CPU.

## Running the code

Run character-level scripts from this directory:

```bash
python bigram.py
python "research papers/v2.py"
```

Before running `v2.py`, correct the existing `n_embd = 384s` typo.

The scripts print periodic train and validation losses and finish by generating a 500-character sample. Loss checking uses the model in evaluation mode and then restores training mode.

## Suggested learning order

1. Read `bigram.py` to understand character encoding, batches, loss, and sampling.
2. Open `notebooks/Positional_Encoding_in_Transformer_neural_networks.ipynb`.
3. Open `notebooks/self_attention_and_multihead_self_attention.ipynb`.
4. Read `notebooks/Layer_normalize.ipynb`.
5. Study `encoder.py` for reusable encoder components.
6. Work through `notebooks/gpt_dev.ipynb`.
7. Run and experiment with `research papers/v2.py`.
8. Compare the character Transformer with the LSTM implementations.
9. Read the reference PDFs alongside the corresponding code.

## Notes and limitations

- These are educational implementations, not optimized production language models.
- The scripts use character-level or word-level toy datasets.
- The generated text quality is dependent on training length and available hardware.
- `encoder.py` does not load `input.txt`, train a model, or produce text.
- `v2.py` and `bigram.py` use the repository-root `input.txt` path, so run them from the repository root.
- The LSTM notebooks contain environment-specific dataset paths.
- The notebooks may contain outputs and experiments from Google Colab or Kaggle.
- `research papers/v2.py` currently needs its embedding typo corrected before execution.
