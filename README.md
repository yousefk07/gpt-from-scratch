# GPT From Scratch

Character-level language models built from first principles in Python and PyTorch, working up from counting letter pairs toward a GPT-style transformer.

No `nn.Module`, no optimizers: every model is trained with a hand-written gradient descent loop.

## Results

Loss is the average cross-entropy (lower is better) on **held-out text the model never trained on** (last 10% of the corpus).

**10 classic novels, 7M characters** (Alice, Pride and Prejudice, Frankenstein, Sherlock Holmes, Moby Dick, Dracula and others from Project Gutenberg):

| Model | Context | Test loss |
|---|---|---|
| Random guessing | – | 4.77 |
| Counting bigram | 1 char | 2.45 |
| Best counting n-gram (N = 4) | 3 chars | 1.71 |
| **MLP, 180K parameters** | **10 chars** | **1.42** |

**Overfitting, measured** (counting n-gram on *Alice in Wonderland*): as context grows, training loss keeps falling but test loss turns around, because the model starts copying the book instead of learning English.

| N | Train loss | Test loss |
|---|---|---|
| 2 | 2.41 | 2.43 |
| 3 | 1.77 | **2.06** (best) |
| 6 | 0.68 | 3.06 |
| 20 | 0.008 | 4.31 |

## Sample (MLP on the 10 novels)

> I could hand and other way. He was plainly as peliness, on his face in always unable, but you?

## Files

| File | What it is |
|---|---|
| `bigram.py` | counting n-gram model: generation by weighted sampling, loss |
| `bigram_smooth.py` | n-gram with add-one smoothing and a train/test split |
| `nn.py` | the counting bigram as a PyTorch tensor |
| `train.py` | neural bigram: softmax, cross-entropy, gradient descent |
| `mlp.py` | MLP language model: embeddings, tanh hidden layer, mini-batches, train/test split |
| `notebooks/` | lessons 1–7, from "what is machine learning" to the MLP |

## Run it

```
python -m venv .venv
.venv\Scripts\pip install torch matplotlib jupyterlab
.venv\Scripts\python mlp.py
```

`mlp.py` trains on `big.txt` (not committed; any large plain-text file works).

## Next

Self-attention and a transformer, so the model can use long context with shared weights.
