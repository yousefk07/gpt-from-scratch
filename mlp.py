import torch

#SETUP
with open("big.txt", encoding="utf-8") as f:
    text = f.read()
block_size = 10   # how many letters of context the model sees
n_embd = 24       # numbers per letter (embedding size)
n_hidden = 500    # number of detectors
chars = sorted(set(text))
stoi = {}
for x in range(len(chars)):
    stoi[chars[x]] = x
V = len(chars)
itos = {}
for y in range(len(chars)):
    itos[y] = chars[y]

#XS YS
xs = [] #this will be a list
ys = []

for i in range(len(text) - block_size):
    context = []
    for j in range(block_size):
        context.append(stoi[text[i + j]])   # the block_size letters starting at i
    xs.append(context)
    ys.append(stoi[text[i + block_size]])   # the letter right after them

xs = torch.tensor(xs)
ys = torch.tensor(ys)

#TRAIN/TEST SPLIT (first 90% of examples to learn from, last 10% hidden for grading)
cut = int(len(xs) * 0.9)
Xtr, Ytr = xs[:cut], ys[:cut]
Xte, Yte = xs[cut:], ys[cut:]

#WEIGHTS (all three get learned)
C  = torch.randn((V, n_embd))
W1 = torch.randn((block_size * n_embd, n_hidden)) * 0.1
W2 = torch.randn((n_hidden, V)) * 0.01
for p in (C, W1, W2):
    p.requires_grad = True

#TRAINING (only ever sees Xtr, Ytr)
batch_size = 128
for step in range(500000):
    lr = 0.1 if step < 400000 else 0.01   # big steps first, small steps to settle
    ix = torch.randint(0, len(Xtr), (batch_size,))
    # forward
    emb = C[Xtr[ix]]
    flat = emb.view(-1, block_size * n_embd)
    h = torch.tanh(flat @ W1)
    logits = h @ W2
    fake_counts = logits.exp()
    P = fake_counts / fake_counts.sum(1, keepdim=True)
    loss = -torch.log(P[torch.arange(batch_size), Ytr[ix]]).mean()

    # backward
    C.grad = None
    W1.grad = None
    W2.grad = None
    loss.backward()

    # nudge
    C.data  -= lr * C.grad
    W1.data -= lr * W1.grad
    W2.data -= lr * W2.grad

    if step % 50000 == 0:
        print(step, loss.item())

#FULL LOSS on a set (no training), graded on 200k random examples to save memory
def full_loss(X, Y):
    ix = torch.randint(0, len(X), (200000,))
    X, Y = X[ix], Y[ix]
    with torch.no_grad():
        emb = C[X]
        flat = emb.view(-1, block_size * n_embd)
        h = torch.tanh(flat @ W1)
        logits = h @ W2
        fake_counts = logits.exp()
        P = fake_counts / fake_counts.sum(1, keepdim=True)
        return -torch.log(P[torch.arange(len(Y)), Y]).mean().item()

print("train loss", full_loss(Xtr, Ytr))
print("test loss ", full_loss(Xte, Yte))

#GENERATION
with torch.no_grad():
    context = [stoi[c] for c in text[:block_size]]  # start with the book's first block_size letters
    output = text[:block_size]
    for i in range(500):
        emb = C[torch.tensor([context])]            # 1 example: the last block_size letters
        flat = emb.view(-1, block_size * n_embd)
        h = torch.tanh(flat @ W1)
        logits = h @ W2
        fake_counts = logits.exp()
        probs = fake_counts / fake_counts.sum(1, keepdim=True)
        next_id = torch.multinomial(probs[0], 1).item()
        output += itos[next_id]
        context = context[1:] + [next_id]           # slide: drop oldest letter, add new one
print(output)
