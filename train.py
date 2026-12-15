import torch

#SETUP
with open("story.txt", encoding="utf-8") as f:
    text = f.read()
    
chars = sorted(set(text))
stoi = {} 
for x in range(len(chars)):
    stoi[chars[x]] = x
V = len(chars)
itos = {}
for y in range(len(chars)):
    itos[y] = chars[y]

xs = []
ys = []
for p in range(len(text)-1):
  xs.append(stoi[text[p]])
  ys.append(stoi[text[p+1]])

xs = torch.tensor(xs)
ys = torch.tensor(ys)
#print(xs, ys)

#Random weights, exponentiated and made into a fake probability tensor
W = torch.randn((V, V),requires_grad=True)

for step in range(300):
    fake_counts = W.exp()
    P_2 = fake_counts / fake_counts.sum(1, keepdim=True)
    loss2 = -torch.log(P_2[xs, ys]).mean()

    W.grad = None
    loss2.backward()
    W.data -= 50 * W.grad
   # print(step, loss2.item())

#print(P_2[stoi['l']])

current_id = stoi["T"]
output = "T"

for i in range(300):
    probs = P_2[current_id]                              # the row of %s for the current letter
    current_id = torch.multinomial(probs, 1).item()      # pick the next ID, weighted by those %s
    output += itos[current_id]                                        # turn the ID back into a letter, add it

print(output)
