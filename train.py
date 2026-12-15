import torch

#SETUP
text = "hello"
chars = sorted(set(text))
stoi = {} 
for x in range(len(chars)):
    stoi[chars[x]] = x
V = len(chars)

#Random weights, exponentiated and made into a fake probability tensor
W = torch.randn((V, V),requires_grad=True)

for step in range(100):
    fake_counts = W.exp()
    P_2 = fake_counts / fake_counts.sum(1, keepdim=True)
    loss2 = 0
    for j in range(len(text)-1):
        loss2 -= torch.log(P_2[stoi[text[j]],stoi[text[j+1]]])
    loss2 /= len(text)-1

    W.grad = None
    loss2.backward()
    W.data -= 1 * W.grad
    print(step, loss2.item())

print(P_2[stoi['l']])
