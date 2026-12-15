import torch

text = "hello"

chars = sorted(set(text)) #set makes a set of the unique letters of the text, sorted sorts it based on unicode

stoi = {} #finds index of letter
for x in range(len(chars)):
    stoi[chars[x]] = x

itos = {}
for y in range(len(chars)):
    itos[y] = chars[y]


V = len(chars)
counts = torch.zeros((V,V))
counts += 1

# e, h, l, o
for i in range(len(text)-1):
    pair = text[i:i+2]
    counts[stoi[pair[0]],stoi[pair[1]]] += 1

P = counts / counts.sum(1, keepdim=True)

print(P)

#LOSS, we will go over text and compare the next to what the model gave the % for next
loss = 0
for j in range(len(text)-1):
    loss -= torch.log(P[stoi[text[j]],stoi[text[j+1]]])

loss /= len(text)-1

print(loss)

W = torch.randn((V, V))
fake_counts = W.exp()
P_2 = fake_counts / fake_counts.sum(1, keepdim=True)
print(P_2)

loss2 = 0
for j in range(len(text)-1):
    loss2 -= torch.log(P_2[stoi[text[j]],stoi[text[j+1]]])

loss2 /= len(text)-1

print(loss2)

    
