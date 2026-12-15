import random
import math

with open("story.txt", encoding="utf-8") as f:
    word = f.read()

cut = int(len(word)*0.9)
train=word[:cut]
test=word[cut:]
V = len(set(word))
pairs = {}
totals = {}
N=10;

for i in range(len(train)-N+1):
    if (train[i:i+N] in pairs):
        pairs[train[i:i+N]]+= 1
    else:
        pairs[train[i:i+N]]= 1

#hello, [he,el,ll,lo] = [1,1,1,1]. helllo [he,el,ll,lo] = [1,1,2,1]

for pair in pairs:
    if(pair[:N-1] in totals):
        totals[pair[:N-1]] += pairs[pair]
    else:
        totals[pair[:N-1]] = pairs[pair]

#now we know every letter and how many letters follow that letter (even duplicate letters)

loss = 0
for i in range(len(test)-N+1):
    chunk = test[i:i+N]
    loss += -math.log((pairs.get(chunk, 0) + 1)/(totals.get(chunk[:N-1], 0) + V))

loss /= len(test)-N+1

print(loss)
   

current = word[0:N-1]
output = current

for step in range(500):
    options = []
    weights = []

    for k in pairs:
        if(k[0:N-1]==current):
            options.append(k[N-1])
            weights.append(pairs[k])

    if(len(options)==0):
        break

    pick = random.choices(options,weights=weights)[0]
    output += pick
    current = output[-(N-1):]

print(output)
        
