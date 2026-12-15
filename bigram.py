import random
import math

with open("story.txt", encoding="utf-8") as f:
    word = f.read()
pairs = {}
totals = {}
N=2;

for i in range(len(word)-N+1):
    if (word[i:i+N] in pairs):
        pairs[word[i:i+N]]+= 1
    else:
        pairs[word[i:i+N]]= 1

#hello, [he,el,ll,lo] = [1,1,1,1]. helllo [he,el,ll,lo] = [1,1,2,1]

for pair in pairs:
    if(pair[:N-1] in totals):
        totals[pair[:N-1]] += pairs[pair]
    else:
        totals[pair[:N-1]] = pairs[pair]

#now we know every letter and how many letters follow that letter (even duplicate letters)

loss = 0
for i in range(len(word)-N+1):
    chunk = word[i:i+N]
    loss += -math.log(pairs[chunk]/totals[chunk[:N-1]])

loss /= len(word)-N+1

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
        
