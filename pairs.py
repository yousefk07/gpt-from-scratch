import random

text = "hello"
pairs = {}
totals={}

for i in range(len(text)-1): #going through the entire length of the word
    if(text[i:i+2] in pairs): #if the pair (ex, 0to1 or 1 to2) is already a pair, then we increase the occurence of it by 1
        pairs[text[i:i+2]]+= 1
    else: #if its not already a pair, then we create it in the dict and set its occurence to 1
        pairs[text[i:i+2]] = 1
    #essentially, the dict pairs holds every pair as well as the occurence of that pair
    
for k in pairs: #going through every pair
    if(k[0] in totals):  # totals[letter] = how many times that letter was followed by ANY letter.
    #take the example of hello, pairs would be [he,el,ll,lo]. totals, then, would be [h,e,l] = [1,1,2]. therefore, l has two letters that comes after it. and since theyre unique pairs, the second
    # Each pair can appear more than once (e.g. "ll" twice in "helllo"), so we add the pair's count, not 1. Then chance of next letter = pairs[pair] / totals[first letter].
    # e.g. "helllo": ll=2, lo=1, totals[l]=3, so l→l is 2/3 and l→o is 1/3
        totals[k[0]] += pairs[k]
    else:
        totals[k[0]] = 1

current = "h" # start with h
output = "h" #append to the starting of h

for step in range(5): #5 is arbitrary
    options = [] #resets for every letter, since every letter has a unique set of following options
    weights = [] #resets for every letter similarly

    for f in pairs: #going through every oaur
        if f[0] == current: #checking every pairs first letter against the current letter we are on, if it is equal then
                options.append(f[1]) #we append the second letter of that pair as an option
                weights.append(pairs[f]) #and we append the occurence of that pair as a weight since the occurence of that pair is also the % chance of that letter, down the line

    pick = random.choices(options,weights=weights)[0]  #given the options for the following letter and the weighting of the following letter, we randomly pick the next letter
    output += pick #append the chosen pick to the word
    current = pick #restart the loop with the new letter to continue the chain
 
print(output)


