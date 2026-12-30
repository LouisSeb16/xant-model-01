import random

# read the whole file as one lowercase string
text = open("data.txt", encoding="utf-8").read().lower()

counts = {}
for i in range(len(text) - 2):       # i = 0, 1, 2, ... (a position in the text)
    context = text[i:i+2]            # slice: the 2 characters starting at i
    nxt = text[i+2]                       # the character right after those 2
    if context not in counts:
        counts[context] = {}
    counts[context][nxt] = counts[context].get(nxt, 0) + 1

output = text[:2]                    # start with the first 2 characters
for _ in range(200):
    context = output[-2:]              # the last 2 characters of output
    if context not in counts:          # never seen this pair, so stop
        break
    options = counts[context]
    output += random.choices(list(options.keys()), weights=list(options.values()))[0]

print(output)