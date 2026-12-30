import random

# read the whole file as one lowercase string
text = open("data.txt", encoding="utf-8").read().lower()

# "training": count which character follows which
counts = {}                              # {} is an empty dictionary (like a JS object)
for current, nxt in zip(text, text[1:] + text[0]):   # pairs: (1st, 2nd), (2nd, 3rd)...
    if current not in counts:
        counts[current] = {}
    counts[current][nxt] = counts[current].get(nxt, 0) + 1   # .get(nxt, 0) means "or 0"

# "generation": pick the next character, over and over
char = text[0]
output = char
for _ in range(200):                     # _ means we don't need the loop number
    options = counts[char]
    char = random.choices(list(options.keys()), weights=list(options.values()))[0]
    output += char

print(output)