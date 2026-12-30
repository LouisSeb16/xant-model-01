text = open("data.txt", encoding="utf-8").read().lower()

# 1. give every different character a number
chars = sorted(set(text))                  # set() removes duplicates
to_piece = {i: ch for i, ch in enumerate(chars)}   # number -> text, e.g. {0: " ", 1: "a"}
to_id = {ch: i for i, ch in enumerate(chars)}      # text -> number
ids = [to_id[ch] for ch in text]           # like text.map() in JS
print("start:", len(ids), "tokens,", len(to_piece), "in vocabulary")

# 2. glue the most common pair, 50 times
for _ in range(500):
    pairs = {}
    for pair in zip(ids, ids[1:]):         # pair is two neighbouring ids
        pairs[pair] = pairs.get(pair, 0) + 1
    best = max(pairs, key=lambda p: pairs[p])   # the pair with the highest count
    if pairs[best] < 2:    # nothing repeats any more, so stop
        break

    new_id = len(to_piece)                 # next unused number
    to_piece[new_id] = to_piece[best[0]] + to_piece[best[1]]

    merged = []                            # [] is an empty list (a JS array)
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i+1]) == best:
            merged.append(new_id)          # append = push
            i += 2                         # skip both halves
        else:
            merged.append(ids[i])
            i += 1
    ids = merged
    print("new token:", repr(to_piece[new_id]))   # repr shows spaces in quotes

print("end:", len(ids), "tokens,", len(to_piece), "in vocabulary")
print([to_piece[i] for i in ids[:40]])     # the first 40 tokens