import json
from collections import Counter            # counts things for us, much faster

def merge(ids, pair, new_id):              # replace every `pair` with new_id
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i+1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

class Tokenizer:
    def __init__(self, chars, merges):
        self.chars = chars
        self.merges = [tuple(m) for m in merges]
        self.to_id = {c: i for i, c in enumerate(chars)}
        self.pieces = list(chars)          # id -> text
        for a, b in self.merges:
            self.pieces.append(self.pieces[a] + self.pieces[b])

    def encode(self, text):                # text -> ids, merges applied in order
        ids = [self.to_id[c] for c in text.lower() if c in self.to_id]
        for n, pair in enumerate(self.merges):
            ids = merge(ids, pair, len(self.chars) + n)
        return ids

    def decode(self, ids):                 # ids -> text
        return "".join(self.pieces[i] for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars, "merges": self.merges}, f)

def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return Tokenizer(d["chars"], d["merges"])

def train(text, n_merges):                 # returns (tokenizer, encoded text)
    chars = sorted(set(text))
    to_id = {c: i for i, c in enumerate(chars)}
    ids = [to_id[c] for c in text]
    merges = []
    for n in range(n_merges):
        counts = Counter(zip(ids, ids[1:]))
        pair = max(counts, key=lambda p: counts[p])
        if counts[pair] < 2:
            break
        ids = merge(ids, pair, len(chars) + n)
        merges.append(pair)
        if n % 25 == 0:
            print("merges done:", n)
    return Tokenizer(chars, merges), ids