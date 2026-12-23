import json
import struct

A = "src/assets/"
v = json.load(open(A + "vocab.json", encoding="utf-8"))
m = [
    l.rstrip("\n").split(" ")
    for l in open(A + "merges.txt", encoding="utf-8")
    if l.strip() and not l.startswith("#version")
]
assert all(v[a + b] == 256 + i for i, (a, b) in enumerate(m))

# printable character -> original byte
bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
rest = [b for b in range(256) if b not in bs]
to_byte = {chr(b): b for b in bs} | {chr(256 + i): b for i, b in enumerate(rest)}

with open(A + "vocab.bin", "wb") as f:
    f.write(struct.pack("<I", len(v)))
    for s, _ in sorted(v.items(), key=lambda kv: kv[1]):
        raw = bytes(to_byte[c] for c in s)
        f.write(struct.pack("<H", len(raw)) + raw)
