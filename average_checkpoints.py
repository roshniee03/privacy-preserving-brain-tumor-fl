import sys
import numpy as np
from model import build_hybridneuro

ckpts = sys.argv[2:]
out = sys.argv[1]
model = build_hybridneuro()
sums = None
for c in ckpts:
    model.load_weights(c)
    w = model.get_weights()
    sums = w if sums is None else [a + b for a, b in zip(sums, w)]
avg = [s / len(ckpts) for s in sums]
model.set_weights(avg)
model.save_weights(out)
print("saved", out, "from", len(ckpts), "checkpoints")
