"""Average several saved global-model checkpoints (post-processing only,
no extra privacy cost). Usage:
python avg_checkpoints.py OUT.weights.h5 CKPT1 CKPT2 ...
"""
import os
import sys

from model import build_hybridneuro


def main():
    out = sys.argv[1]
    ckpts = sys.argv[2:]
    if not out.endswith(".weights.h5") or len(ckpts) < 2:
        raise SystemExit("usage: python avg_checkpoints.py OUT.weights.h5 CKPT1 CKPT2 ...")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    model = build_hybridneuro()
    total = None
    for c in ckpts:
        model.load_weights(c)
        w = model.get_weights()
        total = w if total is None else [a + b for a, b in zip(total, w)]
        print("loaded", c)
    avg = [t / len(ckpts) for t in total]
    model.set_weights(avg)
    model.save_weights(out)
    print("saved", out, "from", len(ckpts), "checkpoints")


if __name__ == "__main__":
    main()
