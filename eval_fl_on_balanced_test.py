"""Evaluate FL+DP checkpoints on the SAME balanced held-out test split used for
the centralized Chapter 4 results (results_centralized/split_seed42.json),
reusing make_ds's validated "keras"-mode normalization (no dropped samples)."""
import argparse, csv, json
import numpy as np

from model import build_hybridneuro, CLASS_NAMES
from train_centralized import RESULTS, make_ds, compute_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
    label_of = {r["path"]: r["label"] for r in pool}
    sp = json.load(open(RESULTS / "split_seed42.json"))
    te_paths = np.array(sp["test"])
    te_labels = np.array([CLASS_NAMES.index(label_of[p]) for p in te_paths])

    ds = make_ds(te_paths, te_labels, args.batch_size, False, "keras", 0)

    model = build_hybridneuro()
    print(f"Loading {args.checkpoint} ...")
    model.load_weights(args.checkpoint)

    probs = model.predict(ds, verbose=0)
    yp = probs.argmax(axis=1)
    met = compute_metrics(te_labels, yp)
    print(f"\nn={met['n']}  accuracy={met['accuracy']*100:.2f}%  "
          f"macroF1={met['macro_f1']:.3f}  kappa={met['kappa']:.3f}")

    from sklearn.metrics import classification_report, confusion_matrix
    print("\n" + classification_report(te_labels, yp, target_names=CLASS_NAMES, digits=3))
    print("Confusion matrix (rows=true, cols=pred):")
    print(CLASS_NAMES)
    print(confusion_matrix(te_labels, yp))

if __name__ == "__main__":
    main()
