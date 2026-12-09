"""Evaluate federated checkpoints on the external SARTAJ set (FR10).
Reads results_centralized/external_unique.csv (path,label,md5)."""
import argparse, csv
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix)

from model import build_hybridneuro, CLASS_NAMES
from train_centralized import RESULTS, make_ds, compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(RESULTS / "external_unique.csv")))
    paths = np.array([r["path"] for r in rows])
    labels = np.array([CLASS_NAMES.index(r["label"]) for r in rows])
    print(f"External images: {len(paths)}")
    print("Class counts:", {c: int((labels == i).sum()) for i, c in enumerate(CLASS_NAMES)})

    ds = make_ds(paths, labels, args.batch_size, False, "keras", 0)
    model = build_hybridneuro()

    for ck in args.checkpoint:
        print(f"\n===== {ck} =====")
        model.load_weights(ck)
        yp = model.predict(ds, verbose=0).argmax(axis=1)
        met = compute_metrics(labels, yp)
        bal = balanced_accuracy_score(labels, yp)
        print(f"n={met['n']}  accuracy={met['accuracy']*100:.2f}%  "
              f"balAcc={bal*100:.2f}%  macroF1={met['macro_f1']:.3f}  "
              f"kappa={met['kappa']:.3f}")
        print(classification_report(labels, yp, target_names=CLASS_NAMES, digits=3))
        print("Confusion matrix (rows=true, cols=pred):")
        print(CLASS_NAMES)
        print(confusion_matrix(labels, yp))


if __name__ == "__main__":
    main()
