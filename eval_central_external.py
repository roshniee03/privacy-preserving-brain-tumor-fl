"""Evaluate the saved centralised models (3 architectures x seeds 1, 2, 42) on
each seed's own test split and on the external SARTAJ set."""
import csv, json
import numpy as np
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score
from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds, compute_metrics

pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
ext = list(csv.DictReader(open(RESULTS / "external_unique.csv")))
xp = np.array([r["path"] for r in ext])
xy = np.array([CLASS_NAMES.index(r["label"]) for r in ext])

def wfile(name, seed):
    f = f"{name}_keras.weights.h5" if seed == 42 else f"{name}_keras_s{seed}.weights.h5"
    return RESULTS / f

rows = {}
for name in ["resnet50", "resnet50_cbam", "hybridneuro"]:
    for seed in [1, 2, 42]:
        try:
            tf.keras.backend.clear_session()
            te = np.array(json.load(open(RESULTS / f"split_seed{seed}.json"))["test"])
            ty = np.array([CLASS_NAMES.index(label_of[p]) for p in te])
            tds = make_ds(te, ty, 64, False, "keras", 0)
            xds = make_ds(xp, xy, 64, False, "keras", 0)
            model = BUILDERS[name]()
            model.load_weights(str(wfile(name, seed)))
            yt = model.predict(tds, verbose=0).argmax(axis=1)
            yx = model.predict(xds, verbose=0).argmax(axis=1)
            mt = compute_metrics(ty, yt)
            mx = compute_metrics(xy, yx)
            bal = balanced_accuracy_score(xy, yx)
            rows[(name, seed)] = (mt["accuracy"] * 100, mx["accuracy"] * 100, bal * 100, mx["macro_f1"])
            print(f"{name:14s} seed {seed:2d}: test {mt['accuracy']*100:.2f}% (n={mt['n']})  "
                  f"SARTAJ acc {mx['accuracy']*100:.2f}%  balAcc {bal*100:.2f}%  macroF1 {mx['macro_f1']:.3f}",
                  flush=True)
        except Exception as e:
            print(f"{name:14s} seed {seed:2d}: ERROR {type(e).__name__}: {e}", flush=True)

print("\nMean +- sd over the seeds that ran (sample sd):")
for name in ["resnet50", "resnet50_cbam", "hybridneuro"]:
    v = np.array([rows[(name, s)] for s in [1, 2, 42] if (name, s) in rows])
    if len(v) == 0:
        continue
    sd = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(4)
    print(f"{name:14s} test {v[:,0].mean():.2f}+-{sd[0]:.2f}  SARTAJ acc {v[:,1].mean():.2f}+-{sd[1]:.2f}  "
          f"balAcc {v[:,2].mean():.2f}+-{sd[2]:.2f}  macroF1 {v[:,3].mean():.3f}")
