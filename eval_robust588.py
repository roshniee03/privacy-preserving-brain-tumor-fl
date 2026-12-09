"""Retrained seed-42 models on the leak-pruned subset, restricted to images that
are also in the ORIGINAL test split (so no image was seen in training)."""
import csv, json
import numpy as np
import tensorflow as tf
from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds, compute_metrics

pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
orig = json.load(open(RESULTS / "split_seed42.json"))
clus = json.load(open(RESULTS / "clustered_backup" / "split_seed42_clustered.json"))

o_test, o_train, o_val = set(orig["test"]), set(orig["train"]), set(orig["val"])
c_test = list(clus["test"])
shared = [p for p in c_test if p in o_test]
other = [p for p in c_test if p not in o_test]
print(f"clustered test {len(c_test)} | in original test {len(shared)} | not in original test {len(other)}")
print(f"  of those not in original test: in original train {sum(p in o_train for p in other)}, "
      f"in original val {sum(p in o_val for p in other)}")

sets = {
    "shared (clustered test AND original test)": shared,
    "full original test": list(orig["test"]),
}
for name in ["resnet50", "resnet50_cbam", "hybridneuro"]:
    tf.keras.backend.clear_session()
    model = BUILDERS[name]()
    model.load_weights(str(RESULTS / f"{name}_keras.weights.h5"))
    for label, paths in sets.items():
        paths = np.array(paths)
        y = np.array([CLASS_NAMES.index(label_of[p]) for p in paths])
        ds = make_ds(paths, y, 64, False, "keras", 0)
        yp = model.predict(ds, verbose=0).argmax(axis=1)
        m = compute_metrics(y, yp)
        print(f"{name:14s} {label:45s} n={m['n']:5d} acc {m['accuracy']*100:.2f}%", flush=True)
