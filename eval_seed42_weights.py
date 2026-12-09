"""Re-evaluate the saved seed-42 centralised weights on the held-out test split."""
import csv, json
import numpy as np
from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds, compute_metrics

print("BUILDERS keys:", list(BUILDERS))
pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
te = np.array(json.load(open(RESULTS / "split_seed42.json"))["test"])
y = np.array([CLASS_NAMES.index(label_of[p]) for p in te])
ds = make_ds(te, y, 64, False, "keras", 0)

for name in ["resnet50", "resnet50_cbam", "hybridneuro"]:
    try:
        model = BUILDERS[name]()
        model.load_weights(str(RESULTS / f"{name}_keras.weights.h5"))
        yp = model.predict(ds, verbose=0).argmax(axis=1)
        m = compute_metrics(y, yp)
        print(f"{name:15s} seed42 weights -> test acc {m['accuracy']*100:.2f}%  n={m['n']}")
    except Exception as e:
        print(f"{name:15s} ERROR: {type(e).__name__}: {e}")
