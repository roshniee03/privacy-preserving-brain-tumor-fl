import csv, json
import numpy as np
from pathlib import Path
from model import build_hybridneuro
from train_centralized import CLASS_NAMES, RESULTS, make_ds

model = build_hybridneuro()
model.load_weights("ckpt_runD_nodp_10/round_009.weights.h5")

pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
sp = json.load(open(RESULTS / "split_seed42.json"))
te_paths = np.array(sp["test"])
te_labels = np.array([CLASS_NAMES.index(label_of[p]) for p in te_paths])
ds = make_ds(te_paths, te_labels, 64, False, "keras", 0)
probs = model.predict(ds, verbose=0)

for i in json.load(open("fl_xai_indices.json")):
    p = probs[i]
    print(f"idx {i:5d} {Path(te_paths[i]).stem:22s} true={CLASS_NAMES[te_labels[i]]:11s} "
          f"pred={CLASS_NAMES[int(p.argmax())]:11s} conf={p.max():.2f}")
