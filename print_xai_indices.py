import csv, json
import numpy as np
from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds

model = BUILDERS["resnet50_cbam"]()
model.load_weights(str(RESULTS / "resnet50_cbam_keras.weights.h5"))

pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
sp = json.load(open(RESULTS / "split_seed42.json"))
te_paths = np.array(sp["test"])
te_labels = np.array([CLASS_NAMES.index(label_of[p]) for p in te_paths])

ds = make_ds(te_paths, te_labels, 64, False, "keras", 0)
preds = model.predict(ds, verbose=0).argmax(axis=1)

men = CLASS_NAMES.index("meningioma")
pit = CLASS_NAMES.index("pituitary")
confused = np.where((te_labels == men) & (preds == pit))[0]
correct = np.where((te_labels == men) & (preds == men))[0]

idx = [int(confused[0]), int(confused[11]), int(confused[20])] + [int(i) for i in correct[:2]]
json.dump(idx, open("fl_xai_indices.json", "w"))
print("Saved indices:", idx)
