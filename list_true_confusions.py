import csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds

BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)

def load(path, size=224):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.array(img, dtype=np.float32)[..., ::-1] - BGR_MEAN
    return np.expand_dims(x, 0)

model = BUILDERS["resnet50_cbam"]()
model.load_weights(str(RESULTS / "resnet50_cbam_keras.weights.h5"))

pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
sp = json.load(open(RESULTS / "split_seed42.json"))
te_paths = np.array(sp["test"])
te_labels = np.array([CLASS_NAMES.index(label_of[p]) for p in te_paths])

ds = make_ds(te_paths, te_labels, 64, False, "keras", 0)
preds = model.predict(ds, verbose=0).argmax(axis=1)
men, pit = CLASS_NAMES.index("meningioma"), CLASS_NAMES.index("pituitary")
confused = np.where((te_labels == men) & (preds == pit))[0]

print("idx | stem | single-image pred | conf")
for n, i in enumerate(confused):
    p = model.predict(load(te_paths[i]), verbose=0)[0]
    k = int(p.argmax())
    flag = "  <-- TRUE CONFUSION" if k == pit else ""
    print(f"[{n:02d}] {Path(te_paths[i]).stem:18s} {CLASS_NAMES[k]:11s} {p[k]:.2f}{flag}")
