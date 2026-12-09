"""Runs the five-method XAI module on the centralized ResNet50+CBAM checkpoint,
targeting the meningioma->pituitary confusion cases (Table V of the paper)."""
import csv, json
from pathlib import Path
import numpy as np

from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds
import xai_core as xc

OUT_DIR = Path("xai_outputs")
OUT_DIR.mkdir(exist_ok=True)

# --- load model + checkpoint (same one used in Chapter 4 results) ---
model = BUILDERS["resnet50_cbam"]()
ckpt = RESULTS / "resnet50_cbam_keras.weights.h5"
model.load_weights(str(ckpt))
print(f"Loaded {ckpt}")

# --- find test-set paths/labels, get predictions to locate confusions ---
pool = list(csv.DictReader(open(RESULTS / "pool_unique.csv")))
label_of = {r["path"]: r["label"] for r in pool}
sp = json.load(open(RESULTS / "split_seed42.json"))
te_paths = np.array(sp["test"])
te_labels = np.array([CLASS_NAMES.index(label_of[p]) for p in te_paths])

ds = make_ds(te_paths, te_labels, 64, False, "keras", 0)
probs_all = model.predict(ds, verbose=0)
preds_all = probs_all.argmax(axis=1)

meningioma_idx = CLASS_NAMES.index("meningioma")
pituitary_idx = CLASS_NAMES.index("pituitary")
confused = np.where((te_labels == meningioma_idx) & (preds_all == pituitary_idx))[0]
correct_meningioma = np.where((te_labels == meningioma_idx) & (preds_all == meningioma_idx))[0]

print(f"Found {len(confused)} meningioma->pituitary confusions, "
      f"{len(correct_meningioma)} correct meningioma predictions")

# Take up to 3 confused + 2 correct, for a focused case study
sample_idx = list(confused[:3]) + list(correct_meningioma[:2])

layer_name = xc.find_last_conv_layer(model)
print(f"Using conv layer: {layer_name}")

# background for SHAP: a few random training-distribution images
bg_paths = te_paths[np.random.RandomState(0).choice(len(te_paths), 5, replace=False)]
bg_imgs = np.concatenate([xc.load_and_preprocess(p)[0] for p in bg_paths], axis=0)

for i in sample_idx:
    path = te_paths[i]
    true_idx = te_labels[i]
    x, rgb = xc.load_and_preprocess(path)
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(probs.argmax())
    conf = float(probs[pred_idx])

    cam1 = xc.gradcam(model, x, pred_idx, layer_name)
    cam2 = xc.gradcam_plusplus(model, x, pred_idx, layer_name)
    cam3 = xc.scorecam(model, x, pred_idx, layer_name)
    lime_img, _ = xc.lime_explain(model, rgb, pred_idx)
    shap_map = xc.shap_explain(model, x, bg_imgs, pred_idx)

    out_name = f"{Path(path).stem}_true-{CLASS_NAMES[true_idx]}_pred-{CLASS_NAMES[pred_idx]}.png"
    xc.save_combined(rgb, [cam1, cam2, cam3], lime_img, shap_map,
                      CLASS_NAMES[true_idx], CLASS_NAMES[pred_idx], conf,
                      OUT_DIR / out_name)
    print(f"  saved {out_name}")

print(f"\nDone. See {OUT_DIR}/")
