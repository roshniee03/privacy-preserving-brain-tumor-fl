from model import build_hybridneuro
"""Runs xai.py's five-method XAI module (thesis Sec 3.6.4) on the centralized
ResNet50+CBAM checkpoint, targeting meningioma->pituitary confusion cases."""
import csv, json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds
import xai as X

OUT_DIR = Path("xai_outputs_fl")
OUT_DIR.mkdir(exist_ok=True)

BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)

def load_and_preprocess(path, size=224):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    rgb_uint8 = np.array(img, dtype=np.uint8)
    x = rgb_uint8.astype(np.float32)
    x_bgr = x[..., ::-1] - BGR_MEAN
    return np.expand_dims(x_bgr, axis=0), rgb_uint8

model = build_hybridneuro()
ckpt = __import__("pathlib").Path("ckpt_runD_nodp_10/round_009.weights.h5")
model.load_weights(str(ckpt))
print(f"Loaded {ckpt}")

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
print(f"Found {len(confused)} confusions, {len(correct_meningioma)} correct meningioma preds")

sample_idx = [38, 532, 1055, 0, 3]

bg_paths = te_paths[np.random.RandomState(0).choice(len(te_paths), 10, replace=False)]
bg_imgs = np.concatenate([load_and_preprocess(p)[0] for p in bg_paths], axis=0)

for i in sample_idx:
    path = te_paths[i]
    true_idx = te_labels[i]
    x, rgb = load_and_preprocess(path)
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(probs.argmax())
    conf = float(probs[pred_idx])
    stem = Path(path).stem

    hm_gc = X.grad_cam(model, x, pred_idx)
    hm_gcpp = X.grad_cam_plusplus(model, x, pred_idx)
    hm_sc = X.score_cam(model, x, pred_idx, max_channels=64)
    lime_img = X.lime_explain(model, rgb, pred_idx, num_samples=500)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(rgb); axes[0].set_title(f"Original\ntrue={CLASS_NAMES[true_idx]}"); axes[0].axis("off")
    axes[1].imshow(X.overlay_heatmap(hm_gc, rgb)); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(X.overlay_heatmap(hm_gcpp, rgb)); axes[2].set_title("Grad-CAM++"); axes[2].axis("off")
    axes[3].imshow(X.overlay_heatmap(hm_sc, rgb)); axes[3].set_title("Score-CAM"); axes[3].axis("off")
    axes[4].imshow(lime_img); axes[4].set_title("LIME"); axes[4].axis("off")
    fig.suptitle(f"pred={CLASS_NAMES[pred_idx]} (conf={conf:.2f})  |  true={CLASS_NAMES[true_idx]}")
    plt.tight_layout()
    out_name = f"{stem}_true-{CLASS_NAMES[true_idx]}_pred-{CLASS_NAMES[pred_idx]}_4methods.png"
    plt.savefig(OUT_DIR / out_name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_name}")

    try:
        sv = X.shap_explain(model, x, bg_imgs, pred_idx)
        np.save(OUT_DIR / f"{stem}_shap_values.npy", sv.values)
        print(f"    SHAP values saved for {stem}")
    except Exception as e:
        print(f"    SHAP failed for {stem}: {e}")

print(f"\nDone. See {OUT_DIR}/")
