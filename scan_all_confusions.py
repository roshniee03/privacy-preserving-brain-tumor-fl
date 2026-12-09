"""Quick scan: Grad-CAM only (fast, no SHAP/LIME) on all 28 meningioma->pituitary
confusions, so we can eyeball which ones give the cleanest, most consistent
localization before picking the final 3 for the thesis figure."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds
import xai as X

OUT_DIR = Path("xai_outputs/confusion_scan")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)

def load_and_preprocess(path, size=224):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    rgb_uint8 = np.array(img, dtype=np.uint8)
    x = rgb_uint8.astype(np.float32)
    x_bgr = x[..., ::-1] - BGR_MEAN
    return np.expand_dims(x_bgr, axis=0), rgb_uint8

model = BUILDERS["resnet50_cbam"]()
model.load_weights(str(RESULTS / "resnet50_cbam_keras.weights.h5"))
print("Model loaded.")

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
print(f"Found {len(confused)} confused cases. Generating Grad-CAM + Score-CAM panels...")

for n, i in enumerate(confused):
    path = te_paths[i]
    stem = Path(path).stem
    x, rgb = load_and_preprocess(path)
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(probs.argmax())
    conf = float(probs[pred_idx])

    hm_gc = X.grad_cam(model, x, pred_idx)
    hm_sc = X.score_cam(model, x, pred_idx, max_channels=64)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(rgb); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(X.overlay_heatmap(hm_gc, rgb)); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(X.overlay_heatmap(hm_sc, rgb)); axes[2].set_title("Score-CAM"); axes[2].axis("off")
    fig.suptitle(f"[{n}] {stem} conf={conf:.2f}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{n:02d}_{stem}_scan.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

print(f"\nDone. {len(confused)} scan panels saved in {OUT_DIR}/")
print("Open them, pick the cleanest 1-2 (tight, consistent hotspot, not on skull/background),")
print("note the index number in brackets, and tell me which index you want to use.")
