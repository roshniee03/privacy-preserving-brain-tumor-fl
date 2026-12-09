from model import build_hybridneuro
"""Rebuilds each case as a true 5-method panel (adds SHAP, which was saved
separately as .npy to isolate it from the other four during debugging), and
produces one combined grid: confused cases (top rows) vs correct cases
(bottom rows), all 5 methods, for direct visual comparison in Chapter 5."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from train_centralized import BUILDERS, CLASS_NAMES, RESULTS, make_ds
import xai as X

OUT_DIR = Path("xai_outputs_fl")
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)

def load_and_preprocess(path, size=224):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    rgb_uint8 = np.array(img, dtype=np.uint8)
    x = rgb_uint8.astype(np.float32)
    x_bgr = x[..., ::-1] - BGR_MEAN
    return np.expand_dims(x_bgr, axis=0), rgb_uint8

model = build_hybridneuro()
model.load_weights(str(__import__("pathlib").Path("ckpt_runD_nodp_10/round_009.weights.h5")))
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
correct = np.where((te_labels == meningioma_idx) & (preds_all == meningioma_idx))[0]
sample_idx = [38, 532, 1055, 0, 3]

grid_rows = []
method_names = ["Original", "Grad-CAM", "Grad-CAM++", "Score-CAM", "LIME", "SHAP"]

for i in sample_idx:
    path = te_paths[i]
    true_idx = te_labels[i]
    stem = Path(path).stem
    npy_path = OUT_DIR / f"{stem}_shap_values.npy"

    x, rgb = load_and_preprocess(path)
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(probs.argmax())
    conf = float(probs[pred_idx])

    hm_gc = X.grad_cam(model, x, pred_idx)
    hm_gcpp = X.grad_cam_plusplus(model, x, pred_idx)
    hm_sc = X.score_cam(model, x, pred_idx, max_channels=64)
    lime_img = X.lime_explain(model, rgb, pred_idx, num_samples=500)

    shap_vals = np.load(npy_path)
    print(f"  {stem}: raw SHAP shape = {shap_vals.shape}")
    shap_vals = np.squeeze(shap_vals)  # drop batch / num-output singleton dims
    if shap_vals.ndim == 3:
        shap_map = np.abs(shap_vals).sum(axis=-1)  # sum over color channels -> (H, W)
    elif shap_vals.ndim == 2:
        shap_map = np.abs(shap_vals)
    else:
        raise ValueError(f"Unexpected SHAP shape after squeeze: {shap_vals.shape}")
    shap_norm = (shap_map - shap_map.min()) / (shap_map.max() - shap_map.min() + 1e-8)
    shap_norm = shap_norm.astype(np.float32)

    row_imgs = [
        rgb,
        X.overlay_heatmap(hm_gc, rgb),
        X.overlay_heatmap(hm_gcpp, rgb),
        X.overlay_heatmap(hm_sc, rgb),
        lime_img,
        X.overlay_heatmap(shap_norm, rgb),
    ]
    status = "CONFUSED" if pred_idx != true_idx else "correct"
    row_label = f"{status}: true={CLASS_NAMES[true_idx]} pred={CLASS_NAMES[pred_idx]} (conf={conf:.2f})"
    grid_rows.append((row_label, row_imgs))

    fig, axes = plt.subplots(1, 6, figsize=(21, 4))
    for ax, img, title in zip(axes, row_imgs, method_names):
        ax.imshow(img); ax.set_title(title); ax.axis("off")
    fig.suptitle(f"{stem} | {row_label}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{stem}_FULL5_panel.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}_FULL5_panel.png")

n_rows = len(grid_rows)
fig, axes = plt.subplots(n_rows, 6, figsize=(21, 3.6 * n_rows))
for r, (row_label, row_imgs) in enumerate(grid_rows):
    for c, (img, title) in enumerate(zip(row_imgs, method_names)):
        ax = axes[r, c]
        ax.imshow(img); ax.axis("off")
        if r == 0:
            ax.set_title(title, fontsize=12)
    axes[r, 0].set_ylabel(row_label, fontsize=9, rotation=0, ha="right", va="center")
fig.suptitle("Meningioma cases: confused (top 3) vs. correct (bottom 2) -- all five XAI methods",
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / "COMBINED_comparison_grid.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("\nSaved combined grid: xai_outputs/COMBINED_comparison_grid.png")
