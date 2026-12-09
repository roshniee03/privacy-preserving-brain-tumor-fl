import os, time, csv, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path
import numpy as np
from PIL import Image
from model import build_hybridneuro
import xai as X

BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)
CKPT = "ckpt_runE_12rounds/round_012.weights.h5"
IDX = [0, 3, 38]

def prep(path):
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    rgb = np.array(img, dtype=np.uint8)
    x = rgb.astype(np.float32)[..., ::-1] - BGR_MEAN
    return np.expand_dims(x, 0), rgb

res = Path("results_centralized")
pool = list(csv.DictReader(open(res / "pool_unique.csv")))
te = json.load(open(res / "split_seed42.json"))["test"]

model = build_hybridneuro()
model.load_weights(CKPT)

bg_paths = [te[i] for i in np.random.RandomState(0).choice(len(te), 10, replace=False)]
bg = np.concatenate([prep(p)[0] for p in bg_paths], axis=0)

def run_all(x, rgb, c):
    t = {}
    s = time.time(); X.grad_cam(model, x, c); t["Grad-CAM"] = time.time() - s
    s = time.time(); X.grad_cam_plusplus(model, x, c); t["Grad-CAM++"] = time.time() - s
    s = time.time(); X.score_cam(model, x, c); t["Score-CAM"] = time.time() - s
    s = time.time(); X.lime_explain(model, rgb, c, num_samples=500); t["LIME"] = time.time() - s
    s = time.time(); X.shap_explain(model, x, bg, c); t["SHAP"] = time.time() - s
    return t

x, rgb = prep(te[IDX[0]])
c = int(model.predict(x, verbose=0)[0].argmax())
print("Warm-up run (not counted)...")
run_all(x, rgb, c)

totals = []
for i in IDX:
    x, rgb = prep(te[i])
    c = int(model.predict(x, verbose=0)[0].argmax())
    t = run_all(x, rgb, c)
    tot = sum(t.values())
    totals.append(tot)
    print(f"test image {i}: " + ", ".join(f"{k} {v:.1f}s" for k, v in t.items()) + f" | TOTAL {tot:.1f}s")
print(f"Mean total over {len(IDX)} images: {np.mean(totals):.1f}s  (NFR2 target: 10 s)")
