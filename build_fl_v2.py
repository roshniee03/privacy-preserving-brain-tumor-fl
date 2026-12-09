"""Build leak-free federated client folders (symlinks) from images that appear in
NEITHER test set (original 1,441 / leak-pruned 588) nor the external set."""
import csv, hashlib, json, os, shutil
import numpy as np
from pathlib import Path

R = Path("results_centralized")
OUT = Path("data_prepared_fl_v2")
K = 5
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

pool = {r["path"]: r["label"] for r in csv.DictReader(open(R / "pool_unique.csv"))}
orig = json.load(open(R / "split_seed42.json"))
cl_file = R / "split_seed42_clustered.json"
if not cl_file.exists():
    cl_file = R / "clustered_backup" / "split_seed42_clustered.json"
clus = json.load(open(cl_file))

test_any = set(orig["test"]) | set(clus["test"])
train_ok = (set(orig["train"]) - set(clus["test"])) - set(orig["test"])
print(f"original train {len(orig['train'])}, pruned train {len(clus['train'])}, "
      f"in both and not in any test: {len(train_ok)}")
print(f"images in either test set: {len(test_any)}")

if OUT.exists():
    shutil.rmtree(OUT)
rng = np.random.RandomState(42)
assign = {k: {c: [] for c in CLASSES} for k in range(K)}
for c in CLASSES:
    paths = sorted(p for p in train_ok if pool[p] == c)
    paths = [paths[i] for i in rng.permutation(len(paths))]
    for k, chunk in enumerate(np.array_split(np.array(paths, dtype=object), K)):
        assign[k][c] = list(chunk)

client_md5 = set()
for k in range(K):
    n = 0
    for c in CLASSES:
        d = OUT / f"fl_client_{k}" / c
        d.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(assign[k][c]):
            os.symlink(os.path.abspath(p), d / f"{i:05d}_{os.path.basename(p)}")
            client_md5.add(md5(p))
            n += 1
    print(f"fl_client_{k}: {n} images  " + "  ".join(f"{c}={len(assign[k][c])}" for c in CLASSES))

test_md5 = {md5(p) for p in test_any}
ext_md5 = {r["md5"] for r in csv.DictReader(open(R / "external_unique.csv"))}
print(f"\nVERIFY  overlap with either test set: {len(client_md5 & test_md5)}   "
      f"overlap with external: {len(client_md5 & ext_md5)}   (both must be 0)")
json.dump({"source": "split_seed42 train AND clustered train, minus both test sets",
           "clients": {str(k): {c: len(v) for c, v in assign[k].items()} for k in range(K)}},
          open(OUT / "manifest.json", "w"), indent=1)
