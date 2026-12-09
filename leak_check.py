"""Do any FL client images (data_prepared / data_prepared_fl_clean) also appear in
the held-out test split or the external set?  Compares exact file content (md5)."""
import csv, hashlib, json, os
from pathlib import Path

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

R = Path("results_centralized")
test_paths = json.load(open(R / "split_seed42.json"))["test"]
test_md5 = {md5(p) for p in test_paths}
ext_md5 = {r["md5"] for r in csv.DictReader(open(R / "external_unique.csv"))}
print(f"test images: {len(test_paths)} ({len(test_md5)} unique)   external: {len(ext_md5)} unique")

for root in ["data_prepared", "data_prepared_fl_clean"]:
    print(f"\n=== {root} ===")
    all_md5, per_client = set(), {}
    for c in sorted(Path(root).glob("fl_client_*")):
        hs = []
        for dp, _, fns in os.walk(c, followlinks=True):
            for fn in fns:
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    hs.append(md5(os.path.join(dp, fn)))
        per_client[c.name] = hs
        all_md5 |= set(hs)
        print(f"  {c.name}: {len(hs)} files, {len(set(hs))} unique   (x0.85 = {int(len(hs)*0.85)})")
    print(f"  all clients: {sum(len(v) for v in per_client.values())} files, {len(all_md5)} unique")
    print(f"  OVERLAP with TEST    : {len(all_md5 & test_md5)} images")
    print(f"  OVERLAP with EXTERNAL: {len(all_md5 & ext_md5)} images")
