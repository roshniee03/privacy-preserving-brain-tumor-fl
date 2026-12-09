"""Find the noise multiplier sigma that gives a target epsilon after 12 rounds
(batch 256, ~1536 images/client, 8 local epochs/round, delta=1e-5)."""
from dp_sgd import compute_epsilon

N, B, E, DELTA = 1536, 256, 8, 1e-5

def eps(sigma, rounds):
    r = compute_epsilon(N, B, sigma, E * rounds, DELTA)
    return r[0] if isinstance(r, tuple) else r

print("Calibration (should be about 4.50 for the finished run E):")
print(f"  sigma=3.5, 12 rounds -> eps = {eps(3.5, 12):.4f}\n")

for target in (6.0, 8.0, 10.0):
    lo, hi = 0.5, 6.0            # eps decreases as sigma grows
    for _ in range(40):
        mid = (lo + hi) / 2
        if eps(mid, 12) > target:
            lo = mid
        else:
            hi = mid
    print(f"target eps={target:4.1f}: sigma = {hi:.3f}  (eps after 12 rounds = {eps(hi, 12):.3f})")

s8 = None
lo, hi = 0.5, 6.0
for _ in range(40):
    mid = (lo + hi) / 2
    if eps(mid, 12) > 8.0:
        lo = mid
    else:
        hi = mid
s8 = hi
print(f"\nEpsilon per round for sigma={s8:.3f}:")
print("  " + "  ".join(f"r{r}:{eps(s8, r):.2f}" for r in range(1, 13)))
