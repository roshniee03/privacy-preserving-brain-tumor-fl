"""Fit the effective per-client size N so the accountant reproduces the epsilon
values logged by run E (sigma=3.5, batch 256), then solve sigma for eps=8."""
from dp_sgd import compute_epsilon

B, E, DELTA = 256, 8, 1e-5
OBS = [1.1858, 1.6983, 2.1050, 2.4476, 2.7754, 3.0646,
       3.3344, 3.5923, 3.8338, 4.0646, 4.2893, 4.5031]   # run E, rounds 1..12

def eps(N, s, rounds):
    r = compute_epsilon(N, B, s, E * rounds, DELTA)
    return r[0] if isinstance(r, tuple) else r

fits = []
for N in range(600, 12001, 8):
    try:
        err = sum((eps(N, 3.5, r) - OBS[r - 1]) ** 2 for r in range(1, 13))
        fits.append((err, N))
    except Exception:
        pass
fits.sort()
print("Best-fitting effective client sizes (lower error = better):")
for err, N in fits[:5]:
    print(f"  N={N:5d}  squared error={err:.5f}")

N = fits[0][1]
print(f"\nUsing N={N}.  Observed vs fitted epsilon per round (sigma=3.5):")
for r in range(1, 13):
    print(f"  round {r:2d}: observed {OBS[r-1]:.4f}   fitted {eps(N, 3.5, r):.4f}")

def solve(target):
    lo, hi = 0.5, 8.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if eps(N, mid, 12) > target:
            lo = mid
        else:
            hi = mid
    return hi

print("\nSigma needed after 12 rounds with the fitted N:")
for t in (6.0, 8.0, 10.0):
    s = solve(t)
    print(f"  target eps={t:4.1f}: sigma={s:.3f}  (check: {eps(N, s, 12):.3f})")
s8 = solve(8.0)
print(f"\nEpsilon per round at sigma={s8:.3f}:")
print("  " + "  ".join(f"r{r}:{eps(N, s8, r):.2f}" for r in range(1, 13)))
