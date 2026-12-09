from dp_sgd import compute_epsilon

N = 1536   # approx. training images per client (assumption, checked below)
B = 64
print("Calibration check: sigma=1.0, round 6 (48 epochs) should be about 10.14")
for sigma in [1.0]:
    eps, steps = compute_epsilon(N, B, sigma, 48, 1e-5)
    print(f"  sigma={sigma}: eps={eps:.2f}, steps={steps}")

print("\nEpsilon by noise level and round (8 local epochs per round):")
print("sigma | round 3 | round 6 | round 10 | round 20")
for sigma in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
    row = []
    for rnd in [3, 6, 10, 20]:
        try:
            eps, _ = compute_epsilon(N, B, sigma, 8 * rnd, 1e-5)
            row.append(f"{eps:8.2f}")
        except Exception as e:
            row.append("   error")
    print(f"{sigma:5.1f} | " + " | ".join(row))

print("\nZero-noise test:")
try:
    eps, _ = compute_epsilon(N, B, 0.0, 48, 1e-5)
    print("  sigma=0.0 ->", eps)
except Exception as e:
    print("  sigma=0.0 -> raises:", type(e).__name__, e)
