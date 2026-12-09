from dp_sgd import compute_epsilon
N = 1536          # approx. examples per client
for B in (64, 256):
    for sigma in (0.8, 1.0, 1.2, 1.5, 2.0):
        row = []
        for rounds in (5, 8, 10):
            eps = compute_epsilon(N, B, sigma, 8 * rounds, 1e-5); eps = eps[0] if isinstance(eps, tuple) else eps
            row.append(f"r{rounds}: {eps:.2f}")
        print(f"B={B:3d} sigma={sigma}: " + "  ".join(row))
