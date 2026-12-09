from dp_sgd import compute_epsilon
N = 1536
for sigma in (2.5, 3.0, 3.5, 4.0):
    row = []
    for rounds in (5, 8, 10):
        eps = compute_epsilon(N, 256, sigma, 8 * rounds, 1e-5)
        eps = eps[0] if isinstance(eps, tuple) else eps
        row.append(f"r{rounds}: {eps:.2f}")
    print(f"B=256 sigma={sigma}: " + "  ".join(row))
