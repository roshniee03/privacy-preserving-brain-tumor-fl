import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("final_figures", exist_ok=True)

# Non-private FL, balanced test set n=1441, rounds 1..10
np_acc = [83.21, 90.01, 92.16, 92.37, 93.55, 94.24, 94.59, 95.21, 96.04, 94.45]

# DP, batch 256, sigma 3.5, rounds 1..12 (eval_runE_12rounds.txt)
e_acc = [32.48, 38.58, 45.32, 50.31, 56.63, 60.72, 60.37, 62.32, 62.04, 62.66, 63.01, 62.94]
e_eps = [1.1858, 1.6983, 2.1050, 2.4476, 2.7754, 3.0646, 3.3344, 3.5923,
         3.8338, 4.0646, 4.2893, 4.5031]

# DP, batch 64, sigma 1.0, rounds 1..20
s1_acc = [29.35, 34.56, 44.76, 39.42, 43.86, 46.29, 42.47, 45.32, 43.72, 40.11,
          29.08, 28.59, 34.42, 34.91, 32.69, 31.51, 30.33, 32.06, 31.37, 30.74]
s1_eps = [4.2394, 5.7788, 7.0477, 8.1646, 9.1830, 10.1307, 11.0265, 11.9003, 12.7311, 13.5300,
          14.3049, 15.0493, 15.7750, 16.4841, 17.1739, 17.8513, 18.5219, 19.1614, 19.8008, 20.4403]

# DP, batch 64, sigma 2.0, rounds 1..8 (approx. epsilon from the log)
s2_acc = [19.57, 25.54, 21.93, 28.73, 27.41, 27.55, 27.34, 30.67]
s2_eps = [1.07, 1.53, 1.89, 2.20, 2.48, 2.74, 2.99, 3.21]

# DP, batch 64, sigma 1.5 (round 5 only)
s15_eps, s15_acc = 3.71, 29.63

# ---------- Figure 1: accuracy vs epsilon ----------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(e_eps, e_acc, "D-", color="#1a9850", linewidth=2.2,
        label="DP-FL, batch 256, sigma = 3.5 (rounds 1-12)")
ax.plot(s1_eps, s1_acc, "o-", color="#d9822b", label="DP-FL, batch 64, sigma = 1.0 (rounds 1-20)")
ax.plot(s2_eps, s2_acc, "s-", color="#2b7bd9", label="DP-FL, batch 64, sigma = 2.0 (rounds 1-8)")
ax.plot([s15_eps], [s15_acc], "^", color="#7b4fb0", markersize=9, label="DP-FL, batch 64, sigma = 1.5 (round 5)")
ax.axhline(np_acc[-1], color="#444", linestyle="--", linewidth=1.2,
           label=f"Non-private FL, final round = {np_acc[-1]:.1f}% (peak {max(np_acc):.1f}%)")
ax.axhline(31.5, color="#999", linestyle=":", linewidth=1.2, label="majority-class level (~31%)")
ax.axvline(5.0, color="#c0392b", linestyle="--", linewidth=1.2)
ax.text(5.15, 5, "target epsilon = 5", color="#c0392b", fontsize=9)
ax.set_xlabel("Privacy budget epsilon (delta = 1e-5, per client)")
ax.set_ylabel("Balanced test accuracy (%)")
ax.set_title("Privacy-utility trade-off: federated HybridNeuro")
ax.set_ylim(0, 100)
ax.set_xlim(0, 21.5)
ax.grid(alpha=0.3)
ax.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.90))
fig.tight_layout()
fig.savefig("final_figures/privacy_utility_curve.png", dpi=300)

# ---------- Figure 2: accuracy by round ----------
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(range(1, 11), np_acc, "o-", color="#444", label="Non-private FL")
ax.plot(range(1, 13), e_acc, "D-", color="#1a9850", linewidth=2.2, label="DP-FL, batch 256, sigma = 3.5")
ax.plot(range(1, 21), s1_acc, "o-", color="#d9822b", label="DP-FL, batch 64, sigma = 1.0")
ax.plot(range(1, 9), s2_acc, "s-", color="#2b7bd9", label="DP-FL, batch 64, sigma = 2.0")
ax.axhline(31.5, color="#999", linestyle=":", linewidth=1.2)
ax.set_xlabel("Communication round")
ax.set_xticks(range(1, 21))
ax.set_ylabel("Balanced test accuracy (%)")
ax.set_title("Federated training progress")
ax.set_ylim(0, 100)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig("final_figures/fl_accuracy_by_round.png", dpi=300)

print("\nSetting                               | epsilon | accuracy | kappa")
print("--------------------------------------|---------|----------|------")
print("Non-private FL, round 10 (final)      |   n/a   |  94.45%  | 0.925")
print("Non-private FL, round 9 (peak)        |   n/a   |  96.04%  | 0.947")
print("DP-FL B=256 sigma=3.5, round 12       |  4.50   |  62.94%  | 0.496")
print("DP-FL B=256 sigma=3.5, round 11 (peak)|  4.29   |  63.01%  | 0.499")
print("DP-FL B=64 sigma=1.0, round 6         | 10.13   |  46.29%  | 0.271")
print("DP-FL B=64 sigma=1.5, round 5         |  3.71   |  29.63%  | -0.008")
print("DP-FL B=64 sigma=2.0, round 8         |  3.21   |  30.67%  | 0.005")
