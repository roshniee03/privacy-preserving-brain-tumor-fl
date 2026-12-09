import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def acc(path):
    if not os.path.exists(path):
        return []
    return [float(x) for x in re.findall(r"accuracy=([\d.]+)%", open(path).read())]


b64 = acc("eval_v2_nodp_b64.txt")
nodp = acc("eval_v2_nodp.txt")
dp8 = acc("eval_v2_dp_eps8.txt")
dp45 = acc("eval_v2_dp_eps4.5.txt")
frozen = acc("eval_v2f_dp_eps4.5.txt")
print({"b64": len(b64), "nodp": len(nodp), "dp8": len(dp8), "dp45": len(dp45), "frozen": len(frozen)})

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
ax.plot(range(1, len(b64) + 1), b64, marker="o", ms=3, label="No DP, batch 64")
ax.plot(range(1, len(nodp) + 1), nodp, marker="o", ms=3, label="No DP, matched (batch 256)")
ax.plot(range(1, len(dp8) + 1), dp8, marker="o", ms=3, label=r"DP, $\epsilon\approx8$")
ax.plot(range(1, len(dp45) + 1), dp45, marker="o", ms=3, label=r"DP, $\epsilon\approx4.5$")
if frozen:
    ax.plot(range(1, len(frozen) + 1), frozen, marker="s", ms=3, label=r"DP, $\epsilon\approx4.5$, frozen backbone")
ax.axhline(90, color="gray", ls="--", lw=0.8)
ax.text(20, 90.6, "90% target (NFR1)", ha="right", fontsize=8, color="gray")
ax.set_xlabel("Communication round")
ax.set_ylabel("Test accuracy (%)")
ax.set_xticks(range(1, 21))
ax.set_ylim(25, 100)
ax.grid(alpha=0.25)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig("fl_accuracy_by_round.png")

fig, ax = plt.subplots(figsize=(6, 4.2), dpi=200)
ax.plot([4.497, 7.9995], [dp45[-1], dp8[-1]], marker="o", color="tab:red", label="DP (12 rounds, batch 256)")
ax.annotate(f"{dp45[-1]:.2f}%", (4.497, dp45[-1]), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.annotate(f"{dp8[-1]:.2f}%", (7.9995, dp8[-1]), textcoords="offset points", xytext=(-38, 6), fontsize=8)
if frozen:
    ax.plot([4.497], [frozen[-1]], marker="*", ms=11, color="tab:purple", ls="none", label="DP, frozen backbone")
    ax.annotate(f"{frozen[-1]:.2f}%", (4.497, frozen[-1]), textcoords="offset points", xytext=(8, 4), fontsize=8)
ax.axhline(nodp[-1], color="tab:blue", ls="--", label=f"No DP, matched ({nodp[-1]:.2f}%)")
ax.axhline(b64[-1], color="tab:green", ls="--", label=f"No DP, batch 64 ({b64[-1]:.2f}%)")
ax.axhline(90, color="gray", ls=":", lw=0.8)
ax.set_xlabel(r"Privacy budget $\epsilon$ ($\delta=10^{-5}$)")
ax.set_ylabel("Test accuracy (%)")
ax.set_xlim(3, 9.5)
ax.set_ylim(40, 100)
ax.grid(alpha=0.25)
ax.legend(fontsize=7, loc="center right")
fig.tight_layout()
fig.savefig("privacy_utility_curve.png")
print("saved both figures")
