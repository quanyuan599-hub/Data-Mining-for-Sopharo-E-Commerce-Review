"""Re-render Figure 1 (feature architecture) with no text overlap."""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox":"tight",
    "font.family":"DejaVu Sans",
    "axes.titlesize":13, "axes.titleweight":"bold",
    "axes.labelsize":11, "xtick.labelsize":10, "ytick.labelsize":10
})
sns.set_style("whitegrid")

GROUPS_ORDER = [
    ("Text — sentiment & style", ["sentiment_score", "exclamation_count"], "#2A9D8F"),
    ("Text — aspect signals (8 / 100w)", [
        "asp_efficacy", "asp_hydration", "asp_irritation", "asp_breakouts",
        "asp_texture", "asp_value", "asp_packaging", "asp_scent"], "#1F77B4"),
    ("Text — NMF theme dummies", [f"theme_{i}" for i in range(1,9)], "#7E57C2"),
    ("Structured — brand", ["brand_Tatcha", "brand_The_Ordinary"], "#E76F51"),
    ("Structured — skin type", [
        "skin_Dry","skin_Normal","skin_Oily","skin_Unknown"], "#F4A261"),
    ("Structured — price", ["price_log"], "#D62728"),
    ("Control / time", ["review_length_log","time_month"], "#999999"),
]

fig, ax = plt.subplots(figsize=(11.4, 6.4))
y_pos = list(range(len(GROUPS_ORDER)))[::-1]
max_count = max(len(f) for _, f, _ in GROUPS_ORDER)
for y, (name, feats, color) in zip(y_pos, GROUPS_ORDER):
    ax.barh(y, len(feats), color=color, edgecolor="white", height=0.72)
    # count number inside bar
    ax.text(len(feats)-0.15, y, str(len(feats)), va="center", ha="right",
            color="white", fontsize=12, fontweight="bold")
    # group label outside bar
    ax.text(-0.25, y, name, va="center", ha="right",
            fontsize=11, fontweight="bold", color="#222")
    # feature list outside bar
    ax.text(len(feats)+0.25, y, "  ·  ".join(feats),
            va="center", ha="left", fontsize=9, color="#444")

ax.set_xlim(-0.2, max_count+13)
ax.set_yticks([])
ax.set_xlabel("Number of features in the group")
ax.set_title("Figure 1 · Feature architecture — 27 features across 5 signal types")
ax.spines[['top','right','left']].set_visible(False)
ax.grid(axis="x", alpha=0.4)
plt.savefig("/home/ubuntu/task4_final/figures/fig01_feature_architecture.png")
plt.close()
print("done")
