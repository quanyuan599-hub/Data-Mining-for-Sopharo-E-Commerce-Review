"""Fix legend / label overlaps in Figure 11 and Figure 12."""
import os, matplotlib, numpy as np, pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox":"tight",
    "font.family":"DejaVu Sans",
    "axes.titlesize":13, "axes.titleweight":"bold",
    "axes.labelsize":11
})
sns.set_style("whitegrid")

OUT_DIR = "/home/ubuntu/task4_final"

# ----- Fig 11 reload data and redraw -----
cons = pd.read_csv(os.path.join(OUT_DIR, "outputs/task4_consistency.csv"))
top = cons.head(12).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9.8, 6.0))
ys = np.arange(len(top))[::-1]
ax.scatter(top["lr_rank"],   ys, color="#1F77B4", s=110, label="LR coef rank", zorder=3)
ax.scatter(top["rf_rank"],   ys, color="#E76F51", s=110, label="RF perm rank", zorder=3)
ax.scatter(top["shap_rank"], ys, color="#7E57C2", s=110, label="SHAP rank",    zorder=3)
for i, row in top.iterrows():
    yy = ys[i]
    ax.plot([row["lr_rank"], row["rf_rank"], row["shap_rank"]],
            [yy,yy,yy], color="grey", alpha=0.5, lw=1.4, zorder=2)
ax.set_yticks(ys); ax.set_yticklabels(top["feature"])
ax.set_xlabel("Importance rank (1 = most important)")
ax.set_xlim(28, 0)   # so 1 is on the right side, more important is right
ax.set_title("Figure 11 · Cross-method ranking consistency  (LR coef vs RF perm vs SHAP)")
# legend outside on the right
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(OUT_DIR, "figures/fig11_rank_consistency.png"))
plt.close()

# ----- Fig 12 redraw -----
actions = pd.DataFrame([
    ["Sentiment-recovery system",       0.95, 0.55, "Plan"],
    ["Value-for-money messaging",       0.75, 0.85, "Do first"],
    ["Hydration / barrier reformulation", 0.55, 0.30, "Plan"],
    ["Texture-led creative refresh",    0.50, 0.85, "Quick win"],
    ["Oily-skin acquisition campaign",  0.45, 0.80, "Quick win"],
    ["Anti-irritation Dry-skin SKU",    0.40, 0.25, "Plan"],
    ["Packaging redesign",              0.20, 0.45, "Watch"],
    ["Repurchase loyalty programme",    0.30, 0.65, "Watch"],
], columns=["action","impact","feasibility","quadrant"])
quad_colors = {"Do first":"#E76F51","Quick win":"#2A9D8F",
               "Plan":"#1F77B4","Watch":"#888888"}
fig, ax = plt.subplots(figsize=(10, 6.4))
for q in ["Do first","Plan","Quick win","Watch"]:
    sub = actions[actions["quadrant"]==q]
    ax.scatter(sub["feasibility"], sub["impact"],
               s=360, color=quad_colors[q], alpha=0.88,
               edgecolor="white", linewidth=1.6, label=q, zorder=3)
# annotate, offset chosen to avoid quadrant labels
ann_offsets = {
    "Sentiment-recovery system":        (  0, -16),
    "Value-for-money messaging":        (-14,  -4),
    "Hydration / barrier reformulation":( 14,   4),
    "Texture-led creative refresh":     (-14,   4),
    "Oily-skin acquisition campaign":   (-14,  -4),
    "Anti-irritation Dry-skin SKU":     ( 14,   4),
    "Packaging redesign":               ( 14,  -4),
    "Repurchase loyalty programme":     ( 14,   4),
}
for _, r in actions.iterrows():
    dx, dy = ann_offsets.get(r["action"], (10,8))
    if dx == 0:
        ha = "center"
    elif dx > 0:
        ha = "left"
    else:
        ha = "right"
    ax.annotate(r["action"], (r["feasibility"], r["impact"]),
                xytext=(dx, dy), textcoords="offset points",
                ha=ha, fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.25",
                          facecolor="white", edgecolor="none",
                          alpha=0.85))
ax.axhline(0.5, color="grey", lw=0.8, ls="--", zorder=1)
ax.axvline(0.5, color="grey", lw=0.8, ls="--", zorder=1)
# quadrant labels — placed in corners with explicit boxes so they don't blend
def quad_label(x, y, text, color, ha, va):
    ax.text(x, y, text, color=color, fontsize=10, fontweight="bold",
            ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", edgecolor=color, linewidth=1.2,
                      alpha=0.95))
quad_label(0.04, 0.95, "PLAN — high impact, harder",       quad_colors["Plan"],     "left",  "top")
quad_label(0.96, 0.95, "DO FIRST — high impact, feasible",  quad_colors["Do first"], "right", "top")
quad_label(0.96, 0.05, "QUICK WIN — easy, modest impact",  quad_colors["Quick win"], "right", "bottom")
quad_label(0.04, 0.05, "WATCH — low priority",             quad_colors["Watch"],    "left",  "bottom")
ax.set_xlabel("Feasibility →")
ax.set_ylabel("Driver-evidenced impact →")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
ax.set_title("Figure 12 · Action Priority Matrix  "
             "(impact = Task 4 model evidence; feasibility judged with client)")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
          title="Quadrant", frameon=False)
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(OUT_DIR, "figures/fig12_action_priority.png"))
plt.close()
print("done")
