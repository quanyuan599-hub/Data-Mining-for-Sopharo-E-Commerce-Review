"""Redraw all 12 figures with NO embedded titles (captions live in the docx).
Also fix Figure 3 so the legend never overlaps the bars and the layout looks
clean even when some validation protocols are missing accuracy/F1 values."""
import os, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import shap

ROOT = "/home/ubuntu/task4_final"
FIG  = os.path.join(ROOT, "figures")
OUT  = os.path.join(ROOT, "outputs")

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10,
})
sns.set_style("whitegrid")

# ---------- load saved artefacts ----------
metrics = pd.read_csv(os.path.join(OUT, "task4_metrics.csv"))
coef    = pd.read_csv(os.path.join(OUT, "task4_lr_coefficients.csv"))
perm    = pd.read_csv(os.path.join(OUT, "task4_perm_importance.csv"))
shap_df = pd.read_csv(os.path.join(OUT, "task4_shap_importance.csv"))
seg_df  = pd.read_csv(os.path.join(OUT, "task4_segment_coefficients.csv"))
cons    = pd.read_csv(os.path.join(OUT, "task4_consistency.csv"))
df      = pd.read_csv(os.path.join(ROOT, "task4_modeling_data.csv"))
key     = json.load(open(os.path.join(OUT, "task4_key_numbers.json")))
y       = df["is_recommended"].astype(int).values

# =========================================================
# Fig 1 — feature architecture (no title)
# =========================================================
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
fig, ax = plt.subplots(figsize=(11.4, 6.0))
y_pos = list(range(len(GROUPS_ORDER)))[::-1]
max_count = max(len(f) for _, f, _ in GROUPS_ORDER)
for y_, (name, feats, color) in zip(y_pos, GROUPS_ORDER):
    ax.barh(y_, len(feats), color=color, edgecolor="white", height=0.72)
    ax.text(len(feats)-0.15, y_, str(len(feats)), va="center", ha="right",
            color="white", fontsize=12, fontweight="bold")
    ax.text(-0.25, y_, name, va="center", ha="right",
            fontsize=11, fontweight="bold", color="#222")
    ax.text(len(feats)+0.25, y_, "  ·  ".join(feats),
            va="center", ha="left", fontsize=9, color="#444")
ax.set_xlim(-0.2, max_count+13)
ax.set_yticks([])
ax.set_xlabel("Number of features in the group")
ax.spines[['top','right','left']].set_visible(False)
ax.grid(axis="x", alpha=0.4)
plt.savefig(os.path.join(FIG, "fig01_feature_architecture.png"))
plt.close()

# =========================================================
# Fig 2 — KPI distribution + brand baseline
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
counts = pd.Series(y).value_counts().sort_index()
bars = ax.bar(["Not Recommended (0)", "Recommended (1)"],
              counts.values, color=["#E76F51", "#2A9D8F"])
for b, c in zip(bars, counts.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+30,
            f"{c}\n({c/len(y)*100:.1f}%)", ha="center", fontsize=10)
ax.set_ylabel("Reviews"); ax.set_ylim(0, max(counts.values)*1.18)
ax.spines[['top','right']].set_visible(False)

ax = axes[1]
br = df.groupby("brand_name")["is_recommended"].mean().sort_values()
colors = ["#E76F51" if i==0 else "#F4A261" if i==1 else "#2A9D8F"
          for i in range(len(br))]
bars = ax.barh(br.index, br.values*100, color=colors)
for b, v in zip(bars, br.values):
    ax.text(v*100+0.3, b.get_y()+b.get_height()/2,
            f"{v*100:.1f}%", va="center", fontsize=10)
ax.set_xlim(70, 90); ax.set_xlabel("Recommendation rate (%)")
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig02_kpi_distribution.png"))
plt.close()

# =========================================================
# Fig 3 — model performance (NEW, no overlap, no title)
# Strategy: split the chart so each protocol has its own slot,
# but only the metrics actually computed under that protocol
# get a bar — no empty zero-height bars in the lower-left.
# =========================================================
plot_df = metrics.copy()
# rebuild rows long-form, dropping NaN cells
long = plot_df.melt(id_vars=["model","protocol"],
                    value_vars=["accuracy","f1","roc_auc"],
                    var_name="metric", value_name="value").dropna()
metric_label = {"accuracy":"Accuracy","f1":"F1","roc_auc":"ROC-AUC"}
metric_color = {"accuracy":"#1F77B4","f1":"#2A9D8F","roc_auc":"#E76F51"}
long["metric_lbl"] = long["metric"].map(metric_label)
long["color"]      = long["metric"].map(metric_color)
long["proto_id"]   = long["model"]+" — "+long["protocol"]

# bar positions: each (proto_id, metric) gets its own x position
proto_order = plot_df["model"].astype(str)+" — "+plot_df["protocol"].astype(str)
proto_order = proto_order.tolist()
metric_order = ["accuracy","f1","roc_auc"]
xs = []
for i, p in enumerate(proto_order):
    for j, m in enumerate(metric_order):
        xs.append((p, m, i*4 + j))
pos_df = pd.DataFrame(xs, columns=["proto_id","metric","x"])
plot_long = long.merge(pos_df, on=["proto_id","metric"])

fig, ax = plt.subplots(figsize=(11.5, 5.4))
for _, r in plot_long.iterrows():
    ax.bar(r["x"], r["value"], 0.85, color=r["color"], edgecolor="white")
    ax.text(r["x"], r["value"]+0.012, f"{r['value']:.3f}",
            ha="center", va="bottom", fontsize=8.5)

# group ticks: one tick per protocol, centred on the middle metric
group_centres = [i*4 + 1 for i in range(len(proto_order))]
ax.set_xticks(group_centres)
ax.set_xticklabels(proto_order, rotation=18, ha="right")

# legend OUTSIDE on the right so it never overlaps bars
legend_handles = [Patch(facecolor=metric_color[m], label=metric_label[m])
                  for m in metric_order]
ax.legend(handles=legend_handles, loc="center left",
          bbox_to_anchor=(1.005, 0.5), frameon=False, title="Metric")

ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.spines[['top','right']].set_visible(False)
ax.grid(axis="y", alpha=0.4)
# light shading between protocol groups
for i in range(len(proto_order)):
    if i % 2 == 0:
        ax.axvspan(i*4 - 0.7, i*4 + 2.7, color="#f5f5f5", alpha=0.6,
                   zorder=0)
plt.savefig(os.path.join(FIG, "fig03_model_performance.png"))
plt.close()

# =========================================================
# Fig 4 — ROC + PR (no title; keep subplot mini-titles? remove suptitle)
# Re-run model briefly to get curves
# =========================================================
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, precision_recall_curve, \
    roc_auc_score, average_precision_score

# rebuild X exactly as in modeling script
df["submission_time"] = pd.to_datetime(df["submission_time"], errors="coerce")
df = df.sort_values("submission_time").reset_index(drop=True)
df["time_month"] = ((df["submission_time"]-df["submission_time"].min()).dt.days/30.0)
df["price_log"] = np.log1p(df["price_usd"].fillna(df["price_usd"].median()))
df["review_length_log"] = np.log1p(df["review_word_count"].fillna(0))
df["skin_type"] = df["skin_type"].fillna("Unknown")

aspect_cols = [c for c in df.columns if c.startswith("aspect_")]
asp = df[aspect_cols].rename(columns={
    "aspect_efficacy_results_per_100w":"asp_efficacy",
    "aspect_hydration_barrier_per_100w":"asp_hydration",
    "aspect_irritation_sensitivity_per_100w":"asp_irritation",
    "aspect_breakouts_acne_per_100w":"asp_breakouts",
    "aspect_texture_application_per_100w":"asp_texture",
    "aspect_value_price_per_100w":"asp_value",
    "aspect_packaging_function_per_100w":"asp_packaging",
    "aspect_scent_sensorial_per_100w":"asp_scent"})
text_signals = pd.DataFrame({"sentiment_score":df["sentiment_score"].fillna(0),
                             "exclamation_count":df["exclamation_count"].fillna(0)})
brand_d = pd.get_dummies(df["brand_name"], prefix="brand").drop(columns=["brand_Drunk Elephant"])
brand_d.columns = [c.replace(" ","_") for c in brand_d.columns]
skin_d  = pd.get_dummies(df["skin_type"], prefix="skin").drop(columns=["skin_Combination"])
theme_d = pd.get_dummies(df["theme_label"].fillna("Unknown"), prefix="theme")
theme_d.columns = [f"theme_{i+1}" for i in range(theme_d.shape[1])]
X = pd.concat([text_signals, asp,
               df[["price_log","review_length_log","time_month"]],
               brand_d, skin_d, theme_d], axis=1)
y = df["is_recommended"].astype(int).values
X_tr, X_te, y_tr, y_te = train_test_split(X,y,test_size=0.25,
                                          stratify=y, random_state=42)
sc = StandardScaler(); X_tr_s = sc.fit_transform(X_tr); X_te_s = sc.transform(X_te)
lr = LogisticRegression(penalty="l2", C=1.0, solver="liblinear",
                        class_weight="balanced", max_iter=2000,
                        random_state=42).fit(X_tr_s, y_tr)
rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=4,
                            class_weight="balanced", n_jobs=-1,
                            random_state=42).fit(X_tr, y_tr)
prob_lr = lr.predict_proba(X_te_s)[:,1]
prob_rf = rf.predict_proba(X_te)[:,1]
auc_lr = roc_auc_score(y_te, prob_lr); ap_lr = average_precision_score(y_te, prob_lr)
auc_rf = roc_auc_score(y_te, prob_rf); ap_rf = average_precision_score(y_te, prob_rf)
fpr_lr, tpr_lr, _ = roc_curve(y_te, prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_te, prob_rf)
prc_lr, rec_lr, _ = precision_recall_curve(y_te, prob_lr)
prc_rf, rec_rf, _ = precision_recall_curve(y_te, prob_rf)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.plot(fpr_lr, tpr_lr, color="#1F77B4", lw=2,
        label=f"Logistic Regression (AUC={auc_lr:.3f})")
ax.plot(fpr_rf, tpr_rf, color="#E76F51", lw=2,
        label=f"Random Forest (AUC={auc_rf:.3f})")
ax.plot([0,1],[0,1], "--", color="grey", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right"); ax.spines[['top','right']].set_visible(False)
ax = axes[1]
ax.plot(rec_lr, prc_lr, color="#1F77B4", lw=2,
        label=f"Logistic Regression (PR-AUC={ap_lr:.3f})")
ax.plot(rec_rf, prc_rf, color="#E76F51", lw=2,
        label=f"Random Forest (PR-AUC={ap_rf:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.legend(loc="lower left"); ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig04_roc_pr.png"))
plt.close()

# =========================================================
# Fig 5 — LR coefficients (no title)
# =========================================================
top = coef.head(12).iloc[::-1]
colors = ["#2A9D8F" if v>0 else "#E76F51" for v in top["coefficient"]]
fig, ax = plt.subplots(figsize=(10, 5.6))
bars = ax.barh(top["feature"], top["coefficient"], color=colors)
for b, v, orr in zip(bars, top["coefficient"], top["odds_ratio"]):
    x = v + (0.04 if v>=0 else -0.04)
    ha = "left" if v>=0 else "right"
    ax.text(x, b.get_y()+b.get_height()/2,
            f"β={v:+.2f}  OR={orr:.2f}",
            va="center", ha=ha, fontsize=9)
ax.axvline(0, color="black", lw=0.7)
ax.set_xlabel("Standardised logistic-regression coefficient")
xmin, xmax = top["coefficient"].min(), top["coefficient"].max()
pad = (xmax - xmin)*0.55
ax.set_xlim(xmin-pad, xmax+pad)
legend_elements = [Patch(facecolor="#2A9D8F", label="Increase recommendation"),
                   Patch(facecolor="#E76F51", label="Decrease recommendation")]
ax.legend(handles=legend_elements, loc="lower right")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig05_lr_coefficients.png"))
plt.close()

# =========================================================
# Fig 6 — importance comparison (no title)
# =========================================================
top_features = perm.sort_values("rf_perm_auc_drop", ascending=False)\
                   .head(12)["feature"].tolist()
df_imp = (perm.set_index("feature").loc[top_features][["lr_perm_auc_drop","rf_perm_auc_drop"]]
            .join(shap_df.set_index("feature")[["mean_abs_shap"]]).reset_index())
df_imp["mean_abs_shap_norm"] = df_imp["mean_abs_shap"]/df_imp["mean_abs_shap"].max()\
                                * df_imp["rf_perm_auc_drop"].max()
fig, ax = plt.subplots(figsize=(10.5, 5.6))
xs = np.arange(len(df_imp)); w = 0.27
ax.bar(xs-w, df_imp["lr_perm_auc_drop"], w, label="LR · permutation ΔAUC", color="#1F77B4")
ax.bar(xs,   df_imp["rf_perm_auc_drop"], w, label="RF · permutation ΔAUC", color="#E76F51")
ax.bar(xs+w, df_imp["mean_abs_shap_norm"], w,
       label="RF · |SHAP| (rescaled)", color="#7E57C2")
ax.set_xticks(xs); ax.set_xticklabels(df_imp["feature"], rotation=35, ha="right")
ax.set_ylabel("Importance (ΔAUC when shuffled)")
ax.legend(loc="upper right")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig06_importance_comparison.png"))
plt.close()

# =========================================================
# Fig 7 — SHAP summary (no embedded title)
# Use shap with show=False, then drop any auto title.
# =========================================================
expl = shap.TreeExplainer(rf)
shap_values_full = expl.shap_values(X_te)
if isinstance(shap_values_full, list):
    shap_pos = shap_values_full[1]
elif shap_values_full.ndim == 3:
    shap_pos = shap_values_full[..., 1]
else:
    shap_pos = shap_values_full
plt.figure(figsize=(10, 5.6))
shap.summary_plot(shap_pos, X_te, max_display=12, show=False, plot_size=(10, 5.6))
# Remove any title shap might have added
for ax in plt.gcf().axes:
    ax.set_title("")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig07_shap_summary.png"), dpi=180,
            bbox_inches="tight")
plt.close()

# =========================================================
# Fig 8 — heatmap (no title)
# =========================================================
heat = (df.groupby(["skin_type","brand_name"])["is_recommended"].mean()*100).unstack()
heat = heat.loc[["Combination","Dry","Normal","Oily","Unknown"]]
fig, ax = plt.subplots(figsize=(8.4, 4.6))
sns.heatmap(heat, annot=True, fmt=".1f", cmap="RdYlGn",
            vmin=70, vmax=92, cbar_kws={"label":"Recommendation rate (%)"},
            linewidths=0.5, ax=ax)
ax.set_xlabel(""); ax.set_ylabel("")
plt.savefig(os.path.join(FIG, "fig08_skin_brand_heatmap.png"))
plt.close()

# =========================================================
# Fig 9 — driver heterogeneity (no title)
# =========================================================
key_feats = ["sentiment_score","price_log","asp_hydration","asp_value",
             "asp_texture","asp_irritation","asp_breakouts","asp_efficacy"]
seg_pivot = (seg_df[seg_df["feature"].isin(key_feats)]
             .pivot(index="feature", columns="skin_type", values="coefficient")
             .loc[key_feats])
fig, ax = plt.subplots(figsize=(8.4, 5))
sns.heatmap(seg_pivot, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1.2, vmax=1.5, linewidths=0.5,
            cbar_kws={"label":"LR coefficient (signed)"}, ax=ax)
ax.set_xlabel(""); ax.set_ylabel("")
plt.savefig(os.path.join(FIG, "fig09_driver_by_skin.png"))
plt.close()

# =========================================================
# Fig 10 — price vs recommendation (no title)
# =========================================================
prod = (df.groupby(["brand_name","product_id"])
          .agg(rec_rate=("is_recommended","mean"),
               n=("is_recommended","size"),
               price=("price_usd","mean"))
          .reset_index())
fig, ax = plt.subplots(figsize=(10, 5))
brand_palette = {"Drunk Elephant":"#E76F51",
                 "Tatcha":"#7E57C2",
                 "The Ordinary":"#2A9D8F"}
for b, sub in prod.groupby("brand_name"):
    ax.scatter(sub["price"], sub["rec_rate"]*100,
               s=sub["n"]/2, color=brand_palette[b],
               alpha=0.65, edgecolor="white", linewidth=1, label=b)
ok = prod["price"].notna()
b1, b0 = np.polyfit(np.log1p(prod.loc[ok,"price"]),
                    prod.loc[ok,"rec_rate"]*100, 1)
xs = np.linspace(prod["price"].min(), prod["price"].max(), 100)
ax.plot(xs, b1*np.log1p(xs)+b0, "--", color="#444",
        label=f"log-linear fit (slope={b1:.1f})")
ax.set_xlabel("Average product price (USD, log scale)")
ax.set_xscale("log")
ax.set_ylabel("Recommendation rate (%)")
ax.legend(loc="lower left")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig10_price_vs_recommendation.png"))
plt.close()

# =========================================================
# Fig 11 — ranking consistency (no title, legend outside)
# =========================================================
top = cons.head(12).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9.8, 5.8))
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
ax.set_xlim(28, 0)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig11_rank_consistency.png"))
plt.close()

# =========================================================
# Fig 12 — action priority matrix (no title)
# =========================================================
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
fig, ax = plt.subplots(figsize=(10, 6.0))
for q in ["Do first","Plan","Quick win","Watch"]:
    sub = actions[actions["quadrant"]==q]
    ax.scatter(sub["feasibility"], sub["impact"],
               s=360, color=quad_colors[q], alpha=0.88,
               edgecolor="white", linewidth=1.6, label=q, zorder=3)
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
    if dx == 0:    ha = "center"
    elif dx > 0:   ha = "left"
    else:          ha = "right"
    ax.annotate(r["action"], (r["feasibility"], r["impact"]),
                xytext=(dx, dy), textcoords="offset points",
                ha=ha, fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.25",
                          facecolor="white", edgecolor="none", alpha=0.85))
ax.axhline(0.5, color="grey", lw=0.8, ls="--", zorder=1)
ax.axvline(0.5, color="grey", lw=0.8, ls="--", zorder=1)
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
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
          title="Quadrant", frameon=False)
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig12_action_priority.png"))
plt.close()

print("redrew all 12 figures without titles.")
