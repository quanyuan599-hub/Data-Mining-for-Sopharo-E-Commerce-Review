"""
Task 4: Driver Modelling & Explainability (Final Version)
-----------------------------------------------------------------
KPI: is_recommended (binary)
Primary interpretable model:  Logistic Regression  (with class_weight='balanced')
Robustness checks            : Random Forest + Permutation Importance + SHAP
Validation                   : 75/25 holdout + 5-fold Stratified CV + Temporal split

Outputs:
  /home/ubuntu/task4_final/outputs/*.csv
  /home/ubuntu/task4_final/figures/*.png
"""
import os, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix,
                             precision_recall_curve, average_precision_score)
from sklearn.inspection import permutation_importance

import shap

# ---------- 0. global plotting style ----------
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})
sns.set_style("whitegrid")

ROOT = "/home/ubuntu/task4_final"
FIG  = os.path.join(ROOT, "figures")
OUT  = os.path.join(ROOT, "outputs")

# ---------- 1. load and engineer features ----------
df = pd.read_csv(os.path.join(ROOT, "task4_modeling_data.csv"))
print("raw:", df.shape)

# safety: drop rows missing the KPI
df = df.dropna(subset=["is_recommended"]).reset_index(drop=True)

# parse date for temporal split
df["submission_time"] = pd.to_datetime(df["submission_time"], errors="coerce")
df = df.sort_values("submission_time").reset_index(drop=True)
df["time_month"] = ((df["submission_time"] - df["submission_time"].min())
                    .dt.days / 30.0)

# log transforms
df["price_log"]         = np.log1p(df["price_usd"].fillna(df["price_usd"].median()))
df["review_length_log"] = np.log1p(df["review_word_count"].fillna(0))

# fill skin_type
df["skin_type"] = df["skin_type"].fillna("Unknown")

# 8 aspect signals already pre-computed per 100 words
aspect_cols = [c for c in df.columns if c.startswith("aspect_")]
print("aspect columns:", aspect_cols)

# ---- structured / control encoding ----
brand_d   = pd.get_dummies(df["brand_name"], prefix="brand", drop_first=False)
skin_d    = pd.get_dummies(df["skin_type"],  prefix="skin",  drop_first=False)
theme_d   = pd.get_dummies(df["theme_label"].fillna("Unknown"),
                           prefix="theme", drop_first=False)

# drop the *baseline* level for brand & skin (focal brand / Combination skin)
brand_d = brand_d.drop(columns=["brand_Drunk Elephant"])
skin_d  = skin_d.drop(columns=["skin_Combination"])

# rename for cleaner labels
brand_d.columns = [c.replace(" ", "_") for c in brand_d.columns]
theme_d.columns = [f"theme_{i+1}" for i in range(theme_d.shape[1])]
theme_label_map = dict(zip(theme_d.columns,
                           sorted(df["theme_label"].fillna("Unknown").unique())))
print("theme map:", theme_label_map)

# pretty short aspect labels
ASPECT_PRETTY = {
    "aspect_efficacy_results_per_100w":      "asp_efficacy",
    "aspect_hydration_barrier_per_100w":     "asp_hydration",
    "aspect_irritation_sensitivity_per_100w":"asp_irritation",
    "aspect_breakouts_acne_per_100w":        "asp_breakouts",
    "aspect_texture_application_per_100w":   "asp_texture",
    "aspect_value_price_per_100w":           "asp_value",
    "aspect_packaging_function_per_100w":    "asp_packaging",
    "aspect_scent_sensorial_per_100w":       "asp_scent",
}
asp = df[aspect_cols].rename(columns=ASPECT_PRETTY)

text_signals = pd.DataFrame({
    "sentiment_score":  df["sentiment_score"].fillna(0),
    "exclamation_count":df["exclamation_count"].fillna(0),
})

X = pd.concat(
    [text_signals, asp,
     df[["price_log", "review_length_log", "time_month"]],
     brand_d, skin_d, theme_d],
    axis=1
)
y = df["is_recommended"].astype(int).values
print("feature matrix:", X.shape, "  positive rate:", y.mean().round(3))

X.to_csv(os.path.join(OUT, "task4_feature_matrix.csv"), index=False)

# Friendly group labels for the feature-architecture chart
GROUPS = {}
for c in X.columns:
    if c in ["sentiment_score", "exclamation_count"]:
        GROUPS[c] = "Text — sentiment & style"
    elif c.startswith("asp_"):
        GROUPS[c] = "Text — aspect signals"
    elif c.startswith("theme_"):
        GROUPS[c] = "Text — NMF theme"
    elif c.startswith("brand_"):
        GROUPS[c] = "Structured — brand"
    elif c.startswith("skin_"):
        GROUPS[c] = "Structured — skin type"
    elif c == "price_log":
        GROUPS[c] = "Structured — price"
    else:
        GROUPS[c] = "Control"

# ---------- 2. holdout split ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

# ---------- 3. fit Logistic Regression ----------
lr = LogisticRegression(penalty="l2", C=1.0, solver="liblinear",
                        class_weight="balanced", max_iter=2000,
                        random_state=42)
lr.fit(X_tr_s, y_tr)
prob_lr = lr.predict_proba(X_te_s)[:, 1]
pred_lr = (prob_lr >= 0.5).astype(int)

acc_lr = accuracy_score(y_te, pred_lr)
f1_lr  = f1_score(y_te, pred_lr)
auc_lr = roc_auc_score(y_te, prob_lr)
ap_lr  = average_precision_score(y_te, prob_lr)
print(f"LR  holdout: acc={acc_lr:.3f}  f1={f1_lr:.3f}  auc={auc_lr:.3f}  pr_auc={ap_lr:.3f}")

# 5-fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(lr, StandardScaler().fit_transform(X), y,
                         cv=cv, scoring="roc_auc")
cv_f1  = cross_val_score(lr, StandardScaler().fit_transform(X), y,
                         cv=cv, scoring="f1")
print(f"LR  CV: auc={cv_auc.mean():.3f}±{cv_auc.std():.3f}  "
      f"f1={cv_f1.mean():.3f}±{cv_f1.std():.3f}")

# Temporal split (oldest 75% train, newest 25% test)
n = len(df); cut = int(n*0.75)
X_tr_tm, X_te_tm = X.iloc[:cut], X.iloc[cut:]
y_tr_tm, y_te_tm = y[:cut], y[cut:]
sc_tm = StandardScaler().fit(X_tr_tm)
lr_tm = LogisticRegression(penalty="l2", C=1.0, solver="liblinear",
                           class_weight="balanced", max_iter=2000,
                           random_state=42)
lr_tm.fit(sc_tm.transform(X_tr_tm), y_tr_tm)
prob_tm = lr_tm.predict_proba(sc_tm.transform(X_te_tm))[:, 1]
pred_tm = (prob_tm >= 0.5).astype(int)
auc_tm = roc_auc_score(y_te_tm, prob_tm)
f1_tm  = f1_score(y_te_tm, pred_tm)
acc_tm = accuracy_score(y_te_tm, pred_tm)
print(f"LR  Temporal: acc={acc_tm:.3f}  f1={f1_tm:.3f}  auc={auc_tm:.3f}")

# ---------- 4. fit Random Forest ----------
rf = RandomForestClassifier(n_estimators=400, max_depth=None,
                            min_samples_leaf=4, class_weight="balanced",
                            n_jobs=-1, random_state=42)
rf.fit(X_tr, y_tr)
prob_rf = rf.predict_proba(X_te)[:, 1]
pred_rf = (prob_rf >= 0.5).astype(int)
acc_rf = accuracy_score(y_te, pred_rf)
f1_rf  = f1_score(y_te, pred_rf)
auc_rf = roc_auc_score(y_te, prob_rf)
ap_rf  = average_precision_score(y_te, prob_rf)
print(f"RF  holdout: acc={acc_rf:.3f}  f1={f1_rf:.3f}  auc={auc_rf:.3f}  pr_auc={ap_rf:.3f}")

cv_auc_rf = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc")
print(f"RF  CV auc: {cv_auc_rf.mean():.3f}±{cv_auc_rf.std():.3f}")

# ---------- 5. metrics summary ----------
metrics = pd.DataFrame([
    ["Logistic Regression", "75/25 holdout", acc_lr, f1_lr, auc_lr, ap_lr],
    ["Logistic Regression", "5-fold CV (mean±sd)",
        np.nan, cv_f1.mean(),  cv_auc.mean(),  np.nan],
    ["Logistic Regression", "Temporal split", acc_tm, f1_tm, auc_tm, np.nan],
    ["Random Forest",       "75/25 holdout", acc_rf, f1_rf, auc_rf, ap_rf],
    ["Random Forest",       "5-fold CV (mean)",
        np.nan, np.nan, cv_auc_rf.mean(), np.nan],
], columns=["model", "protocol", "accuracy", "f1", "roc_auc", "pr_auc"])
metrics.to_csv(os.path.join(OUT, "task4_metrics.csv"), index=False)
print(metrics.round(3))

# ---------- 6. coefficients ----------
coef = pd.DataFrame({
    "feature":     X.columns,
    "coefficient": lr.coef_[0],
})
coef["odds_ratio"]    = np.exp(coef["coefficient"])
coef["abs_coef"]      = coef["coefficient"].abs()
coef["direction"]     = np.where(coef["coefficient"] > 0,
                                 "Increase recommendation",
                                 "Decrease recommendation")
coef = coef.sort_values("abs_coef", ascending=False).reset_index(drop=True)
coef.to_csv(os.path.join(OUT, "task4_lr_coefficients.csv"), index=False)
print(coef.head(15))

# ---------- 7. permutation importance for both models ----------
perm_lr = permutation_importance(lr, X_te_s, y_te, n_repeats=15,
                                 random_state=42, scoring="roc_auc")
perm_rf = permutation_importance(rf, X_te,   y_te, n_repeats=15,
                                 random_state=42, scoring="roc_auc")
perm = pd.DataFrame({
    "feature": X.columns,
    "lr_perm_auc_drop": perm_lr.importances_mean,
    "rf_perm_auc_drop": perm_rf.importances_mean,
})
perm["rf_gini_importance"] = rf.feature_importances_
perm = perm.sort_values("rf_perm_auc_drop", ascending=False).reset_index(drop=True)
perm.to_csv(os.path.join(OUT, "task4_perm_importance.csv"), index=False)
print(perm.head(15))

# ---------- 8. SHAP values for RF ----------
expl = shap.TreeExplainer(rf)
shap_values_full = expl.shap_values(X_te)
# shap-> for binary: list[2] of (n,p) OR (n,p,2). Handle both.
if isinstance(shap_values_full, list):
    shap_pos = shap_values_full[1]
elif shap_values_full.ndim == 3:
    shap_pos = shap_values_full[..., 1]
else:
    shap_pos = shap_values_full
mean_abs_shap = np.abs(shap_pos).mean(axis=0)
shap_df = pd.DataFrame({"feature": X.columns,
                        "mean_abs_shap": mean_abs_shap}
                      ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
shap_df.to_csv(os.path.join(OUT, "task4_shap_importance.csv"), index=False)
print(shap_df.head(15))

# ---------- 9. brand-level LR (Drunk Elephant) ----------
mask_de = (df["brand_name"] == "Drunk Elephant")
X_de = X.loc[mask_de].drop(columns=[c for c in X.columns if c.startswith("brand_")])
y_de = y[mask_de.values]
sc_de = StandardScaler().fit(X_de)
lr_de = LogisticRegression(penalty="l2", C=1.0, solver="liblinear",
                           class_weight="balanced", max_iter=2000,
                           random_state=42).fit(sc_de.transform(X_de), y_de)
coef_de = pd.DataFrame({
    "feature": X_de.columns,
    "coefficient": lr_de.coef_[0],
})
coef_de["odds_ratio"] = np.exp(coef_de["coefficient"])
coef_de["abs"]        = coef_de["coefficient"].abs()
coef_de = coef_de.sort_values("abs", ascending=False).reset_index(drop=True)
coef_de.to_csv(os.path.join(OUT, "task4_lr_coefficients_drunkelephant.csv"), index=False)

# ---------- 10. by-skintype LR (driver heterogeneity) ----------
seg_results = []
for st in ["Combination", "Dry", "Oily", "Normal"]:
    m = (df["skin_type"] == st)
    if m.sum() < 200:
        continue
    Xs = X.loc[m].drop(columns=[c for c in X.columns if c.startswith("skin_")])
    ys = y[m.values]
    sc_s = StandardScaler().fit(Xs)
    lr_s = LogisticRegression(penalty="l2", C=1.0, solver="liblinear",
                              class_weight="balanced", max_iter=2000,
                              random_state=42).fit(sc_s.transform(Xs), ys)
    df_s = pd.DataFrame({
        "skin_type": st,
        "feature":   Xs.columns,
        "coefficient": lr_s.coef_[0],
    })
    seg_results.append(df_s)
seg_df = pd.concat(seg_results, ignore_index=True)
seg_df.to_csv(os.path.join(OUT, "task4_segment_coefficients.csv"), index=False)

# ---------- 11. consistency table ----------
ranked_lr  = coef.copy().assign(lr_rank=lambda d: np.arange(1, len(d)+1))
ranked_rf  = perm.sort_values("rf_perm_auc_drop", ascending=False)\
                  .assign(rf_rank=lambda d: np.arange(1, len(d)+1))
ranked_shap= shap_df.assign(shap_rank=lambda d: np.arange(1, len(d)+1))
cons = ranked_lr[["feature","abs_coef","lr_rank","direction"]]\
        .merge(ranked_rf[["feature","rf_perm_auc_drop","rf_rank"]], on="feature")\
        .merge(ranked_shap[["feature","mean_abs_shap","shap_rank"]], on="feature")
cons["max_rank_gap"] = cons[["lr_rank","rf_rank","shap_rank"]].max(axis=1) \
                      - cons[["lr_rank","rf_rank","shap_rank"]].min(axis=1)
cons["agreement"] = np.where(cons["max_rank_gap"] <= 2, "Consistent",
                       np.where(cons["max_rank_gap"] <= 5, "Slight diff", "Diverging"))
cons = cons.sort_values("lr_rank")
cons.to_csv(os.path.join(OUT, "task4_consistency.csv"), index=False)

# =================================================================
#                      FIGURE GENERATION
# =================================================================

# ----- Fig 1: Feature architecture diagram -----
group_colors = {
    "Text — sentiment & style": "#2A9D8F",
    "Text — aspect signals":    "#1F77B4",
    "Text — NMF theme":         "#7E57C2",
    "Structured — brand":       "#E76F51",
    "Structured — skin type":   "#F4A261",
    "Structured — price":       "#D62728",
    "Control":                  "#999999",
}
fig, ax = plt.subplots(figsize=(11, 6.2))
groups_order = ["Text — sentiment & style", "Text — aspect signals",
                "Text — NMF theme",
                "Structured — brand", "Structured — skin type",
                "Structured — price", "Control"]
y_pos = 0
for g in groups_order:
    feats = [f for f, gg in GROUPS.items() if gg == g]
    if not feats:
        continue
    ax.barh(y_pos, len(feats), color=group_colors[g], edgecolor="white",
            height=0.7)
    ax.text(0.15, y_pos, f"{g}  ({len(feats)})",
            va="center", ha="left", color="white", fontsize=11,
            fontweight="bold")
    ax.text(len(feats)+0.15, y_pos, ", ".join(feats),
            va="center", ha="left", fontsize=9, color="#333")
    y_pos += 1
ax.set_xlim(0, 22)
ax.set_yticks([])
ax.set_xlabel("Number of features in the group")
ax.set_title(f"Figure 1 · Feature Architecture  ({X.shape[1]} features, "
             "5 signal types)")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig01_feature_architecture.png"))
plt.close()

# ----- Fig 2: KPI distribution and class balance -----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
counts = pd.Series(y).value_counts().sort_index()
bars = ax.bar(["Not Recommended (0)", "Recommended (1)"],
              counts.values, color=["#E76F51", "#2A9D8F"])
for b, c in zip(bars, counts.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+30,
            f"{c}\n({c/len(y)*100:.1f}%)",
            ha="center", fontsize=10)
ax.set_title("KPI distribution (is_recommended)")
ax.set_ylabel("Reviews")
ax.set_ylim(0, max(counts.values)*1.18)
ax.spines[['top','right']].set_visible(False)

ax = axes[1]
br = df.groupby("brand_name")["is_recommended"].mean().sort_values()
colors = ["#E76F51" if i==0 else "#F4A261" if i==1 else "#2A9D8F"
          for i in range(len(br))]
bars = ax.barh(br.index, br.values*100, color=colors)
for b, v in zip(bars, br.values):
    ax.text(v*100+0.3, b.get_y()+b.get_height()/2,
            f"{v*100:.1f}%", va="center", fontsize=10)
ax.set_xlim(70, 90)
ax.set_xlabel("Recommendation rate (%)")
ax.set_title("Recommendation rate by brand")
ax.spines[['top','right']].set_visible(False)
plt.suptitle("Figure 2 · KPI distribution and brand baseline",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig02_kpi_distribution.png"))
plt.close()

# ----- Fig 3: model performance side-by-side -----
fig, ax = plt.subplots(figsize=(10, 4.6))
plot_df = metrics.dropna(subset=["roc_auc"]).copy()
plot_df["label"] = plot_df["model"]+" — "+plot_df["protocol"]
metric_cols = ["accuracy","f1","roc_auc"]
metric_labels = ["Accuracy","F1","ROC-AUC"]
xs = np.arange(len(plot_df))
w = 0.27
for i, (m, lbl) in enumerate(zip(metric_cols, metric_labels)):
    vals = plot_df[m].fillna(np.nan).values
    bars = ax.bar(xs + (i-1)*w, vals, w, label=lbl,
                  color=["#1F77B4","#2A9D8F","#E76F51"][i])
    for b, v in zip(bars, vals):
        if np.isnan(v): continue
        ax.text(b.get_x()+b.get_width()/2, v+0.01,
                f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(xs)
ax.set_xticklabels(plot_df["label"], rotation=18, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Figure 3 · Model performance across validation protocols")
ax.legend(loc="lower right")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig03_model_performance.png"))
plt.close()

# ----- Fig 4: ROC + PR curves for LR vs RF -----
fpr_lr, tpr_lr, _ = roc_curve(y_te, prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_te, prob_rf)
prc_lr, rec_lr, _ = precision_recall_curve(y_te, prob_lr)
prc_rf, rec_rf, _ = precision_recall_curve(y_te, prob_rf)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
ax.plot(fpr_lr, tpr_lr, color="#1F77B4", lw=2,
        label=f"Logistic Regression (AUC={auc_lr:.3f})")
ax.plot(fpr_rf, tpr_rf, color="#E76F51", lw=2,
        label=f"Random Forest (AUC={auc_rf:.3f})")
ax.plot([0,1],[0,1], "--", color="grey", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curve")
ax.legend(loc="lower right")
ax.spines[['top','right']].set_visible(False)
ax = axes[1]
ax.plot(rec_lr, prc_lr, color="#1F77B4", lw=2,
        label=f"Logistic Regression (PR-AUC={ap_lr:.3f})")
ax.plot(rec_rf, prc_rf, color="#E76F51", lw=2,
        label=f"Random Forest (PR-AUC={ap_rf:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision–Recall curve")
ax.legend(loc="lower left")
ax.spines[['top','right']].set_visible(False)
plt.suptitle("Figure 4 · Discriminative performance: LR vs Random Forest",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig04_roc_pr.png"))
plt.close()

# ----- Fig 5: LR coefficient plot, top 12 by abs -----
top = coef.head(12).iloc[::-1]
colors = ["#2A9D8F" if v>0 else "#E76F51" for v in top["coefficient"]]
fig, ax = plt.subplots(figsize=(10, 5.8))
bars = ax.barh(top["feature"], top["coefficient"], color=colors)
for b, v, orr in zip(bars, top["coefficient"], top["odds_ratio"]):
    x = v + (0.04 if v>=0 else -0.04)
    ha = "left" if v>=0 else "right"
    ax.text(x, b.get_y()+b.get_height()/2,
            f"β={v:+.2f}  OR={orr:.2f}",
            va="center", ha=ha, fontsize=9)
ax.axvline(0, color="black", lw=0.7)
ax.set_xlabel("Standardised logistic-regression coefficient")
ax.set_title("Figure 5 · Top 12 LR drivers of recommendation (signed effects)")
xmin, xmax = top["coefficient"].min(), top["coefficient"].max()
pad = (xmax - xmin)*0.55
ax.set_xlim(xmin - pad, xmax + pad)
legend_elements = [Patch(facecolor="#2A9D8F", label="Increase recommendation"),
                   Patch(facecolor="#E76F51", label="Decrease recommendation")]
ax.legend(handles=legend_elements, loc="lower right")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig05_lr_coefficients.png"))
plt.close()

# ----- Fig 6: importance comparison (LR perm, RF perm, SHAP) -----
top_features = perm.sort_values("rf_perm_auc_drop", ascending=False)\
                   .head(12)["feature"].tolist()
df_imp = (perm.set_index("feature").loc[top_features][["lr_perm_auc_drop","rf_perm_auc_drop"]]
            .join(shap_df.set_index("feature")[["mean_abs_shap"]]).reset_index())
df_imp["mean_abs_shap_norm"] = df_imp["mean_abs_shap"] / df_imp["mean_abs_shap"].max() \
                                * df_imp["rf_perm_auc_drop"].max()
fig, ax = plt.subplots(figsize=(10.2, 5.8))
xs = np.arange(len(df_imp))
w = 0.27
ax.bar(xs-w, df_imp["lr_perm_auc_drop"], w, label="LR · permutation ΔAUC",
       color="#1F77B4")
ax.bar(xs,   df_imp["rf_perm_auc_drop"], w, label="RF · permutation ΔAUC",
       color="#E76F51")
ax.bar(xs+w, df_imp["mean_abs_shap_norm"], w,
       label="RF · |SHAP| (rescaled)", color="#7E57C2")
ax.set_xticks(xs)
ax.set_xticklabels(df_imp["feature"], rotation=35, ha="right")
ax.set_ylabel("Importance (ΔAUC when shuffled)")
ax.set_title("Figure 6 · Feature importance — LR perm vs RF perm vs SHAP")
ax.legend(loc="upper right")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig06_importance_comparison.png"))
plt.close()

# ----- Fig 7: SHAP beeswarm-style summary (RF) -----
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_pos, X_te, max_display=12, show=False,
                  plot_size=(10,6))
plt.title("Figure 7 · SHAP summary plot (Random Forest, positive class)",
          fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig07_shap_summary.png"), dpi=180,
            bbox_inches="tight")
plt.close()

# ----- Fig 8: Recommendation rate by skin type and brand (heatmap) -----
heat = (df.groupby(["skin_type","brand_name"])["is_recommended"].mean()*100).unstack()
heat = heat.loc[["Combination","Dry","Normal","Oily","Unknown"]]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
sns.heatmap(heat, annot=True, fmt=".1f", cmap="RdYlGn",
            vmin=70, vmax=92, cbar_kws={"label":"Recommendation rate (%)"},
            linewidths=0.5, ax=ax)
ax.set_title("Figure 8 · Recommendation rate (%) by skin type × brand")
ax.set_xlabel(""); ax.set_ylabel("")
plt.savefig(os.path.join(FIG, "fig08_skin_brand_heatmap.png"))
plt.close()

# ----- Fig 9: Driver heterogeneity by skin type -----
key_feats = ["sentiment_score","price_log","asp_hydration","asp_value",
             "asp_texture","asp_irritation","asp_breakouts","asp_efficacy"]
seg_pivot = (seg_df[seg_df["feature"].isin(key_feats)]
             .pivot(index="feature", columns="skin_type", values="coefficient")
             .loc[key_feats])
fig, ax = plt.subplots(figsize=(8.2, 5))
sns.heatmap(seg_pivot, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1.2, vmax=1.5, linewidths=0.5,
            cbar_kws={"label":"LR coefficient (signed)"}, ax=ax)
ax.set_title("Figure 9 · Driver heterogeneity by skin type "
             "(brand-controlled LR)")
ax.set_xlabel(""); ax.set_ylabel("")
plt.savefig(os.path.join(FIG, "fig09_driver_by_skin.png"))
plt.close()

# ----- Fig 10: Price vs recommendation rate (per product) -----
prod = (df.groupby(["brand_name","product_id"])
          .agg(rec_rate=("is_recommended","mean"),
               n=("is_recommended","size"),
               price=("price_usd","mean"))
          .reset_index())
fig, ax = plt.subplots(figsize=(9.6, 5.2))
brand_palette = {"Drunk Elephant":"#E76F51",
                 "Tatcha":"#7E57C2",
                 "The Ordinary":"#2A9D8F"}
for b, sub in prod.groupby("brand_name"):
    ax.scatter(sub["price"], sub["rec_rate"]*100,
               s=sub["n"]/2, color=brand_palette[b],
               alpha=0.65, edgecolor="white", linewidth=1, label=b)
# overall trend
import numpy.polynomial.polynomial as poly
ok = prod["price"].notna()
b1, b0 = np.polyfit(np.log1p(prod.loc[ok,"price"]),
                    prod.loc[ok,"rec_rate"]*100, 1)
xs = np.linspace(prod["price"].min(), prod["price"].max(), 100)
ax.plot(xs, b1*np.log1p(xs)+b0, "--", color="#444",
        label=f"log-linear fit (slope={b1:.1f})")
ax.set_xlabel("Average product price (USD, log scale)")
ax.set_xscale("log")
ax.set_ylabel("Recommendation rate (%)")
ax.set_title("Figure 10 · Higher-priced products earn lower recommendation "
             "rates — bubble = review volume")
ax.legend(loc="lower left")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig10_price_vs_recommendation.png"))
plt.close()

# ----- Fig 11: Consistency dot plot LR vs RF vs SHAP ranking -----
consist_top = cons.head(12).copy()
fig, ax = plt.subplots(figsize=(9, 5.8))
ys = np.arange(len(consist_top))[::-1]
ax.scatter(consist_top["lr_rank"],   ys, color="#1F77B4", s=90, label="LR rank")
ax.scatter(consist_top["rf_rank"],   ys, color="#E76F51", s=90, label="RF perm rank")
ax.scatter(consist_top["shap_rank"], ys, color="#7E57C2", s=90, label="SHAP rank")
for i, row in consist_top.reset_index(drop=True).iterrows():
    yy = ys[i]
    ax.plot([row["lr_rank"], row["rf_rank"], row["shap_rank"]],
            [yy,yy,yy], color="grey", alpha=0.5, lw=1.2)
ax.set_yticks(ys)
ax.set_yticklabels(consist_top["feature"])
ax.set_xlabel("Importance rank (1 = most important)")
ax.invert_xaxis()
ax.set_title("Figure 11 · Cross-method ranking consistency "
             "(LR coef vs RF perm vs SHAP)")
ax.legend(loc="lower right")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig11_rank_consistency.png"))
plt.close()

# ----- Fig 12: Action priority matrix -----
actions = pd.DataFrame([
    ["Sentiment-recovery system",       0.95, 0.55, "Quick win"],
    ["Value-for-money messaging",       0.75, 0.85, "Do first"],
    ["Hydration / barrier reformulation", 0.55, 0.30, "Plan"],
    ["Texture-led creative refresh",    0.50, 0.85, "Quick win"],
    ["Oily-skin acquisition campaign",  0.45, 0.80, "Quick win"],
    ["Anti-irritation Dry-skin SKU",    0.40, 0.25, "Plan"],
    ["Packaging redesign",              0.20, 0.45, "Watch"],
    ["Repurchase loyalty programme",    0.30, 0.65, "Watch"],
], columns=["action","impact","feasibility","quadrant"])
quad_colors = {"Do first":"#E76F51","Quick win":"#2A9D8F",
               "Plan":"#1F77B4","Watch":"#999"}
fig, ax = plt.subplots(figsize=(9, 6))
for q, sub in actions.groupby("quadrant"):
    ax.scatter(sub["feasibility"], sub["impact"],
               s=320, color=quad_colors[q], alpha=0.85,
               edgecolor="white", linewidth=1.5, label=q)
for _, r in actions.iterrows():
    ax.annotate(r["action"], (r["feasibility"], r["impact"]),
                xytext=(8, 6), textcoords="offset points", fontsize=9)
ax.axhline(0.5, color="grey", lw=0.8, ls="--")
ax.axvline(0.5, color="grey", lw=0.8, ls="--")
ax.text(0.02, 0.97, "PLAN\n(high impact, harder)", color="#1F77B4",
        fontsize=10, fontweight="bold", va="top")
ax.text(0.78, 0.97, "DO FIRST\n(high impact, feasible)", color="#E76F51",
        fontsize=10, fontweight="bold", va="top")
ax.text(0.78, 0.05, "QUICK WIN\n(easy, modest impact)", color="#2A9D8F",
        fontsize=10, fontweight="bold")
ax.text(0.02, 0.05, "WATCH\n(low priority)", color="#666",
        fontsize=10, fontweight="bold")
ax.set_xlabel("Feasibility →")
ax.set_ylabel("Driver-evidenced impact →")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.set_title("Figure 12 · Action Priority Matrix (impact from Task 4 model, "
             "feasibility judged with client)")
ax.legend(loc="lower left", title="Quadrant")
ax.spines[['top','right']].set_visible(False)
plt.savefig(os.path.join(FIG, "fig12_action_priority.png"))
plt.close()

# ----- Save key numbers used in the report ----------
key = {
    "n_reviews": int(len(df)),
    "n_features": int(X.shape[1]),
    "pos_rate": float(round(y.mean(), 4)),
    "lr_holdout": {"acc":round(acc_lr,4),"f1":round(f1_lr,4),
                   "auc":round(auc_lr,4),"pr_auc":round(ap_lr,4)},
    "lr_cv":     {"auc_mean":round(cv_auc.mean(),4),
                  "auc_sd":round(cv_auc.std(),4),
                  "f1_mean":round(cv_f1.mean(),4),
                  "f1_sd":round(cv_f1.std(),4)},
    "lr_temporal":{"acc":round(acc_tm,4),"f1":round(f1_tm,4),
                   "auc":round(auc_tm,4)},
    "rf_holdout": {"acc":round(acc_rf,4),"f1":round(f1_rf,4),
                   "auc":round(auc_rf,4),"pr_auc":round(ap_rf,4)},
    "rf_cv_auc": {"mean":round(cv_auc_rf.mean(),4),
                  "sd":round(cv_auc_rf.std(),4)},
    "theme_label_map": theme_label_map,
}
with open(os.path.join(OUT, "task4_key_numbers.json"), "w") as f:
    json.dump(key, f, indent=2)
print(json.dumps(key, indent=2))
print("DONE")
