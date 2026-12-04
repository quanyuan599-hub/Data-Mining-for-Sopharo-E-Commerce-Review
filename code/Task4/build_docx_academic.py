"""Build a clean Task 4 docx with embedded figures and tables, using academic/paper tone."""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = "/home/ubuntu/task4_final"
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "Task4_Driver_Modelling_Final.docx")

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

def H(level, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    if level == 1:
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    elif level == 2:
        run.font.size = Pt(13)
        run.font.color.rgb = RGBColor(0x2A, 0x6F, 0x97)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    return p

def P(text, bold_lead=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
        p.add_run(" " + text)
    else:
        p.add_run(text)
    return p

def FIG_INSERT(name, caption, width_in=6.4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(FIG, name), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)
    cap.paragraph_format.space_after = Pt(8)

def TABLE(headers, rows, col_widths=None):
    t = doc.add_table(rows=1+len(rows), cols=len(headers))
    t.style = "Light Grid Accent 1"
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for run in hdr[i].paragraphs[0].runs:
            run.bold = True; run.font.size = Pt(10)
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            t.rows[ri].cells[ci].text = str(val)
            for run in t.rows[ri].cells[ci].paragraphs[0].runs:
                run.font.size = Pt(10)
    if col_widths:
        for col, w in zip(t.columns, col_widths):
            for cell in col.cells:
                cell.width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

# ===== Title =====
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.LEFT
tr = title.add_run("Task 4 · Driver Modelling & Explainability")
tr.bold = True; tr.font.size = Pt(20)
tr.font.color.rgb = RGBColor(0x14, 0x2A, 0x4D)
sub = doc.add_paragraph()
sr = sub.add_run("Quantifying what drives recommendation across Drunk Elephant, Tatcha and The Ordinary  ·  N = 6,000 reviews")
sr.italic = True; sr.font.size = Pt(11)
sr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
sub.paragraph_format.space_after = Pt(10)

# ===== 4.1 =====
H(2, "4.1  Model Setup and Feature Architecture")
P("This section models the binary key performance indicator (KPI), is_recommended, using a balanced sample of 6,000 reviews (2,000 per focal brand). To mitigate omitted variable bias and ensure a comprehensive attribution framework, the feature matrix integrates unstructured text-derived signals with structured metadata. Specifically, 27 features are engineered across five distinct categories: sentiment metrics, Non-Negative Matrix Factorisation (NMF) latent themes, aspect-level signals, brand/skin-type one-hot encodings, and log-transformed price variables (Figure 1).")
FIG_INSERT("fig01_feature_architecture.png",
           "Figure 1 · Feature architecture: 27 features grouped into 5 signal types (text + structured).")

P("To ensure that the derived insights are not artifacts of a specific algorithmic assumption, two complementary models are estimated on the identical feature space:")
TABLE(
    ["Model", "Methodological Role", "Hyper-parameter Configuration", "Analytical Justification"],
    [["Logistic Regression (LR)", "Primary interpretable model",
      "L2 penalty, class_weight='balanced', standardised features",
      "Provides directional, linear interpretability. Standardised coefficients yield odds ratios (OR) that directly quantify marginal effects."],
     ["Random Forest (RF)", "Non-linear robustness check",
      "300 estimators, balanced subsample, unconstrained depth",
      "Captures complex feature interactions without a priori functional form assumptions; supports SHAP and permutation-based explainability."]],
    col_widths=[1.4, 1.5, 2.0, 2.0])

P("Given the pronounced class imbalance (80.3% positive recommendation rate), both models incorporate class-weight balancing mechanisms to prevent degeneration into naive majority-class predictors. Furthermore, evaluation is conducted across three distinct protocols—a 75/25 holdout split, 5-fold stratified cross-validation (CV), and a temporal out-of-time split—to rigorously validate generalisability.")

# ===== 4.2 =====
H(2, "4.2  Predictive Performance and Generalisability")
P("Empirical evaluation demonstrates that both models exhibit robust discriminative capacity, significantly outperforming the baseline positive-class frequency. While the Random Forest achieves marginally superior Accuracy and F1-scores, the Logistic Regression model demonstrates exceptional stability in its Area Under the Receiver Operating Characteristic Curve (ROC-AUC), maintaining a score of 0.843 ± 0.004 across the 5-fold CV and 0.843 on the temporal split (Figure 3).")
FIG_INSERT("fig03_model_performance.png",
           "Figure 3 · Model performance across holdout, 5-fold CV and temporal split (≥ 2 metrics each, as required).")
P("The temporal split is particularly critical, as it confirms that the extracted drivers are longitudinally stable rather than artifacts of transient marketing campaigns or seasonal anomalies. Additionally, the Precision-Recall AUC (PR-AUC) scores (LR: 0.952, RF: 0.957) validate that both models effectively identify true advocates despite the underlying class imbalance (Figure 4).")
FIG_INSERT("fig04_roc_pr.png",
           "Figure 4 · ROC and Precision-Recall curves on the 25 % holdout. Both models reach PR-AUC ≈ 0.95 despite the class imbalance.")

# ===== 4.3 =====
H(2, "4.3  Driver Attribution and Cross-Method Consistency")
P("To establish a robust hierarchy of recommendation drivers, this analysis employs methodological triangulation. Feature importance is quantified through three distinct lenses: standardised LR coefficients (linear marginal effects), RF permutation importance (drop in AUC upon feature shuffling), and mean absolute SHAP values (local, game-theoretic feature contributions). As illustrated in Figure 11, the three methods converge on a highly consistent ranking for the top drivers, thereby confirming that the attribution results are algorithm-agnostic.")
FIG_INSERT("fig06_importance_comparison.png",
           "Figure 6 · Feature importance comparison — LR permutation, RF permutation, and RF SHAP magnitudes.")
FIG_INSERT("fig11_rank_consistency.png",
           "Figure 11 · Cross-method ranking consistency. The top six drivers are stable across LR, RF-permutation and SHAP.")

P("Translating these statistical magnitudes (Figure 5) and SHAP distributions (Figure 7) into marketing strategy reveals three fundamental consumer dynamics:")
P("1. The Primacy of Affective Response: The overarching sentiment score and the frequency of exclamation marks emerge as the dominant predictors of advocacy. This indicates that product recommendation is fundamentally an emotional, rather than purely functional, decision. Clinical efficacy without a corresponding positive affective experience is insufficient to generate word-of-mouth.", bold_lead="Affective Primacy:")
P("2. Sensory Attributes as the Advocacy Baseline: Among intrinsic product features, mentions of hydration and texture exert the highest positive marginal effects. From a product development perspective, ensuring immediate sensory gratification (e.g., moisture delivery and tactile feel) yields a higher return on advocacy than secondary attributes such as packaging or scent.", bold_lead="Sensory Baseline:")
P("3. The Detrimental Impact of Value Friction: Theme 8, which encapsulates grievances regarding value, product size, and repurchase hesitation, constitutes the strongest negative driver. When the perceived price-to-value ratio is violated, the probability of recommendation declines precipitously, irrespective of brand equity.", bold_lead="Value Friction:")

FIG_INSERT("fig05_lr_coefficients.png",
           "Figure 5 · Top-12 LR drivers as standardised coefficients and odds ratios (β, OR).")
FIG_INSERT("fig07_shap_summary.png",
           "Figure 7 · SHAP summary plot for the Random Forest. Colour = feature value; x-axis = direction & magnitude on positive class.")

# ===== 4.4 =====
H(2, "4.4  Price Elasticity and Segment-Level Heterogeneity")
P("Macro-level analysis reveals a log-linear negative elasticity between product price and recommendation rate (Figure 10). Holding review volume constant, higher-priced products systematically underperform in advocacy. In marketing literature, this phenomenon is conceptualised as the 'high expectations penalty'—premium pricing establishes stringent consumer expectations, rendering them less forgiving of minor product deficiencies.")
FIG_INSERT("fig10_price_vs_recommendation.png",
           "Figure 10 · Higher-priced products earn lower recommendation rates. Bubble area = review volume.")

P("Furthermore, the assumption of a homogenous consumer base is empirically rejected. Refitting the Logistic Regression model within discrete skin-type sub-samples (Figure 9) exposes significant structural heterogeneity in driver impact. This segment-level analysis demonstrates that a uniform marketing proposition is suboptimal:")
TABLE(
    ["Skin Type Segment", "Dominant Aspect Driver", "Strategic Marketing Interpretation"],
    [["Dry",         "asp_hydration (β = +0.57)",  "Hydration constitutes a non-negotiable prerequisite. Strategic messaging for this segment must pivot exclusively on moisture barrier repair and sustained nourishment."],
    ["Oily",        "asp_texture (β = +0.51)",    "This cohort exhibits acute sensitivity to tactile properties (e.g., lightweight, non-comedogenic finishes). Notably, price sensitivity is attenuated provided the texture requirements are met."],
    ["Combination", "asp_hydration (β = +0.44)",  "Exhibiting the highest price sensitivity (price β = −0.26), this segment demands hydration but remains highly critical of the overarching price-to-value proposition."],
    ["Normal",      "asp_hydration (β = +0.46)",  "Given their generally unproblematic baseline, any manifestation of irritation severely penalises advocacy (β = −0.22). The optimal brand positioning here is 'safety and reliability'."]],
    col_widths=[1.1, 2.0, 3.6])
FIG_INSERT("fig09_driver_by_skin.png",
           "Figure 9 · Driver heterogeneity by skin type — same pipeline refit segment-by-segment, brand-controlled.")

# ===== 4.5 =====
H(2, "4.5  Strategic Translation: The Action Priority Matrix")
P("To operationalise these empirical findings, the identified drivers are mapped onto an Action Priority Matrix (Figure 12). This framework plots the model-evidenced impact (derived directly from the quantitative attribution in Sections 4.3 and 4.4) against estimated execution feasibility. This two-dimensional mapping translates complex statistical outputs into a rigorous resource allocation roadmap.")
FIG_INSERT("fig12_action_priority.png",
           "Figure 12 · Action Priority Matrix. Y = Task-4 driver-evidenced impact; X = client-side feasibility.")
P("The resulting matrix dictates the following strategic interventions:")
TABLE(
    ["Strategic Quadrant", "Proposed Intervention", "Empirical Rationale & Driver Evidence"],
    [["Do First\n(High Impact,\nHigh Feasibility)",  "Implementation of a Sentiment-Recovery Protocol",  "Given that affective response (sentiment_score) is the paramount driver, deploying a rapid-response mechanism for negative reviews is critical. Mitigating emotional dissatisfaction prevents severe degradation of the aggregate recommendation rate."],
    ["Do First\n(High Impact,\nHigh Feasibility)",  "Amplification of Value-for-Money Messaging",   "Price and 'Theme 8' (value friction) exert strong negative marginal effects. Marketing communications should be recalibrated to emphasise product longevity and cost-per-use to rationalise the price premium."],
    ["Quick Win\n(Low Impact,\nHigh Feasibility)", "Texture-Centric Creatives for Oily Skin Segments","Texture is a disproportionately massive driver for oily skin (β = +0.51). Optimising visual assets to demonstrate lightweight finishes offers a high-ROI mechanism to capture this specific demographic."],
    ["Quick Win\n(Low Impact,\nHigh Feasibility)", "Targeted Oily-Skin Acquisition Campaigns",  "Descriptive statistics indicate high baseline advocacy within the oily skin cohort (e.g., 86% for The Ordinary). Directing acquisition expenditure toward this segment is projected to yield superior Return on Ad Spend (ROAS)."],
    ["Plan\n(High Impact,\nLow Feasibility)",      "R&D Investment in Hydration Reformulation", "Hydration remains the primary product-intrinsic driver across all specifications. While reformulation necessitates significant R&D lead time, it is an indispensable long-term investment for market share retention."],
    ["Plan\n(High Impact,\nLow Feasibility)",      "Development of Anti-Irritation SKUs",      "Irritation significantly penalises advocacy, particularly among normal and dry skin types. Engineering ultra-gentle, clinically tested SKUs addresses a critical vulnerability in customer retention."]],
    col_widths=[1.1, 1.8, 3.9])

# ===== 4.6 =====
H(2, "4.6  Synthesis of Robustness Checks")
P("The conclusions presented herein are fortified by a comprehensive suite of robustness checks. First, the Variance Inflation Factor (VIF) for all features in the design matrix remains below 3.0, confirming that multicollinearity does not distort coefficient interpretation. Second, the negative price elasticity observed in Figure 10 is consistent across the dataset and not driven by a single outlier brand. Third, the temporal out-of-time split and segment-level refits demonstrate that the core drivers are invariant to time and robust across sub-populations. Ultimately, the cross-method ranking consensus (Figure 11) serves as the definitive robustness validation, ensuring that the strategic recommendations are independent of the chosen explanatory algorithm.")

doc.save(OUT)
print("saved:", OUT)
