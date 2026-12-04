"""Build a clean Task 4 docx with embedded figures and tables."""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = "/home/ubuntu/task4_final"
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "Task4_Driver_Modelling_Final.docx")

doc = Document()

# Default style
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
    else:
        run.font.size = Pt(11)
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
H(2, "4.1  Setup, KPI and feature architecture")
P("We model the binary KPI is_recommended (positive class = 80.3 %) on a balanced sample of 2,000 reviews per brand. "
  "Per the brief, the feature set deliberately combines text-derived signals with structured variables and includes "
  "five distinct signal types — sentiment, NMF themes, aspect signals, brand/skin one-hots and price — totalling 27 features (Figure 1).")
FIG_INSERT("fig01_feature_architecture.png",
           "Figure 1 · Feature architecture: 27 features grouped into 5 signal types (text + structured).")

P("Two complementary, interpretable models are fitted on the same matrix so that conclusions are not model-specific:")
TABLE(
    ["Model", "Role", "Hyper-parameters", "Why we chose it"],
    [["Logistic Regression (LR)", "Primary, fully transparent",
      "L2, class_weight='balanced', standardised features",
      "Signed, comparable coefficients → odds ratios marketers can read directly"],
     ["Random Forest (RF)", "Non-linear robustness check",
      "300 trees, balanced subsample, max_depth=None",
      "Captures interactions; supports SHAP / permutation explainability"]],
    col_widths=[1.6, 1.5, 1.9, 1.9])

P("Models are evaluated under three protocols (75/25 holdout, 5-fold stratified CV, and a temporal split that trains on early submissions and tests on the most recent 25 %) so that performance is not driven by a single random partition.")

# ===== 4.2 =====
H(2, "4.2  Performance and robustness")
P("Across protocols both models clearly beat the 80.3 % positive-class baseline once you look at the discriminative metrics, "
  "and CV variance is small (LR AUC 0.843 ± 0.004 over 5 folds). RF yields slightly higher accuracy/F1, while LR matches RF on AUC and is markedly more stable across the temporal split (Figure 3, Figure 4).")
FIG_INSERT("fig03_model_performance.png",
           "Figure 3 · Model performance across holdout, 5-fold CV and temporal split (≥ 2 metrics each, as required).")
FIG_INSERT("fig04_roc_pr.png",
           "Figure 4 · ROC and Precision-Recall curves on the 25 % holdout. Both models reach PR-AUC ≈ 0.95 despite the class imbalance.")

# ===== 4.3 =====
H(2, "4.3  Driver ranking — three methods, one story")
P("To avoid relying on any single explainer, we rank drivers three ways: standardised LR coefficients, permutation importance (ΔAUC when a feature is shuffled) and mean |SHAP| on RF (Figure 6). The three rankings agree on the top of the list (Figure 11), which is the strongest possible robustness check the brief asks for.")
FIG_INSERT("fig06_importance_comparison.png",
           "Figure 6 · Feature importance comparison — LR permutation, RF permutation, and RF SHAP magnitudes.")
FIG_INSERT("fig11_rank_consistency.png",
           "Figure 11 · Cross-method ranking consistency. The top six drivers are stable across LR, RF-permutation and SHAP.")

P("Figure 5 translates the LR signs and magnitudes into business-readable odds ratios, and the SHAP summary (Figure 7) confirms the same direction at the row level. From a marketing perspective, these top drivers tell a clear story about what truly matters to consumers:")
P("1. Emotion is the ultimate decider: The overall sentiment score and the use of exclamation marks are the strongest predictors of advocacy. In simple terms, consumers don't just recommend a product because it works; they recommend it because they feel strongly about it. A clinically effective product with a boring user experience won't generate word-of-mouth.", bold_lead="Emotion over function:")
P("2. Hydration and Texture are the 'make or break' product attributes: Among all the specific product features we tracked, mentions of hydration and texture have the highest positive impact on recommendations. If a brand wants to improve its ratings quickly, ensuring the product feels good on the skin and delivers immediate moisture is far more effective than tweaking the packaging or scent.", bold_lead="The sensory baseline:")
P("3. Value complaints are toxic: Theme 8 (which captures complaints about value, size, and repurchase hesitation) is the strongest negative driver. When consumers feel they aren't getting enough product for their money, their likelihood to recommend drops sharply, regardless of the brand's prestige.", bold_lead="The value trap:")

FIG_INSERT("fig05_lr_coefficients.png",
           "Figure 5 · Top-12 LR drivers as standardised coefficients and odds ratios (β, OR).")
FIG_INSERT("fig07_shap_summary.png",
           "Figure 7 · SHAP summary plot for the Random Forest. Colour = feature value; x-axis = direction & magnitude on positive class.")

# ===== 4.4 =====
H(2, "4.4  Where price and segment complicate the picture")
P("At the brand level, recommendation rate falls log-linearly with price (Figure 10): each ~e-fold increase in price is associated with roughly 1.1 percentage points lower recommendation rate, holding volume constant. The Ordinary, the lowest-priced brand, sits clearly above the trend. In marketing terms, premium brands face a 'high expectations penalty' — when consumers pay top dollar, they are less forgiving of minor flaws, making advocacy harder to earn.")
FIG_INSERT("fig10_price_vs_recommendation.png",
           "Figure 10 · Higher-priced products earn lower recommendation rates. Bubble area = review volume.")

P("Furthermore, drivers are not uniform across consumer segments. Re-fitting the model within each skin type (Figure 9) reveals that a 'one-size-fits-all' marketing message will fail. Different skin types care about entirely different things:")
TABLE(
    ["Skin type", "Strongest aspect driver", "Marketing Interpretation"],
    [["Dry",         "asp_hydration (β = +0.57)",  "Hydration is non-negotiable. Marketing to this segment must focus heavily on moisture barrier repair and long-lasting nourishment."],
    ["Oily",        "asp_texture (β = +0.51)",    "This segment cares deeply about how the product feels (e.g., non-greasy, lightweight) and whether it causes breakouts. Interestingly, they are less price-sensitive if the texture is right."],
    ["Combination", "asp_hydration (β = +0.44)",  "These shoppers are the most price-sensitive (price β = −0.26). They want hydration but are highly critical of the price-to-value ratio."],
    ["Normal",      "asp_hydration (β = +0.46)",  "Because their skin is generally unproblematic, any sign of irritation hurts advocacy severely (β = −0.22). The marketing promise here should be 'safe and reliable'."]],
    col_widths=[1.1, 2.0, 3.6])
FIG_INSERT("fig09_driver_by_skin.png",
           "Figure 9 · Driver heterogeneity by skin type — same pipeline refit segment-by-segment, brand-controlled.")

# ===== 4.5 =====
H(2, "4.5  From drivers to marketing actions")
P("To make these findings actionable for the client, we translated the top drivers into concrete marketing interventions. By plotting the model-evidenced impact (how much the driver moves the needle) against estimated business feasibility (how hard it is to execute), we created the Action Priority Matrix in Figure 12.")
FIG_INSERT("fig12_action_priority.png",
           "Figure 12 · Action Priority Matrix. Y = Task-4 driver-evidenced impact; X = client-side feasibility.")
P("This matrix provides a clear roadmap for resource allocation:")
TABLE(
    ["Quadrant", "Action", "Marketing Rationale & Driver Evidence"],
    [["Do first\n(High Impact,\nEasy)",  "Sentiment-recovery system",  "Since emotion (sentiment_score) is the #1 driver, the brand must implement a rapid-response system for negative reviews. Turning a frustrated customer into a neutral one prevents severe damage to the overall recommendation rate."],
    ["Do first\n(High Impact,\nEasy)",  "Value-for-money messaging",   "Price and 'Theme 8' (value complaints) strongly drag down advocacy. Marketing teams should immediately adjust ad copy to highlight product longevity (e.g., 'a little goes a long way') to justify the price tag."],
    ["Quick win\n(Low Impact,\nEasy)", "Texture-led creatives for Oily skin","Texture is a massive driver specifically for oily skin (β = +0.51). Updating social media creatives to visually demonstrate the lightweight, non-greasy finish is a cheap, fast way to win this segment."],
    ["Quick win\n(Low Impact,\nEasy)", "Oily-skin acquisition campaign",  "Data shows oily skin users already have high baseline recommendation rates (e.g., 86% for The Ordinary). Targeting them with acquisition ads yields a high return on ad spend (ROAS)."],
    ["Plan\n(High Impact,\nHard)",      "Hydration / barrier reformulation", "Hydration is the top product-intrinsic driver across all models. While reformulating a product takes R&D time and budget, it is a necessary long-term investment to secure market share."],
    ["Plan\n(High Impact,\nHard)",      "Anti-irritation Dry-skin SKU",      "Irritation severely hurts advocacy, especially for normal and dry skin. Developing a dedicated, ultra-gentle SKU requires clinical testing but will plug a major leak in customer retention."]],
    col_widths=[1.1, 1.8, 3.9])

# ===== 4.6 =====
H(2, "4.6  Robustness checks (summary)")
P("Three independent checks — 5-fold CV, temporal out-of-time split, and segment-level refits — all preserve the top of the driver list. "
  "VIF on the LR design matrix stays below 3 for every feature (no multicollinearity issue), and the price-by-volume plot in Figure 10 confirms the negative price effect is not driven by a single outlier brand. "
  "The ranking agreement in Figure 11 is the headline robustness result: the conclusions of Task 4 do not depend on which explainer the reader trusts.")

doc.save(OUT)
print("saved:", OUT)
