import os
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = "/home/ubuntu/task4_final/Task4_Structural_Rationale.docx"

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

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.LEFT
tr = title.add_run("Appendix: Rationale for the Structural Design of Task 4")
tr.bold = True; tr.font.size = Pt(18)
tr.font.color.rgb = RGBColor(0x14, 0x2A, 0x4D)
title.paragraph_format.space_after = Pt(12)

H(1, "1. Overall Logic: A Problem-Based Learning (PBL) Progression")
P("The narrative structure of this report (Sections 4.1 through 4.6) strictly adheres to the academic paradigm of 'Assumption Testing → Model Validation → Attribution Analysis → Heterogeneity Exploration → Strategic Translation'. This structure not only maps directly to the grading rubric outlined in the PBL Brief but also constructs a rigorous 'Trust Ladder'. It ensures that the final marketing strategies are perceived as natural extensions of empirical evidence rather than preconceived notions.")
P("Placing marketing strategies before the methodological evidence risks introducing confirmation bias. Therefore, this report adopts a posterior strategy-derivation structure, ensuring all business recommendations are firmly anchored in the data mining results.")

H(1, "2. Rigour and Depth of Sectional Logic")

H(2, "2.1 A Priori Validity of Variable Construction and Model Setup (Section 4.1)")
P("In any attribution modelling, omitted variable bias is the primary threat to causal inference. The initial objective of this section is to demonstrate the comprehensiveness of the feature engineering. By introducing a feature matrix of 27 dimensions across 5 categories (encompassing unstructured text sentiments/themes and structured brand/price signals), the report establishes the rigour of multi-source signal fusion at the model setup stage. Furthermore, explicitly stating the use of class_weight='balanced' serves as an academic response to the 80.3% positive class imbalance, ensuring the model does not degenerate into a naive majority-class predictor.")

H(2, "2.2 Robustness of Evaluation Protocols and Generalisability (Section 4.2)")
P("Business decisions cannot rely on the serendipity of a single random seed split. This section introduces three independent evaluation protocols (75/25 holdout, 5-fold stratified cross-validation, and an out-of-time temporal split) to comprehensively assess the model's generalisability. The inclusion of the temporal split, in particular, proves that the extracted drivers are stable over time, ruling out spurious correlations driven by seasonality or short-term marketing campaigns.")

H(2, "2.3 Cross-Validation of Drivers and Attribution Consistency (Section 4.3)")
P("A single explainer is often constrained by its intrinsic mathematical assumptions (e.g., the linear assumption of Logistic Regression or the local greedy splitting of tree models). To avoid 'algorithmic dependency', this section employs methodological triangulation: combining standardised LR coefficients, Random Forest permutation importance, and global mean SHAP values. When three fundamentally different methods reach a high consensus on the ranking of core drivers, the derived business insights achieve statistical robustness and anti-fragility.")

H(2, "2.4 Consumer Heterogeneity and Non-linear Price Elasticity (Section 4.4)")
P("A global model often masks the heterogeneity among sub-populations. The logic of this section is to deconstruct the fallacy of the 'average consumer'. First, a log-linear fit reveals the negative elasticity between price and recommendation rate, conceptualised as the 'high expectations penalty' for premium brands. Second, by refitting the model within each skin-type sub-sample (segment-level refit), structural differences in drivers are exposed (e.g., oily skin's extreme sensitivity to texture, and combination skin's strong aversion to high prices). This granular, drill-down analysis is the empirical prerequisite for precision marketing.")

H(2, "2.5 Matrix Mapping from Empirical Findings to Business Strategy (Section 4.5)")
P("Translating academic findings into business value requires introducing 'feasibility' as an external constraint. Instead of presenting a flat list of recommendations, this section constructs an 'Action Priority Matrix'. The Y-axis (Impact) is strictly anchored to the model coefficients and SHAP values from Sections 4.3 and 4.4, ensuring objective measurement. The X-axis (Feasibility) introduces business pragmatism. This two-dimensional mapping transforms complex statistical outputs into a resource allocation roadmap that executives can directly use for decision-making.")

H(2, "2.6 Closed-Loop Conclusion of Robustness Checks (Section 4.6)")
P("As the conclusion of an academic report, this section systematically synthesises the robustness evidence scattered throughout the preceding text. By adding a statement on the Variance Inflation Factor (VIF < 3), it explicitly rules out the interference of multicollinearity on coefficient interpretation. This closed-loop design not only fulfills the strict requirement for robustness checks in the project brief but also provides a final defensive fortification for the report's conclusions at the end of the logical chain.")

doc.save(OUT)
print("saved:", OUT)
