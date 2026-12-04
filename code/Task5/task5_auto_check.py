from pathlib import Path
import re


BASE = Path(__file__).resolve().parent
REPORT = BASE / "task5_complete_recommendations_report.md"


def main():
    text = REPORT.read_text(encoding="utf-8")
    checks = {
        "Recommendations section": "## Recommendations" in text,
        "Action Priority Matrix section": "## Action Priority Matrix" in text,
        "Actionable Segments section": "## Actionable Segments" in text,
        "Product / Experience Fixes section": "### Product / Experience Fixes" in text,
        "Messaging / Positioning section": "### Messaging / Positioning" in text,
        "Merchandising / Channel Actions section": "### Merchandising / Channel Actions" in text,
        "Methods & Limitations section": "## Methods & Limitations" in text,
        "Priority matrix visual referenced": "updated_visual_priority_matrix.svg" in text,
        "Theme gap visual referenced": "updated_visual_theme_gap.svg" in text,
        "Sentiment visual referenced": "updated_visual_sentiment_by_theme.svg" in text,
        "Skin segment visual referenced": "updated_visual_skin_segments.svg" in text,
        "Task 4 driver evidence mentioned": "Task 4 driver" in text or "Task 4 model" in text,
        "Tasks 2-3 gap evidence represented": "Theme Gaps" in text and "Brand KPI" in text,
        "Skin-type axis represented": "Dry skin" in text and "Oily skin" in text and "Combination skin" in text,
    }
    numbered_actions = re.findall(r"^\d+\. \*\*", text, flags=re.M)
    checks["6-10 numbered specific actions"] = 6 <= len(numbered_actions) <= 10

    missing = [name for name, ok in checks.items() if not ok]
    lines = ["# Automated Task 5 Check", ""]
    for name, ok in checks.items():
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}")
    lines.append("")
    lines.append(f"Numbered specific actions found: {len(numbered_actions)}")
    lines.append("")
    lines.append("Overall: PASS" if not missing else "Overall: FAIL")
    if missing:
        lines.append("Missing: " + ", ".join(missing))
    (BASE / "task5_auto_check_results.md").write_text("\n".join(lines), encoding="utf-8")
    if missing:
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
