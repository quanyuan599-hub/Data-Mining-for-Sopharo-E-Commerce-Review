from pathlib import Path
import csv

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
DATA = BASE / "task4_updated_modeling_data.csv"
ZIP_DIR = BASE / "source_zip" / "task4_from_user_dataset"


def pct(x):
    if pd.isna(x):
        return ""
    return f"{x * 100:.1f}%"


def md_table(df, index=False, digits=3):
    out = df.copy()
    if index:
        out = out.reset_index()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: f"{x:.{digits}f}" if pd.notna(x) else "")
    out = out.astype(str)
    header = "| " + " | ".join(out.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(out.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in out.to_numpy()]
    return "\n".join([header, sep, *rows])


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_svg(path, width, height, body):
    path.write_text(
        "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            body,
            "</svg>",
        ]),
        encoding="utf-8",
    )


def bar_gap_svg(rows, path, title):
    width, height = 1120, 560
    left, top, chart_w, row_h = 350, 72, 620, 46
    min_gap, max_gap = -0.18, 0.08
    zero_x = left + (0 - min_gap) / (max_gap - min_gap) * chart_w
    body = [
        f'<text x="34" y="42" font-family="Arial" font-size="24" font-weight="700" fill="#1f2933">{esc(title)}</text>',
        f'<line x1="{zero_x:.1f}" y1="{top-18}" x2="{zero_x:.1f}" y2="{top+row_h*len(rows)}" stroke="#7b8794" stroke-width="1"/>',
    ]
    for i, row in enumerate(rows):
        y = top + i * row_h
        gap = float(row["gap_vs_competitors"])
        x = left + (min(gap, 0) - min_gap) / (max_gap - min_gap) * chart_w
        w = abs(gap) / (max_gap - min_gap) * chart_w
        color = "#b54848" if gap < 0 else "#2f7d7e"
        body.append(f'<text x="34" y="{y+21}" font-family="Arial" font-size="13" fill="#344054">{esc(row["theme_label"])}</text>')
        body.append(f'<rect x="{x:.1f}" y="{y+7}" width="{max(2,w):.1f}" height="20" rx="3" fill="{color}"/>')
        body.append(f'<text x="{left+chart_w+16}" y="{y+21}" font-family="Arial" font-size="12" fill="#344054">{gap*100:+.1f}pp</text>')
    write_svg(path, width, height, "\n".join(body))


def grouped_rate_svg(df, path):
    width, height = 1060, 470
    left, top, chart_w, row_h = 260, 78, 620, 58
    body = [
        '<text x="34" y="42" font-family="Arial" font-size="24" font-weight="700" fill="#1f2933">Drunk Elephant: Recommendation by Skin Type</text>',
        '<text x="34" y="64" font-family="Arial" font-size="13" fill="#52606d">Bars show focal-brand rate; labels include market gap.</text>',
    ]
    for i, row in df.iterrows():
        y = top + i * row_h
        rate = row["drunk_recommendation_rate"]
        gap = row["gap_vs_market"]
        w = rate * chart_w
        body.append(f'<text x="34" y="{y+25}" font-family="Arial" font-size="14" fill="#344054">{esc(row["skin_type"])}</text>')
        body.append(f'<rect x="{left}" y="{y+8}" width="{w:.1f}" height="24" rx="4" fill="#345995"/>')
        body.append(f'<text x="{left+w+10:.1f}" y="{y+26}" font-family="Arial" font-size="12" fill="#344054">{rate*100:.1f}% ({gap*100:+.1f}pp)</text>')
    write_svg(path, width, height, "\n".join(body))


def sentiment_theme_svg(df, path):
    width, height = 1100, 560
    left, top, chart_w, row_h = 360, 74, 610, 46
    values = df["sentiment_score"].to_numpy()
    min_v, max_v = min(values.min(), -0.3), max(values.max(), 0.3)
    zero_x = left + (0 - min_v) / (max_v - min_v) * chart_w
    body = [
        '<text x="34" y="42" font-family="Arial" font-size="24" font-weight="700" fill="#1f2933">Average Sentiment by Theme</text>',
        f'<line x1="{zero_x:.1f}" y1="{top-18}" x2="{zero_x:.1f}" y2="{top+row_h*len(df)}" stroke="#7b8794" stroke-width="1"/>',
    ]
    for i, row in df.iterrows():
        y = top + i * row_h
        val = row["sentiment_score"]
        x = left + (min(val, 0) - min_v) / (max_v - min_v) * chart_w
        w = abs(val) / (max_v - min_v) * chart_w
        color = "#2f7d7e" if val >= 0 else "#b54848"
        body.append(f'<text x="34" y="{y+21}" font-family="Arial" font-size="13" fill="#344054">{esc(row["theme_label"])}</text>')
        body.append(f'<rect x="{x:.1f}" y="{y+7}" width="{max(2,w):.1f}" height="20" rx="3" fill="{color}"/>')
        body.append(f'<text x="{left+chart_w+16}" y="{y+21}" font-family="Arial" font-size="12" fill="#344054">{val:+.3f}</text>')
    write_svg(path, width, height, "\n".join(body))


def priority_svg(actions, path):
    width, height = 1040, 720
    left, top, plot_w, plot_h = 125, 82, 760, 500
    body = [
        '<text x="40" y="42" font-family="Arial" font-size="24" font-weight="700" fill="#1f2933">Updated Action Priority Matrix</text>',
        '<text x="40" y="66" font-family="Arial" font-size="13" fill="#52606d">Position = driver impact x current gap; bubble size = ease</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#d9e2ec"/>',
    ]
    for i in range(1, 6):
        x = left + plot_w * (i - 1) / 4
        y = top + plot_h * (5 - i) / 4
        body.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#e4e7eb"/>')
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#e4e7eb"/>')
        body.append(f'<text x="{x-4:.1f}" y="{top+plot_h+24}" font-family="Arial" font-size="12" fill="#52606d">{i}</text>')
        body.append(f'<text x="{left-26}" y="{y+4:.1f}" font-family="Arial" font-size="12" fill="#52606d">{i}</text>')
    colors = {
        "Product / experience": "#2f7d7e",
        "Messaging / positioning": "#b66a2c",
        "Merchandising / channel": "#345995",
        "Governance": "#6b5ca5",
    }
    for row in actions:
        x = left + (row["impact"] - 1) / 4 * plot_w
        y = top + (5 - row["gap"]) / 4 * plot_h
        r = 10 + row["ease"] * 4
        color = colors[row["type"]]
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{color}" opacity="0.86"/>')
        body.append(f'<text x="{x+15:.1f}" y="{y-3:.1f}" font-family="Arial" font-size="12" font-weight="700" fill="#1f2933">{row["priority"]}</text>')
        body.append(f'<text x="{x+15:.1f}" y="{y+12:.1f}" font-family="Arial" font-size="11" fill="#1f2933">{esc(row["short"])}</text>')
    legend_x = 902
    for i, (name, color) in enumerate(colors.items()):
        y = 130 + i * 30
        body.append(f'<rect x="{legend_x}" y="{y}" width="15" height="15" fill="{color}"/>')
        body.append(f'<text x="{legend_x+22}" y="{y+12}" font-family="Arial" font-size="12" fill="#344054">{esc(name)}</text>')
    write_svg(path, width, height, "\n".join(body))


def main():
    df = pd.read_csv(DATA)
    df["is_recommended"] = df["is_recommended"].astype(int)
    df["is_drunk"] = df["brand_name"].eq("Drunk Elephant")
    df["sentiment_group"] = np.select(
        [df["sentiment_score"] > 0.2, df["sentiment_score"] < -0.2],
        ["Positive", "Negative"],
        default="Mixed/neutral",
    )

    brand = df.groupby("brand_name").agg(
        reviews=("is_recommended", "size"),
        recommendation_rate=("is_recommended", "mean"),
        avg_rating=("rating", "mean"),
        avg_price_usd=("price_usd", "mean"),
        avg_sentiment=("sentiment_score", "mean"),
    ).sort_values("recommendation_rate", ascending=False)

    theme_brand = df.groupby(["brand_name", "theme_label"]).agg(
        reviews=("is_recommended", "size"),
        recommendation_rate=("is_recommended", "mean"),
        avg_sentiment=("sentiment_score", "mean"),
        positive_cues=("positive_cue_count", "mean"),
        negative_cues=("negative_cue_count", "mean"),
        avg_price=("price_usd", "mean"),
    ).reset_index()

    drunk_theme = theme_brand[theme_brand["brand_name"] == "Drunk Elephant"].copy()
    comp_theme = theme_brand[theme_brand["brand_name"] != "Drunk Elephant"].groupby("theme_label").agg(
        competitor_rate=("recommendation_rate", "mean"),
        competitor_sentiment=("avg_sentiment", "mean"),
    ).reset_index()
    theme_gap = drunk_theme.merge(comp_theme, on="theme_label", how="left")
    theme_gap["gap_vs_competitors"] = theme_gap["recommendation_rate"] - theme_gap["competitor_rate"]
    theme_gap = theme_gap.sort_values("gap_vs_competitors")

    skin_market = df.groupby("skin_type")["is_recommended"].mean().rename("market_recommendation_rate")
    skin_drunk = df[df["is_drunk"]].groupby("skin_type").agg(
        drunk_reviews=("is_recommended", "size"),
        drunk_recommendation_rate=("is_recommended", "mean"),
        avg_sentiment=("sentiment_score", "mean"),
        avg_price=("price_usd", "mean"),
    ).join(skin_market).reset_index()
    skin_drunk["gap_vs_market"] = skin_drunk["drunk_recommendation_rate"] - skin_drunk["market_recommendation_rate"]
    skin_drunk = skin_drunk.sort_values("gap_vs_market")

    skin_theme = df[df["is_drunk"]].groupby(["skin_type", "theme_label"]).agg(
        reviews=("is_recommended", "size"),
        recommendation_rate=("is_recommended", "mean"),
        avg_sentiment=("sentiment_score", "mean"),
        neg_cues=("negative_cue_count", "mean"),
    ).reset_index()
    reliable_skin_theme = skin_theme[skin_theme["reviews"] >= 30].sort_values("recommendation_rate")

    sentiment_theme = df.groupby("theme_label").agg(
        reviews=("is_recommended", "size"),
        recommendation_rate=("is_recommended", "mean"),
        sentiment_score=("sentiment_score", "mean"),
        positive_cues=("positive_cue_count", "mean"),
        negative_cues=("negative_cue_count", "mean"),
    ).reset_index().sort_values("sentiment_score")

    sentiment_brand = df.groupby(["brand_name", "sentiment_group"]).agg(
        reviews=("is_recommended", "size"),
        recommendation_rate=("is_recommended", "mean"),
    ).reset_index()

    actions = [
        {"priority": "P1", "short": "Premium value proof", "type": "Messaging / positioning", "impact": 5, "gap": 5, "ease": 4},
        {"priority": "P1", "short": "Hydration expectation reset", "type": "Product / experience", "impact": 5, "gap": 4, "ease": 3},
        {"priority": "P1", "short": "Acid starter pathway", "type": "Product / experience", "impact": 4, "gap": 5, "ease": 3},
        {"priority": "P2", "short": "Skin-type routine bundles", "type": "Merchandising / channel", "impact": 4, "gap": 4, "ease": 3},
        {"priority": "P2", "short": "Texture-led creative", "type": "Messaging / positioning", "impact": 4, "gap": 2, "ease": 5},
        {"priority": "P2", "short": "Longevity proof", "type": "Messaging / positioning", "impact": 4, "gap": 3, "ease": 5},
        {"priority": "P3", "short": "Cleanser dryness guidance", "type": "Product / experience", "impact": 3, "gap": 3, "ease": 4},
        {"priority": "P3", "short": "Review-mining alerts", "type": "Governance", "impact": 3, "gap": 3, "ease": 4},
    ]

    brand.to_csv(BASE / "updated_brand_summary.csv")
    theme_gap.to_csv(BASE / "updated_drunk_theme_gap.csv", index=False)
    skin_drunk.to_csv(BASE / "updated_drunk_skin_segments.csv", index=False)
    reliable_skin_theme.to_csv(BASE / "updated_drunk_skin_theme_weakspots.csv", index=False)
    sentiment_theme.to_csv(BASE / "updated_sentiment_by_theme.csv", index=False)
    sentiment_brand.to_csv(BASE / "updated_sentiment_by_brand.csv", index=False)
    pd.DataFrame(actions).to_csv(BASE / "updated_action_priority_matrix.csv", index=False)

    bar_gap_svg(theme_gap.to_dict("records"), BASE / "updated_visual_theme_gap.svg", "Updated Theme Gap: Drunk Elephant vs Competitors")
    grouped_rate_svg(skin_drunk.reset_index(drop=True), BASE / "updated_visual_skin_segments.svg")
    sentiment_theme_svg(sentiment_theme.reset_index(drop=True), BASE / "updated_visual_sentiment_by_theme.svg")
    priority_svg(actions, BASE / "updated_visual_priority_matrix.svg")

    top_weak = theme_gap.head(5)[["theme_label", "reviews", "recommendation_rate", "competitor_rate", "gap_vs_competitors", "avg_sentiment"]]
    top_skin_weak = reliable_skin_theme.head(8)[["skin_type", "theme_label", "reviews", "recommendation_rate", "avg_sentiment", "neg_cues"]]

    report = [
        "# Updated Recommendations Based on 6,000 Reviews",
        "",
        "## Analysis Base",
        "",
        "本次只使用更新后的 `task4_updated_modeling_data.csv` 和 `task4_from_user_dataset.zip` 中的新版 Task 4 driver 输出。样本包含 6,000 条评论，三个品牌各 2,000 条；主题使用数据中已经生成的 `theme_label`，并结合正负向情感信号、aspect 信号、价格和用户细分字段进行建议生成。",
        "",
        "## Core KPI Snapshot",
        "",
        md_table(brand.reset_index(), digits=3),
        "",
        "解读：Drunk Elephant 的推荐率低于 The Ordinary 和 Tatcha，同时平均价格最高。这意味着建议不能只做泛泛的品牌宣传，而要优先解决高价感、产品体验落差和不同肤质的适配问题。",
        "",
        "## Theme Gaps: Drunk Elephant vs Competitors",
        "",
        "![Theme gap](updated_visual_theme_gap.svg)",
        "",
        md_table(top_weak, digits=3),
        "",
        "最大差距集中在 Value/Size/Repurchase、Acne/Breakouts、Cleansing 和 Hydration。结合新版模型中 `price_log` 为负向 driver、`sentiment_score` 为最强正向 driver，可以判断：醉象最需要把“值得买、怎么用、适合谁、不适合谁”讲清楚。",
        "",
        "## Positive/Negative Sentiment by Theme",
        "",
        "![Sentiment by theme](updated_visual_sentiment_by_theme.svg)",
        "",
        md_table(sentiment_theme[["theme_label", "reviews", "recommendation_rate", "sentiment_score", "positive_cues", "negative_cues"]], digits=3),
        "",
        "情绪层面上，正向推荐主要来自强烈满意表达、质地体验、用量持久和明确效果；负向风险主要来自价格不值、保湿不达预期、爆痘/刺激和包装/使用摩擦。",
        "",
        "## User Segments: Skin Type",
        "",
        "![Skin segment gap](updated_visual_skin_segments.svg)",
        "",
        md_table(skin_drunk[["skin_type", "drunk_reviews", "drunk_recommendation_rate", "market_recommendation_rate", "gap_vs_market", "avg_sentiment", "avg_price"]], digits=3),
        "",
        "可靠细分弱点如下：",
        "",
        md_table(top_skin_weak, digits=3),
        "",
        "## Action Priority Matrix",
        "",
        "![Priority matrix](updated_visual_priority_matrix.svg)",
        "",
        md_table(pd.DataFrame(actions), digits=1),
        "",
        "## Recommendations",
        "",
        "### 1. Product / Experience Fixes",
        "",
        "1. **重设保湿预期**：把 B-Hydra 明确定位为 hydration booster，而不是 dry skin 的独立厚重保湿方案；Protini 页面增加 dry/normal skin 的叠加说明。证据：Hydration and Moisture Barrier 是醉象弱项之一，且多个肤质-主题组合推荐率偏低。",
        "",
        "2. **建立酸类新手路径**：Babyfacial 和 Framboos 需要 patch test、频率阶梯、屏障修护搭配和活性成分冲突提示。证据：Acne/Breakouts 是醉象相对竞品的第二大负向 gap，且负向情绪常与刺激、爆痘和误用相关。",
        "",
        "3. **降低清洁和包装使用摩擦**：Beste Cleanser 需要说明适合的清洁频率、干皮/屏障受损时如何搭配；泵头、用量、容量和使用周期需要更明确。证据：Cleansing 虽然总体高推荐，但醉象仍落后竞品；helpfulness 和反馈票数在新版数据中能反映使用说明是否有效。",
        "",
        "### 2. Messaging / Positioning",
        "",
        "4. **用价值证据支撑高价定位**：所有高价 SKU 增加 cost-per-use、每次用量、预计使用周期、mini-to-full-size 路径、refill value 和结果时间线。证据：醉象平均价格最高，Value/Size/Repurchase 是最大 gap，且 `price_log` 为负向 driver。",
        "",
        "5. **把质地优势做成主传播资产**：对 oily 和 combination skin 强调 lightweight、non-greasy、fast absorbing、makeup-friendly。证据：新版 zip 的模型显示 texture 信号为正向 driver，且质地相关主题是醉象相对表现较好的区域。",
        "",
        "6. **把“用量持久”转成可量化 proof**：不要只写“一点就够”，要展示一泵/豌豆大小图、瓶身可用天数、routine cost-per-use。证据：Usage Amount and Product Longevity 是最高推荐主题之一，能反向缓解高价焦虑。",
        "",
        "### 3. Merchandising / Channel Actions",
        "",
        "7. **按肤质做 routine bundles**：Dry Skin Barrier Routine、Oily Skin Texture Routine、Sensitive Acid Starter Kit、Combination Skin Balance Routine。证据：skin_type 是最可执行的用户细分轴，不同肤质的主题痛点不同。",
        "",
        "8. **建立负向评论监控机制**：每月追踪 not worth it、breakout、irritation、drying、pump/bottle、sticky/greasy 等词，并按产品路由给 Product、CX、PDP 和 CRM 团队。证据：sentiment_score 是最强 driver，正负向情绪变化可以作为早期预警。",
        "",
        "## Segment-Specific Moves",
        "",
        "- **Dry skin**：主推屏障叠加和 richer routine，不要让 B-Hydra 承担单独保湿承诺。",
        "- **Normal skin**：酸类产品要加新手教育；推荐从低风险清洁和轻盈质地进入。",
        "- **Oily skin**：强调不油、不闷、轻盈和活性强度控制，同时降低爆痘担忧。",
        "- **Combination skin**：提供平衡型 routine，一边处理质地/毛孔，一边补水维稳。",
        "- **Price-sensitive shoppers**：用 mini size、套装、使用周期和结果时间线降低试错风险。",
        "",
        "## Methods & Limitations",
        "",
        "方法上，本报告使用更新后的 6,000 条评论数据，基于已生成的 NMF 主题、正负向 cue counts、sentiment score、aspect per 100 words、价格、肤质和品牌字段进行汇总；同时参考 zip 中新版 Logistic Regression 和 Random Forest driver 输出。限制是：评论来自选定品牌和产品，不代表所有消费者；主题为单一主主题分配，可能压缩多重需求；情感和 aspect 信号是文本衍生特征，可能遗漏反讽和复杂语境；本分析识别的是关联而非因果，建议需要通过 PDP A/B test、CRM 实验和后续评论监控验证。",
        "",
    ]
    (BASE / "updated_recommendations_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Updated recommendation outputs written to", BASE)


if __name__ == "__main__":
    main()
