import os
import pandas as pd

ALLOWED_CATEGORIES = {"Events", "Supplies", "Travel"}


def clean_expense_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if df.empty:
        raise ValueError("Input table is empty. Cannot compute category totals.")

    unexpected = set(df["category"].dropna().unique()) - ALLOWED_CATEGORIES
    if unexpected:
        raise ValueError(f"Unexpected category values found: {unexpected}")

    audit = {
        "raw_rows": len(df),
        "raw_missing_amounts": int(df["amount"].isna().sum()),
    }

    cleaned = df.copy()

    # Convert text currency strings (e.g., "$35.50") to numeric
    cleaned["amount"] = (
        cleaned["amount"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.strip()
    )
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")

    if cleaned["amount"].isna().all():
        raise ValueError("All values in 'amount' are missing or non-numeric.")

    # Remove only accidental duplicate imports by transaction_id
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first").copy()
    audit["duplicates_removed"] = before_dedup - len(cleaned)

    # Impute missing amounts using category median and flag imputed rows
    cleaned["is_imputed"] = cleaned["amount"].isna()
    audit["imputed_rows"] = int(cleaned["is_imputed"].sum())

    category_medians = cleaned.groupby("category")["amount"].transform("median")
    cleaned["amount"] = cleaned["amount"].fillna(category_medians)

    if cleaned["amount"].isna().any():
        raise ValueError("Imputation failed: a category has no valid numeric values.")

    audit["clean_rows"] = len(cleaned)
    return cleaned, audit


def save_category_chart_svg(totals: pd.Series, output_path: str) -> None:
    """Save a labeled bar chart as an SVG file using pure Python (bypasses blocked matplotlib DLLs)."""
    width, height = 640, 400
    margin_left, margin_bottom, margin_top = 80, 60, 60
    chart_height = height - margin_top - margin_bottom
    max_val = totals.max() * 1.15
    colors = ["#2b5c8f", "#3a8f6e", "#d97724"]

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" font-weight="bold">Club Expenses by Category (Cleaned &amp; Imputed)</text>',
        f'<text x="20" y="{height/2}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" transform="rotate(-90 20 {height/2})">Total Amount (USD $)</text>',
        f'<text x="{width/2}" y="{height - 15}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12">Expense Category</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - 40}" y2="{height - margin_bottom}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#333" stroke-width="1.5"/>',
    ]

    bar_width = 90
    gap = 65
    for i, (cat, val) in enumerate(totals.items()):
        bar_h = (val / max_val) * chart_height
        x = margin_left + 45 + i * (bar_width + gap)
        y = (height - margin_bottom) - bar_h
        color = colors[i % len(colors)]

        svg_lines.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_width}" height="{bar_h:.1f}" fill="{color}"/>')
        svg_lines.append(f'<text x="{x + bar_width/2}" y="{y - 8:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" font-weight="bold">${val:,.2f}</text>')
        svg_lines.append(f'<text x="{x + bar_width/2}" y="{height - margin_bottom + 20}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12">{cat}</text>')

    svg_lines.append("</svg>")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_lines))


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    raw_df = pd.read_csv("raw_expenses.csv")

    clean_df, audit = clean_expense_data(raw_df)
    clean_df.to_csv("outputs/clean.csv", index=False)

    totals = clean_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    save_category_chart_svg(totals, "outputs/category_totals.svg")

    print("=== AUDIT SUMMARY ===")
    for k, v in audit.items():
        print(f"{k}: {v}")

    print("\n=== CATEGORY TOTALS (USD) ===")
    print(totals.round(2))


if __name__ == "__main__":
    main()