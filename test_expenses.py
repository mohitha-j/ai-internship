import os
import pandas as pd
from clean_expenses import clean_expense_data


def run_tests() -> None:
    os.makedirs("outputs", exist_ok=True)
    rows = []

    # TC-01: Normal dataset + manual check on Supplies ($45.50 + $25.00 + $25.00 + $18.75 = $114.25)
    raw_df = pd.read_csv("raw_expenses.csv")
    clean_df, audit = clean_expense_data(raw_df)
    supplies_total = clean_df.loc[clean_df["category"] == "Supplies", "amount"].sum()
    passed_01 = (
        audit["raw_rows"] == 13
        and audit["clean_rows"] == 12
        and abs(supplies_total - 114.25) < 1e-6
    )
    rows.append((
        "TC-01",
        "raw_expenses.csv (13 rows)",
        "12 clean rows; Supplies total = $114.25",
        f"{audit['clean_rows']} clean rows; Supplies total = ${supplies_total:.2f}",
        "PASS" if passed_01 else "FAIL",
    ))

    # TC-02: Empty table
    try:
        clean_expense_data(pd.DataFrame(columns=["transaction_id", "category", "amount"]))
        rows.append(("TC-02", "Empty DataFrame (0 rows)", "Raises ValueError", "No error raised", "FAIL"))
    except ValueError as err:
        rows.append(("TC-02", "Empty DataFrame (0 rows)", "Raises ValueError", f"ValueError: {err}", "PASS"))

    # TC-03: All-missing amount column
    df_all_na = pd.DataFrame({
        "transaction_id": ["T1", "T2"],
        "category": ["Events", "Travel"],
        "amount": [None, None],
    })
    try:
        clean_expense_data(df_all_na)
        rows.append(("TC-03", "All-missing amount column", "Raises ValueError", "No error raised", "FAIL"))
    except ValueError as err:
        rows.append(("TC-03", "All-missing amount column", "Raises ValueError", f"ValueError: {err}", "PASS"))

    # TC-04: Unexpected category
    df_bad_cat = pd.DataFrame({
        "transaction_id": ["T1"],
        "category": ["Catering"],
        "amount": [50.0],
    })
    try:
        clean_expense_data(df_bad_cat)
        rows.append(("TC-04", "Unexpected category ('Catering')", "Raises ValueError", "No error raised", "FAIL"))
    except ValueError as err:
        rows.append(("TC-04", "Unexpected category ('Catering')", "Raises ValueError", f"ValueError: {err}", "PASS"))

    report_lines = [
        "# Test Report",
        "",
        "| Case ID | Input | Expected Behavior | Actual Behavior | Result |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for case_id, inp, exp, act, res in rows:
        line = f"| {case_id} | {inp} | {exp} | {act} | {res} |"
        report_lines.append(line)
        print(line)

    with open("outputs/test_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")


if __name__ == "__main__":
    run_tests()