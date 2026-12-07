# ai-internship
@'
# Club Expense Cleaning & Category Analytics

## Purpose and Limitations
This project cleans a fictional college club expense export (`raw_expenses.csv`), removes accidental duplicate receipt imports, parses text-formatted currency values, imputes missing amounts for preliminary budgeting, and outputs a labeled category-total bar chart.

**Limitations:**
1. **Provisional Imputed Values:** Missing amounts are filled using the category median and flagged with `is_imputed = True`. These imputed amounts are statistical estimates for preliminary report drafting and **must not be treated as verified accounting values**.
2. **ID-Dependent Deduplication:** Duplicates are detected strictly by matching `transaction_id`. If the same receipt is entered twice under two different IDs, the script treats them as separate purchases.
3. **Single-Category Total Loss:** If every row in a valid category has a missing amount, median imputation cannot infer a value and raises a `ValueError`.

## Data Provenance & Schema
`raw_expenses.csv` is a synthetic 13-row dataset generated locally via `create_raw_csv.py` specifically for this lab. Each row represents one club receipt:
- `transaction_id`: Unique receipt/import identifier (`TXN-1001` to `TXN-1012`, with `TXN-1002` duplicated).
- `category`: Expense bucket (`Events`, `Supplies`, or `Travel`).
- `amount`: Expense cost in USD (`TXN-1008` is missing; `TXN-1010` is stored as `"$35.50"`).

## Environment Setup
Requires Python 3.10+ and `pandas` (listed in `requirements.txt`):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
