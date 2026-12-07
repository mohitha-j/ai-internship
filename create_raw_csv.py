import pandas as pd

raw_data = [
    {"transaction_id": "TXN-1001", "category": "Events", "amount": "120.00"},
    {"transaction_id": "TXN-1002", "category": "Supplies", "amount": "45.50"},
    {"transaction_id": "TXN-1002", "category": "Supplies", "amount": "45.50"},  # Accidental duplicate ID
    {"transaction_id": "TXN-1003", "category": "Travel", "amount": "85.00"},
    {"transaction_id": "TXN-1004", "category": "Events", "amount": "210.00"},
    {"transaction_id": "TXN-1005", "category": "Supplies", "amount": "25.00"},  # Valid repeated amount 1
    {"transaction_id": "TXN-1006", "category": "Supplies", "amount": "25.00"},  # Valid repeated amount 2
    {"transaction_id": "TXN-1007", "category": "Travel", "amount": "60.25"},
    {"transaction_id": "TXN-1008", "category": "Events", "amount": None},       # Missing amount
    {"transaction_id": "TXN-1009", "category": "Supplies", "amount": "18.75"},
    {"transaction_id": "TXN-1010", "category": "Travel", "amount": "$35.50"},   # Text-formatted amount
    {"transaction_id": "TXN-1011", "category": "Events", "amount": "95.00"},
    {"transaction_id": "TXN-1012", "category": "Travel", "amount": "40.00"},
]

df = pd.DataFrame(raw_data)
df.to_csv("raw_expenses.csv", index=False)
print(f"Created raw_expenses.csv with {len(df)} rows.")