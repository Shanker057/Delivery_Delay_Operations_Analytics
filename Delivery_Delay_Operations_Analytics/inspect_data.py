
import pandas as pd
import os
import glob

# Dataset folder
DATA_PATH = "data/raw"

# Find all CSV files
csv_files = glob.glob(os.path.join(DATA_PATH, "*.csv"))

print("\n========== DATASET INSPECTION ==========\n")

if not csv_files:
    print("No CSV files found in data/raw!")
else:
    for file in csv_files:
        print("\n======================================")
        print("FILE:", os.path.basename(file))

        df = pd.read_csv(file)

        print("Shape:", df.shape)

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nFirst 5 Rows:")
        print(df.head())

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\n======================================")

print("\nDATASET INSPECTION COMPLETED!")


print("\n========== DETAILED ORDER ANALYSIS ==========\n")

orders = pd.read_csv("data/raw/logistics-orders.csv")

print("Order Status Distribution:")
print(orders["order_status"].value_counts(dropna=False))

print("\nMissing Values in Orders:")
print(orders.isnull().sum())

print("\nDuplicate Order IDs:")
print(orders["order_id"].duplicated().sum())

print("\nDate Column Information:")
date_columns = [
    "purchased_at",
    "ship_by_date",
    "dispatched_date",
    "promised_date",
    "delivered_date"
]

for column in date_columns:
    print(column, ":", orders[column].dtype)

print("\nDetailed Inspection Completed!")
