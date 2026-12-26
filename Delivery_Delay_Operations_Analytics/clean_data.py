import pandas as pd
import os

# Define file paths
RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed"

# Create processed folder
os.makedirs(PROCESSED_PATH, exist_ok=True)

print("\n========== DATA CLEANING STARTED ==========\n")

# 1. Load all six datasets
orders = pd.read_csv(f"{RAW_PATH}/logistics-orders.csv")
order_items = pd.read_csv(f"{RAW_PATH}/logistics-order-items.csv")
customers = pd.read_csv(f"{RAW_PATH}/logistics-customers.csv")
sellers = pd.read_csv(f"{RAW_PATH}/logistics-sellers.csv")
carriers = pd.read_csv(f"{RAW_PATH}/logistics-carriers.csv")
reviews = pd.read_csv(f"{RAW_PATH}/logistics-reviews.csv")

# 2. Convert date columns into datetime format
date_columns = [
    "purchased_at",
    "ship_by_date",
    "dispatched_date",
    "promised_date",
    "delivered_date"
]

for column in date_columns:
    orders[column] = pd.to_datetime(
        orders[column], errors="coerce"
    )

customers["signup_date"] = pd.to_datetime(
    customers["signup_date"], errors="coerce"
)

sellers["joined_date"] = pd.to_datetime(
    sellers["joined_date"], errors="coerce"
)

reviews["review_date"] = pd.to_datetime(
    reviews["review_date"], errors="coerce"
)

# 3. Calculate order item values
order_items["item_total_kes"] = (
    order_items["unit_price_kes"] *
    order_items["quantity"]
)

# 4. Aggregate order items
item_summary = order_items.groupby("order_id").agg(
    total_items=("quantity", "sum"),
    total_order_value_kes=("item_total_kes", "sum"),
    product_categories=(
        "product_category",
        lambda x: ", ".join(sorted(x.unique()))
    )
).reset_index()

# 5. Merge orders with customers
merged = orders.merge(
    customers,
    on="customer_id",
    how="left"
)

# 6. Merge seller information
merged = merged.merge(
    sellers,
    on="seller_id",
    how="left",
    suffixes=("", "_seller")
)

# 7. Merge carrier information
merged = merged.merge(
    carriers,
    on="carrier_id",
    how="left"
)

# 8. Merge order item summary
merged = merged.merge(
    item_summary,
    on="order_id",
    how="left"
)

# 9. Merge review information
review_summary = reviews.groupby("order_id").agg(
    average_review_score=("review_score", "mean"),
    review_count=("review_id", "count")
).reset_index()

merged = merged.merge(
    review_summary,
    on="order_id",
    how="left"
)

# 10. Calculate delivery delay
merged["delay_days"] = (
    merged["delivered_date"] -
    merged["promised_date"]
).dt.days

# 11. Classify delivery performance
merged["delivery_performance"] = "Not Delivered"

# Identify delivered orders with missing delivery dates
missing_delivery_date_mask = (
    (merged["order_status"] == "delivered") &
    merged["delivered_date"].isna()
)

merged.loc[
    missing_delivery_date_mask,
    "delivery_performance"
] = "Missing Delivery Date"

# Identify valid delivered orders
delivered_mask = (
    (merged["order_status"] == "delivered") &
    merged["delivered_date"].notna() &
    merged["promised_date"].notna()
)

# Initially classify valid deliveries as on time
merged.loc[
    delivered_mask,
    "delivery_performance"
] = "On Time"

# Identify delayed deliveries
merged.loc[
    delivered_mask & (merged["delay_days"] > 0),
    "delivery_performance"
] = "Delayed"

# 12. Save cleaned merged dataset
output_file = (
    f"{PROCESSED_PATH}/delivery_operations_cleaned.csv"
)

merged.to_csv(output_file, index=False)

# 13. Display results
print("All datasets loaded successfully.")

print("\nMerged Dataset Shape:", merged.shape)

print("\nDelivery Performance:")
print(merged["delivery_performance"].value_counts())

print("\nMissing Values:")
print(merged.isnull().sum())

print("\nSaved cleaned dataset to:", output_file)

print("\n========== DATA CLEANING COMPLETED ==========\n")