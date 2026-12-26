import pandas as pd
import os

# Load cleaned dataset
df = pd.read_csv("data/processed/delivery_operations_cleaned.csv")

print("\n========== EXPLORATORY DATA ANALYSIS ==========\n")

# 1. Overall KPIs
total_orders = len(df)

delivered_orders = len(
    df[df["order_status"] == "delivered"]
)

delayed_orders = len(
    df[df["delivery_performance"] == "Delayed"]
)

on_time_orders = len(
    df[df["delivery_performance"] == "On Time"]
)

not_delivered = len(
    df[df["order_status"] != "delivered"]
)

missing_delivery_dates = len(
    df[df["delivery_performance"] == "Missing Delivery Date"]
)

valid_deliveries = on_time_orders + delayed_orders

on_time_percentage = (
    on_time_orders / valid_deliveries * 100
    if valid_deliveries > 0 else 0
)

delay_percentage = (
    delayed_orders / valid_deliveries * 100
    if valid_deliveries > 0 else 0
)

average_delay = df.loc[
    df["delivery_performance"] == "Delayed",
    "delay_days"
].mean()

print("1. OVERALL DELIVERY KPIs")
print("--------------------------------")
print("Total Orders:", total_orders)
print("Delivered Orders:", delivered_orders)
print("On-Time Deliveries:", on_time_orders)
print("Delayed Deliveries:", delayed_orders)
print("Not Delivered Orders:", not_delivered)
print("Delivered Orders with Missing Dates:", missing_delivery_dates)
print("Valid Deliveries:", valid_deliveries)
print("On-Time Percentage:", round(on_time_percentage, 2), "%")
print("Delay Percentage:", round(delay_percentage, 2), "%")
print("Average Delay Days:", round(average_delay, 2))


# 2. Delay by Carrier
print("\n2. DELAY ANALYSIS BY CARRIER")
print("--------------------------------")

carrier_data = df[
    df["delivery_performance"].isin(["On Time", "Delayed"])
]

carrier_analysis = carrier_data.groupby("carrier_name").agg(
    total_deliveries=("order_id", "count"),
    delayed_orders=(
        "delivery_performance",
        lambda x: (x == "Delayed").sum()
    ),
    average_delay_days=(
        "delay_days",
        lambda x: x[x > 0].mean()
    )
).reset_index()

carrier_analysis["delay_rate"] = (
    carrier_analysis["delayed_orders"] /
    carrier_analysis["total_deliveries"] * 100
)

print(carrier_analysis.round(2))


# 3. Delay by Seller Location
print("\n3. DELAY ANALYSIS BY SELLER COUNTY")
print("--------------------------------")

county_analysis = carrier_data.groupby("county_seller").agg(
    total_deliveries=("order_id", "count"),
    delayed_orders=(
        "delivery_performance",
        lambda x: (x == "Delayed").sum()
    )
).reset_index()

county_analysis["delay_rate"] = (
    county_analysis["delayed_orders"] /
    county_analysis["total_deliveries"] * 100
)

print(
    county_analysis.sort_values(
        "delay_rate", ascending=False
    ).round(2)
)


# 4. Delay by Individual Product Category
print("\n4. DELAY ANALYSIS BY PRODUCT CATEGORY")
print("--------------------------------")

items = pd.read_csv(
    "data/raw/logistics-order-items.csv"
)

category_data = items.merge(
    df[["order_id", "delivery_performance"]],
    on="order_id",
    how="inner"
)

category_data = category_data[
    category_data["delivery_performance"].isin(
        ["On Time", "Delayed"]
    )
]

category_analysis = category_data.groupby(
    "product_category"
).agg(
    total_orders=("order_id", "nunique"),
    delayed_orders=(
        "delivery_performance",
        lambda x: (
            x == "Delayed"
        ).sum()
    )
).reset_index()

category_analysis["delay_rate"] = (
    category_analysis["delayed_orders"] /
    category_analysis["total_orders"] * 100
)

print(
    category_analysis.sort_values(
        "delay_rate", ascending=False
    ).round(2)
)


# 5. Delay by Day of Week
print("\n5. DELAY ANALYSIS BY DAY OF WEEK")
print("--------------------------------")

df["purchase_day"] = pd.to_datetime(
    df["purchased_at"], errors="coerce"
).dt.day_name()

day_analysis = df[
    df["delivery_performance"].isin(["On Time", "Delayed"])
].groupby("purchase_day").agg(
    total_deliveries=("order_id", "count"),
    delayed_orders=(
        "delivery_performance",
        lambda x: (x == "Delayed").sum()
    )
).reset_index()

day_analysis["delay_rate"] = (
    day_analysis["delayed_orders"] /
    day_analysis["total_deliveries"] * 100
)

print(day_analysis.round(2))


# 6. Delay by Month
print("\n6. DELAY ANALYSIS BY MONTH")
print("--------------------------------")

df["purchase_month"] = pd.to_datetime(
    df["purchased_at"], errors="coerce"
).dt.month_name()

month_analysis = df[
    df["delivery_performance"].isin(["On Time", "Delayed"])
].groupby("purchase_month").agg(
    total_deliveries=("order_id", "count"),
    delayed_orders=(
        "delivery_performance",
        lambda x: (x == "Delayed").sum()
    )
).reset_index()

month_analysis["delay_rate"] = (
    month_analysis["delayed_orders"] /
    month_analysis["total_deliveries"] * 100
)

print(month_analysis.round(2))


# 7. Save Analysis Results
os.makedirs("data/processed", exist_ok=True)

carrier_analysis.to_csv(
    "data/processed/carrier_analysis.csv", index=False
)

county_analysis.to_csv(
    "data/processed/county_analysis.csv", index=False
)

category_analysis.to_csv(
    "data/processed/category_analysis.csv", index=False
)

day_analysis.to_csv(
    "data/processed/day_analysis.csv", index=False
)

month_analysis.to_csv(
    "data/processed/month_analysis.csv", index=False
)

print("\nEDA results saved successfully.")

print("\n========== EDA COMPLETED ==========\n")