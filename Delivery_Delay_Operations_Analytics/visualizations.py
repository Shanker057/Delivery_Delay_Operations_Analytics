import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folder to save charts
os.makedirs("static/charts", exist_ok=True)

# Load analysis results
carrier = pd.read_csv("data/processed/carrier_analysis.csv")
county = pd.read_csv("data/processed/county_analysis.csv")
category = pd.read_csv("data/processed/category_analysis.csv")
day = pd.read_csv("data/processed/day_analysis.csv")
month = pd.read_csv("data/processed/month_analysis.csv")

sns.set_theme(style="whitegrid")

# 1. Delay Rate by Carrier
plt.figure(figsize=(10, 6))
sns.barplot(data=carrier, x="carrier_name", y="delay_rate")
plt.title("Delivery Delay Rate by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("static/charts/carrier_delay.png")
plt.close()

# 2. Delay Rate by Seller County
plt.figure(figsize=(10, 6))
sns.barplot(
    data=county.sort_values("delay_rate", ascending=False),
    x="county_seller",
    y="delay_rate"
)
plt.title("Delivery Delay Rate by Seller County")
plt.xlabel("Seller County")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("static/charts/county_delay.png")
plt.close()

# 3. Delay Rate by Product Category
plt.figure(figsize=(12, 6))
sns.barplot(
    data=category.sort_values("delay_rate", ascending=False),
    x="product_category",
    y="delay_rate"
)
plt.title("Delivery Delay Rate by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig("static/charts/category_delay.png")
plt.close()

# 4. Delay Rate by Day of Week
day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

plt.figure(figsize=(10, 6))
sns.barplot(
    data=day,
    x="purchase_day",
    y="delay_rate",
    order=day_order
)
plt.title("Delivery Delay Rate by Day of Week")
plt.xlabel("Purchase Day")
plt.ylabel("Delay Rate (%)")
plt.tight_layout()
plt.savefig("static/charts/day_delay.png")
plt.close()

# 5. Delay Rate by Month
month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

plt.figure(figsize=(12, 6))
sns.barplot(
    data=month,
    x="purchase_month",
    y="delay_rate",
    order=month_order
)
plt.title("Delivery Delay Rate by Month")
plt.xlabel("Purchase Month")
plt.ylabel("Delay Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("static/charts/month_delay.png")
plt.close()

print("\nAll visualization charts generated successfully!")
print("Charts saved inside static/charts/")
