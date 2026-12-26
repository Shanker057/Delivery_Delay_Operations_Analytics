
from flask import Flask, render_template, request
import pandas as pd
import os
import joblib

app = Flask(__name__)

# Load trained delay prediction model
delay_model = joblib.load(
    "models/delay_risk_model.pkl"
)

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/delivery_operations_cleaned.csv"
)

# Load analysis files
carrier = pd.read_csv(
    "data/processed/carrier_analysis.csv"
)

county = pd.read_csv(
    "data/processed/county_analysis.csv"
)

category = pd.read_csv(
    "data/processed/category_analysis.csv"
)

day = pd.read_csv(
    "data/processed/day_analysis.csv"
)

month = pd.read_csv(
    "data/processed/month_analysis.csv"
)


# ==========================================
# 1. MAIN DASHBOARD ROUTE
# ==========================================

@app.route("/")
def dashboard():

    total_orders = len(df)

    on_time_orders = len(
        df[df["delivery_performance"] == "On Time"]
    )

    delayed_orders = len(
        df[df["delivery_performance"] == "Delayed"]
    )

    not_delivered = len(
        df[df["order_status"] != "delivered"]
    )

    missing_dates = len(
        df[
            df["delivery_performance"]
            == "Missing Delivery Date"
        ]
    )

    valid_deliveries = (
        on_time_orders + delayed_orders
    )

    on_time_rate = (
        round(
            on_time_orders / valid_deliveries * 100, 2
        )
        if valid_deliveries else 0
    )

    delay_rate = (
        round(
            delayed_orders / valid_deliveries * 100, 2
        )
        if valid_deliveries else 0
    )

    average_delay = round(
        df.loc[
            df["delivery_performance"] == "Delayed",
            "delay_days"
        ].mean(),
        2
    )

    # Identify operational hotspots
    worst_carrier = carrier.loc[
        carrier["delay_rate"].idxmax()
    ].to_dict()

    worst_county = county.loc[
        county["delay_rate"].idxmax()
    ].to_dict()

    worst_category = category.loc[
        category["delay_rate"].idxmax()
    ].to_dict()

    # Chart paths
    charts = {
        "carrier": "charts/carrier_delay.png",
        "county": "charts/county_delay.png",
        "category": "charts/category_delay.png",
        "day": "charts/day_delay.png",
        "month": "charts/month_delay.png"
    }

    return render_template(
        "dashboard.html",
        total_orders=total_orders,
        on_time_orders=on_time_orders,
        delayed_orders=delayed_orders,
        not_delivered=not_delivered,
        missing_dates=missing_dates,
        on_time_rate=on_time_rate,
        delay_rate=delay_rate,
        average_delay=average_delay,
        worst_carrier=worst_carrier,
        worst_county=worst_county,
        worst_category=worst_category,
        charts=charts
    )


# ==========================================
# 2. DELIVERY DELAY PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    prediction = None
    probability = None

    if request.method == "POST":

        input_data = pd.DataFrame([{
            "carrier_name": request.form["carrier_name"],
            "service_type": request.form["service_type"],
            "county_seller": request.form["county_seller"],
            "main_category": request.form["main_category"],
            "total_items": float(
                request.form["total_items"]
            ),
            "total_order_value_kes": float(
                request.form["total_order_value_kes"]
            ),
            "delivery_fee_kes": float(
                request.form["delivery_fee_kes"]
            ),
            "purchase_day": int(
                request.form["purchase_day"]
            ),
            "purchase_month": int(
                request.form["purchase_month"]
            ),
            "dispatch_days": float(
                request.form["dispatch_days"]
            )
        }])

        # Predict delivery delay
        result = delay_model.predict(input_data)[0]

        # Calculate delay probability
        probability = round(
            delay_model.predict_proba(input_data)[0][1] * 100,
            2
        )

        if result == 1:
            prediction = "Likely to be Delayed"
        else:
            prediction = "Likely to be On Time"

    return render_template(
        "predict.html",
        prediction=prediction,
        probability=probability
    )


# ==========================================
# 3. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
