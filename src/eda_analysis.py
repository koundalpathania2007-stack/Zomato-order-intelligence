"""
Part A: Exploratory Data Analysis (EDA)
Author: Parikshit Koundal
Project: Zomato Order Intelligence Platform
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def run_eda():
    print("[1/4] Loading cleaned dataset...")
    df = pd.read_csv("data/orders_cleaned.csv")
    df["order_ts"] = pd.to_datetime(df["order_ts"])
    
    os.makedirs("reports", exist_ok=True)
    
    # 1. Key Metrics Calculation
    print("[2/4] Computing core business metrics...")
    total_orders = len(df)
    overall_cancel_rate = df["cancelled"].mean() * 100
    
    # Detect ETA column safely
    eta_col = next((c for c in ["delivery_time_min", "eta", "delivery_time"] if c in df.columns), None)
    avg_eta = df[eta_col].mean() if eta_col else 0.0
    
    # Detect Order Value column safely
    val_col = next((c for c in ["order_value_inr", "order_value", "amount"] if c in df.columns), None)
    avg_order_value = df[val_col].mean() if val_col else 0.0
    
    # Group aggregations
    weather_cancel = df.groupby("weather")["cancelled"].mean() * 100 if "weather" in df.columns else pd.Series(dtype=float)
    city_cancel = df.groupby("city")["cancelled"].mean() * 100 if "city" in df.columns else pd.Series(dtype=float)
    
    # Auto-detect Payment column
    pay_col = next((c for c in df.columns if "pay" in c.lower()), None)
    pay_cancel = df.groupby(pay_col)["cancelled"].mean() * 100 if pay_col else pd.Series(dtype=float)
    
    # Auto-detect or compute Peak Hour column (19:00 - 21:59)
    peak_col = next((c for c in ["is_peak_hour", "peak_hour", "peak"] if c in df.columns), None)
    if not peak_col:
        df["is_peak_hour"] = ((df["order_ts"].dt.hour >= 19) & (df["order_ts"].dt.hour <= 21)).astype(int)
        peak_col = "is_peak_hour"
    peak_cancel = df.groupby(peak_col)["cancelled"].mean() * 100
    
    # 2. Generate Visualizations
    print("[3/4] Generating and saving charts...")
    plt.figure(figsize=(10, 5))
    
    # Chart 1: Cancellation Rate by Weather
    plt.subplot(1, 2, 1)
    if not weather_cancel.empty:
        weather_cancel.plot(kind="bar", color="#ff4b4b", edgecolor="black")
        plt.title("Cancellation Rate by Weather Condition (%)")
        plt.ylabel("Cancellation Rate (%)")
        plt.xticks(rotation=45)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
    
    # Chart 2: ETA vs Distance
    plt.subplot(1, 2, 2)
    dist_col = next((c for c in ["distance_km", "distance"] if c in df.columns), None)
    if dist_col and eta_col:
        sample_df = df.sample(min(1000, len(df)), random_state=2026)
        plt.scatter(sample_df[dist_col], sample_df[eta_col], alpha=0.3, color="#1e88e5")
        plt.title("Delivery ETA vs Distance (km)")
        plt.xlabel("Distance (km)")
        plt.ylabel("Delivery Time (min)")
        plt.grid(True, linestyle="--", alpha=0.7)
    
    plt.tight_layout()
    chart_path = "reports/eda_visualizations.png"
    plt.savefig(chart_path, dpi=200)
    plt.close()
    
    # 3. Write Markdown Report
    print("[4/4] Writing EDA summary report...")
    report_path = "reports/eda_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Part A: Exploratory Data Analysis (EDA) Report\n\n")
        f.write("## 1. High-Level Summary\n")
        f.write(f"- **Total Clean Orders Analyzed:** {total_orders:,}\n")
        f.write(f"- **Overall Cancellation Rate:** {overall_cancel_rate:.2f}%\n")
        f.write(f"- **Average Delivery ETA:** {avg_eta:.1f} minutes\n")
        f.write(f"- **Average Order Value:** ₹{avg_order_value:.2f}\n\n")
        
        f.write("## 2. Cancellation Drivers\n\n")
        if not weather_cancel.empty:
            f.write("### Weather Impact\n")
            f.write("| Weather Condition | Cancellation Rate (%) |\n")
            f.write("| :--- | :--- |\n")
            for w, r in weather_cancel.items():
                f.write(f"| {str(w).capitalize()} | {r:.2f}% |\n")
            f.write("\n")
        
        if not city_cancel.empty:
            f.write("### City Breakdown\n")
            f.write("| City | Cancellation Rate (%) |\n")
            f.write("| :--- | :--- |\n")
            for c, r in city_cancel.items():
                f.write(f"| {c} | {r:.2f}% |\n")
            f.write("\n")
        
        f.write("### Peak Hour & Payment Insights\n")
        f.write(f"- **Peak Hour Cancellation Rate:** {peak_cancel.get(1, 0):.2f}% vs Non-Peak: {peak_cancel.get(0, 0):.2f}%\n")
        if not pay_cancel.empty:
            f.write(f"- **Payment Method Breakdown (`{pay_col}`):**\n")
            for p_method, p_rate in pay_cancel.items():
                f.write(f"  - {str(p_method).upper()}: {p_rate:.2f}%\n")
        f.write("\n")
        
        f.write("## 3. Visual Artifacts\n")
        f.write(f"Key diagnostic plots saved at: `{chart_path}`\n")
        
    print("EDA successfully completed!")
    print(f"- Chart saved at: {chart_path}")
    print(f"- Report written at: {report_path}")

if __name__ == "__main__":
    run_eda()
