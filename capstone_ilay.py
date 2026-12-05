"""
ISM2411 Capstone — Shipments Analysis
Author: Ilay Bracha
Date: December 5, 2026

Business Questions:
1. Which carrier is late most often, and is the cheapest carrier worth it?
2. Which warehouse ships late most, and in which months?
3. How much freight did on-time guarantees refund?
4. Which warehouse has the highest average order value, and what is driving it — more orders or higher per-order spend?

AI Disclosure: I used ChatGPT to help me with Pandas and Matplotlib, fix errors in my code, and check the project instructions to make sure I didn't miss any requirements.
Since English is not my first language, I also used it to help me with my English.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. LOAD
DATA_FILE = "data/capstone_shipments.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data quality issues:
# 1. The money values are strings instead of numbers.
# 2. Some columns have missing values.
# 3. Some values in the Units column are too high or too low.
# 4. Some dates are incorrect or in different formats.
# 5. There are duplicate rows.
# 6. Some carrier names are incorrect.
# 7. Column names have spaces and capital letters.
# 8. Some freight costs are negative because of refunds.

# 2. CLEAN
# Standardize column names
# This makes the column names easier to use.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove outliers in the Units column
# These values are not realistic for a shipment.
df = df[df["units"] != 9999]
df = df[df["units"] != 0]

# Remove duplicate rows
# We don't want to count the same shipment twice.
df = df.drop_duplicates()

# Convert dates from strings to datetime
# Some dates are written in different formats.
df["ship_date"] = pd.to_datetime(df["ship_date"], format="mixed", errors="coerce")

# Remove rows with missing Ship Date or Warehouse
# because they are important for the analysis
df = df.dropna(subset=["ship_date", "warehouse"])

# Fill missing Actual Days values with the mean
# Fill missing Actual Days with the mean because we don't want to remove these shipments.
# The missing values are estimated, not the real delivery times.
df["actual_days"] = df["actual_days"].fillna(df["actual_days"].mean())

print(df.isnull().sum())

# Convert Freight Cost and Order Value from strings to numbers
# We need numbers to calculate totals and averages.
df["freight_cost"] = df["freight_cost"].str.lower().str.replace(",", "")
df["freight_cost"] = df["freight_cost"].str.lower().str.replace("$", "").astype(float)
df["order_value"] = df["order_value"].str.lower().str.replace(",", "")
df["order_value"] = df["order_value"].str.lower().str.replace("$", "").astype(float)

# Fix carrier names
# We don't want to count the same carrier as different carriers.
df["carrier"] = df["carrier"].str.strip().str.title()

df["carrier"] = df["carrier"].replace(
    {"Costal Express": "Coastal Express", "Gulf  Parcel": "Gulf Parcel"})

print(df["carrier"].value_counts())

# Check negative money values
# Keep negative freight costs because they represent refunds
print(df[df["freight_cost"] < 0])
print(df[df["order_value"] < 0])

print("Clean shape:", df.shape)
print(df.describe())

# 3. DERIVED COLUMNS
# Create a month column
df["month"] = df["ship_date"].dt.month

# Check if a shipment was late
df["late"] = df["promised_days"] < df["actual_days"]

print(df.head())

# 4. DESCRIPTIVE SUMMARY
print("\nDescriptive stats (clean):")
print(df.describe())

# 5. Business question 1:
# Which carrier is late most often, and is the cheapest carrier worth it?

print(df.groupby("carrier")["late"].sum())
print(df.groupby("carrier")["freight_cost"].sum())

# Calculate the late delivery percentage
print(df.groupby("carrier")["late"].mean() * 100)

# Calculate the average freight cost
print(df.groupby("carrier")["freight_cost"].mean())

late_percentage = df.groupby("carrier")["late"].mean() * 100

late_percentage.plot(kind="bar")

plt.title("Late Delivery Percentage by Carrier")
plt.xlabel("carrier")
plt.ylabel("Late Deliveries (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/question1.png", dpi=150, bbox_inches="tight")
plt.show()
# Gulf Parcel is late the most (39.63%), while Swift Line Freight has the lowest average net cost ($45.67). I think Swift Line Freight is worth using, but it may not be the best option

# 6. Business question 2:
# Which warehouse ships late most, and in which months?
# Count late shipments by warehouse
print(df.groupby("warehouse")["late"].sum())

# Filter shipments from Dallas
Dallas = df[df["warehouse"] == "Dallas"]

# Count late shipments in Dallas by month
Dallas_month = Dallas.groupby("month")["late"].sum()

print(Dallas_month)

Dallas_month.plot(kind="bar")

plt.title("Late Shipments in Dallas by Month")
plt.xlabel("Month")
plt.ylabel("Number of Late Shipments")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/question2.png", dpi=150, bbox_inches="tight")
plt.show()
# Dallas is the warehouse with the most late packages (319), and December is the month with the most late packages in Dallas (54)

# 7. Business question 3:
# How much freight did on-time guarantees refund?
# Check negative freight costs
refunds = df[df["freight_cost"] < 0]

total_refunds = abs(refunds["freight_cost"].sum())
print(round(total_refunds, 2))

# Calculate refunds by carrier
refunds_by_carrier = refunds.groupby("carrier")["freight_cost"].sum().abs()

print(refunds_by_carrier)

refunds_by_carrier.plot(kind="bar")

plt.title("Freight Refunds by Carrier")
plt.xlabel("carrier")
plt.ylabel("Total Refunds ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/question3.png", dpi=150, bbox_inches="tight")
plt.show()
# The total amount of money refunded is $20,427.04

# 8. Business question 4:
# Which warehouse has the highest average order value, and what is driving it — more orders or higher per-order spend?
# Calculate the average order value by warehouse
print(df.groupby("warehouse")["order_value"].mean())

# Count shipments by warehouse
print(df.groupby("warehouse")["order_value"].count())

# Calculate the total order value by warehouse
print(df.groupby("warehouse")["order_value"].sum())

average_order_value = df.groupby("warehouse")["order_value"].mean()

average_order_value.plot(kind="bar")

plt.title("Average Order Value by Warehouse")
plt.xlabel("warehouse")
plt.ylabel("Average Order Value ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/question4.png", dpi=150, bbox_inches="tight")
plt.show()
# Tampa has the highest average order value ($1,850.14), and the total value is also the highest because Tampa has more shipments and a higher value per order

# 9. Save clean data
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")