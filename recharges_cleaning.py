
import pandas as pd
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")

os.makedirs(CLEAN_DIR, exist_ok=True)

# Load raw recharge data
recharges = pd.read_csv(
    os.path.join(RAW_DIR, "recharges.csv")
)

# Load previously cleaned subscriber data
# Update this path if your cleaned subscriber file
# is saved in a different location.
subscribers = pd.read_csv(
    os.path.join(BASE_DIR, "data", "clean", "subscribers.csv")
)

print("Original recharge shape:", recharges.shape)

# REMOVE EXACT DUPLICATE ROWS

original_rows = len(recharges)

recharges = recharges.drop_duplicates().copy()

duplicates_removed = original_rows - len(recharges)

print("\nDuplicate rows removed:", duplicates_removed)
print("Rows after duplicate removal:", len(recharges))

#REMOVE UNKNOWN SUBSCRIBERS

valid_subscriber_ids = set(subscribers["subscriber_id"])

unknown_subscribers = ~recharges["subscriber_id"].isin(
    valid_subscriber_ids
)

unknown_rows_removed = unknown_subscribers.sum()

recharges = recharges.loc[~unknown_subscribers].copy()

print("\nUnknown subscriber rows removed:", unknown_rows_removed)
print("Rows after removing unknown subscribers:", len(recharges))

# LOWERCASE RECHARGE STATUS

recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

print("\nStandardised status counts:")
print(recharges["status"].value_counts().to_string())

# CONVERT AMOUNT TO NUMERIC

original_amount = recharges["amount_inr"].copy()

numeric_amount = pd.to_numeric(
    original_amount,
    errors="coerce"
)

# Identify amounts that contain text instead of numbers
invalid_amount = original_amount.notna() & numeric_amount.isna()

# Count amounts requiring reconstruction
amounts_rebuilt = invalid_amount.sum()

# Create subscriber ID to monthly recharge mapping
monthly_recharge_mapping = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Find the corresponding subscriber recharge amount
replacement_amounts = recharges["subscriber_id"].map(
    monthly_recharge_mapping
)

# Replace invalid amounts with subscriber monthly recharge
numeric_amount.loc[invalid_amount] = replacement_amounts.loc[
    invalid_amount
]

recharges["amount_inr"] = numeric_amount

print("\nAmounts rebuilt:", amounts_rebuilt)

# Check if any amount could not be rebuilt
remaining_missing_amounts = recharges["amount_inr"].isna().sum()

print("Remaining missing amounts:", remaining_missing_amounts)

#PARSE RECHARGE DATE

original_date = recharges["recharge_date"].copy()

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

invalid_dates = recharges["recharge_date"].isna().sum()

print("\nInvalid dates after parsing:", invalid_dates)

# SUCCESSFUL RECHARGE STATISTICS

print("\nFinal status counts:")
print(
    recharges["status"]
    .value_counts()
    .reindex(["success", "failed", "pending"], fill_value=0)
    .to_string()
)

successful_recharges = recharges[
    recharges["status"] == "success"
]

total_successful_amount = successful_recharges[
    "amount_inr"
].sum()

print("\nSuccessful recharge statistics:")
print("Successful recharge count:", len(successful_recharges))

print(
    "Total successful recharge amount: INR",
    f"{total_successful_amount:,.0f}"
)

#SAVE CLEANED SUBSCRIBER DATA

subscriber_output = os.path.join(
    CLEAN_DIR,
    "subscribers.csv"
)

subscribers.to_csv(subscriber_output, index=False)

# SAVE CLEANED RECHARGE DATA

recharge_output = os.path.join(
    CLEAN_DIR,
    "recharges.csv"
)

recharges.to_csv(recharge_output, index=False)

#COPY PLANS DATA WITHOUT CHANGES

plans_input = os.path.join(
    RAW_DIR,
    "plans.csv"
)

plans_output = os.path.join(
    CLEAN_DIR,
    "plans.csv"
)

plans = pd.read_csv(plans_input)

# Copy the plans table without applying cleaning rules
plans.to_csv(plans_output, index=False)

# FINAL SUMMARY

print("\n" + "=" * 60)
print("RECHARGE DATA CLEANING SUMMARY")
print("=" * 60)

print("Duplicate rows removed:", duplicates_removed)
print("Unknown subscriber rows removed:", unknown_rows_removed)
print("Final recharge rows:", len(recharges))
print("Amounts rebuilt:", amounts_rebuilt)
print("Invalid dates:", invalid_dates)

print("\nSaved files:")
print(subscriber_output)
print(recharge_output)
print(plans_output)

print("\nRecharge cleaning completed successfully.")
