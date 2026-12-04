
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

# remove duplicate rows based on all columns based on the requirement to ensure that 
# each recharge record is unique and to avoid any potential issues with data integrity or 
# analysis that may arise from having duplicate records in the dataset.

original_rows = len(recharges)

recharges = recharges.drop_duplicates().copy()

duplicates_removed = original_rows - len(recharges)

print("\nDuplicate rows removed:", duplicates_removed)
print("Rows after duplicate removal:", len(recharges))

# remove rows with unknown subscriber IDs based on the requirement to ensure that

valid_subscriber_ids = set(subscribers["subscriber_id"])

unknown_subscribers = ~recharges["subscriber_id"].isin(
    valid_subscriber_ids
)

unknown_rows_removed = unknown_subscribers.sum()

recharges = recharges.loc[~unknown_subscribers].copy()

print("\nUnknown subscriber rows removed:", unknown_rows_removed)
print("Rows after removing unknown subscribers:", len(recharges))

# lowercase and strip whitespace from the status column to standardize the values for analysis 
# and reporting, ensuring that variations in capitalization or leading/trailing spaces 
# do not affect the interpretation of the data.

recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

print("\nStandardised status counts:")
print(recharges["status"].value_counts().to_string())

# convert the amount_inr column to numeric, coercing errors to NaN, to ensure that the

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

# parsing the recharge_date column to datetime format, coercing errors to NaT, 
# to ensure that the dates are in a consistent format for analysis and reporting, 
# and to handle any invalid date entries gracefully.

original_date = recharges["recharge_date"].copy()

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

invalid_dates = recharges["recharge_date"].isna().sum()

print("\nInvalid dates after parsing:", invalid_dates)

# recharges_cleaning.py is a script that performs data cleaning and preprocessing on recharge data. It removes duplicate rows, filters out unknown subscriber IDs, standardizes the status column, converts the amount_inr column to numeric, and parses the recharge_date column to datetime format. The cleaned data is then saved to CSV files for further analysis or modeling.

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

# saving the cleaned subscribers and recharges data to CSV files in the clean directory for further analysis or modeling.

subscriber_output = os.path.join(
    CLEAN_DIR,
    "subscribers.csv"
)

subscribers.to_csv(subscriber_output, index=False)

# Saving the cleaned recharges data to a CSV file in the clean directory for further analysis or modeling.

recharge_output = os.path.join(
    CLEAN_DIR,
    "recharges.csv"
)

recharges.to_csv(recharge_output, index=False)

# copying the plans table without applying any cleaning rules, as it is assumed to be clean and does not require any modifications. The plans data is saved to a CSV file in the clean directory for further analysis or modeling.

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
