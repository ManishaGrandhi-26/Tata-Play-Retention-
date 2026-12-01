import pandas as pd


# LOAD DATASETS


subscribers = pd.read_csv(
    "D:/impdocs/tata-play-retention/data/raw/subscribers.csv"
)
recharges = pd.read_csv(
    "D:/impdocs/tata-play-retention/data/raw/recharges.csv"
)




#  AUDIT FUNCTION


def audit_data(df, name):

    print(f"\n========== {name} AUDIT ==========")

    print("Shape:", df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nMissing Percentage:")
    print((df.isnull().mean() * 100).round(2))

    print("\nExact Duplicates:")
    print(df.duplicated().sum())



#  CALL AUDIT FUNCTION


audit_data(subscribers, "Subscribers")


#print("\nSUBSCRIBER REFERENCE CHECKS")

print(
    "Distinct subscriber IDs:",
    subscribers["subscriber_id"].nunique()
)

print(
    "Blank age:",
    subscribers["age"].isna().sum()
)

# Convert age temporarily to numeric for validation
age_numeric = pd.to_numeric(subscribers["age"], errors="coerce")

invalid_age = (
    age_numeric.notna()
    & ~age_numeric.between(10, 100)
)

print("Age values outside 10-100:", invalid_age.sum())

print(
    "Blank payment mode:",
    subscribers["payment_mode"].isna().sum()
)

print(
    "Distinct raw city spellings:",
    subscribers["city"].nunique()
)

print(
    "Distinct raw auto_renew spellings:",
    subscribers["auto_renew"].nunique()
)

print(
    "Blank next cycle recharge:",
    subscribers["next_cycle_recharge_inr"].isna().sum()
)

audit_data(recharges, "Recharges")

print("\nRECHARGE REFERENCE CHECKS")

print(
    "Distinct recharge IDs:",
    recharges["recharge_id"].nunique()
)

# Check amount values that are not plain numbers
amount_numeric = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

invalid_amount = (
    recharges["amount_inr"].notna()
    & amount_numeric.isna()
)

print(
    "Amount values that are not plain numbers:",
    invalid_amount.sum()
)

print(
    "Distinct raw status spellings:",
    recharges["status"].nunique()
)

# Check subscriber IDs missing from subscribers dataset
unknown_subscribers = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print(
    "Rows with unknown subscriber IDs:",
    unknown_subscribers.sum()
)


print("\n" + "=" * 65)
print("RAW DATA AUDIT COMPLETED")
print("=" * 65)

