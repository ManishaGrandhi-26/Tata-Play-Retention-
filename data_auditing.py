import pandas as pd


# loading the required csv files from the respective directories and storing them in pandas dataframes


subscribers = pd.read_csv(
    "D:/impdocs/tata-play-retention/data/raw/subscribers.csv"
)
recharges = pd.read_csv(
    "D:/impdocs/tata-play-retention/data/raw/recharges.csv"
)




#  audit function to check the shape, data types, missing values, and duplicates in the dataframes which is main step in data preprocessing and cleaning 
# to ensure that the data is in a suitable format for analysis and modeling.
#  This function will help identify any issues with the data that need to be addressed before proceeding with further analysis or modeling.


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



# calling the audit_data function for both subscribers and recharges dataframes to perform the data auditing process and print the results for each dataframe. This will help in understanding the quality of the data and identifying any potential issues that need to be addressed before further analysis or modeling.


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

