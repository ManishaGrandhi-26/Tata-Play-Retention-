import pandas as pd

# ==================================
# 1. LOAD DATASETS
# ==================================

subscribers = pd.read_csv("subscribers.csv")
recharges = pd.read_csv("recharges.csv")


# ==================================
# 2. AUDIT FUNCTION
# ==================================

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


# ==================================
# 3. CALL AUDIT FUNCTION
# ==================================

audit_data(subscribers, "Subscribers")
audit_data(recharges, "Recharges")


# ==================================
# 4. CLEAN SUBSCRIBERS
# ==================================

# We will add subscriber cleaning code here.


# ==================================
# 5. CLEAN RECHARGES
# ==================================

# We will add recharge cleaning code here.