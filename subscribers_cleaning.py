
import pandas as pd
import os


# LOAD RAW DATA


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")

os.makedirs(CLEAN_DIR, exist_ok=True)

subscribers = pd.read_csv(
    os.path.join(RAW_DIR, "subscribers.csv")
)

print("Original dataset shape:", subscribers.shape)

#  REMOVE EXACT DUPLICATE ROWS

subscribers = subscribers.drop_duplicates().copy()

print("\nAfter removing exact duplicates:")
print("Shape:", subscribers.shape)


# STANDARDISE CITY NAMES

city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}


def standardise_city(city):

    if pd.isna(city):
        return city

    city = str(city).strip().lower()

    if city in city_mapping:
        return city_mapping[city]

    return city.title()


subscribers["city"] = subscribers["city"].apply(
    standardise_city
)


#  STANDARDISE AUTO_RENEW

def standardise_auto_renew(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip().lower()

    if value in ["yes", "y", "true", "1"]:
        return "Yes"

    elif value in ["no", "n", "false", "0"]:
        return "No"

    return pd.NA


subscribers["auto_renew"] = subscribers["auto_renew"].apply(
    standardise_auto_renew
)


# HANDLE INVALID AGE VALUES

subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

invalid_age = ~subscribers["age"].between(10, 100)

subscribers.loc[invalid_age, "age"] = pd.NA


# REPORT CLEANED CITY COUNTS

print("\nStandardised City Counts:")

print(
    subscribers["city"]
    .value_counts()
    .to_string()
)


# REPORT AUTO_RENEW COUNTS

print("\nAuto Renew Counts:")

print(
    subscribers["auto_renew"]
    .value_counts()
    .reindex(["No", "Yes"], fill_value=0)
    .to_string()
)

# REPORT MISSING VALUES

print("\nMissing Value Counts:")

print(
    subscribers[
        ["age", "payment_mode"]
    ].isna().sum().to_string()
)

#REPORT CHURN STATISTICS

churned_count = (
    pd.to_numeric(
        subscribers["churned"],
        errors="coerce"
    ) == 1
).sum()

total_subscribers = len(subscribers)

churn_percentage = (
    churned_count / total_subscribers
) * 100

print("\nChurn Statistics:")
print("Total subscribers:", total_subscribers)
print("Churned subscribers:", churned_count)
print(f"Churn percentage: {churn_percentage:.2f}%")

# SAVE CLEANED DATASET

output_file = os.path.join(
    CLEAN_DIR,
    "subscribers.csv"
)

subscribers.to_csv(output_file, index=False)

print("\nCleaned dataset saved successfully:")
print(output_file)

print("\nFinal cleaned dataset shape:", subscribers.shape)
