
import pandas as pd
import os


# loading the required csv files from the respective directories and storing them in pandas dataframes


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")

os.makedirs(CLEAN_DIR, exist_ok=True)

subscribers = pd.read_csv(
    os.path.join(RAW_DIR, "subscribers.csv")
)

print("Original dataset shape:", subscribers.shape)

#  remove duplicate rows based on all columns to ensure that each subscriber record is unique and to avoid any potential issues with data integrity or analysis that may arise from having duplicate records in the dataset.

subscribers = subscribers.drop_duplicates().copy()

print("\nAfter removing exact duplicates:")
print("Shape:", subscribers.shape)


# standardise city names to ensure consistency in the dataset, which is important for accurate analysis and reporting. This involves mapping common variations of city names to a standard format.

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


# standardise auto_renew values to ensure consistency in the dataset, which is important for accurate analysis and reporting. This involves mapping common variations of auto_renew values to a standard format.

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


# handle invalid age values by converting the age column to numeric and setting any values outside the range of 10 to 100 to NaN. This ensures that the age data is clean and within a reasonable range for analysis.

subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

invalid_age = ~subscribers["age"].between(10, 100)

subscribers.loc[invalid_age, "age"] = pd.NA


# reporting the counts of standardized city names, auto_renew values, and missing values in the subscribers dataset to provide an overview of the data quality and distribution of key attributes.
print("\nStandardised City Counts:")

print(
    subscribers["city"]
    .value_counts()
    .to_string()
)




print("\nAuto Renew Counts:")

print(
    subscribers["auto_renew"]
    .value_counts()
    .reindex(["No", "Yes"], fill_value=0)
    .to_string()
)

# reporting the counts of missing values in the age and payment_mode columns of the subscribers dataset to provide an overview of the data quality and identify any potential issues with missing data that may need to be addressed in further analysis or modeling.

print("\nMissing Value Counts:")

print(
    subscribers[
        ["age", "payment_mode"]
    ].isna().sum().to_string()
)

# reporting the churn statistics, including the total number of subscribers, the number of churned subscribers, and the churn percentage. This provides an overview of the churn rate in the dataset, which is important for understanding customer retention and identifying potential areas for improvement in business strategies.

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

# saving the cleaned subscribers data to a CSV file in the clean directory for further analysis or modeling. The cleaned dataset is saved without the index column to ensure a clean and organized output file.

output_file = os.path.join(
    CLEAN_DIR,
    "subscribers.csv"
)

subscribers.to_csv(output_file, index=False)

print("\nCleaned dataset saved successfully:")
print(output_file)

print("\nFinal cleaned dataset shape:", subscribers.shape)
