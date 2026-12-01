
import pandas as pd
import sqlite3
import os
import re


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
SQL_DIR = os.path.join(BASE_DIR, "sql")

DB_PATH = os.path.join(BASE_DIR, "data", "tataplay.db")
SQL_FILE = os.path.join(SQL_DIR, "queries.sql")

#LOAD CLEANED CSV FILES

subscribers = pd.read_csv(
    os.path.join(CLEAN_DIR, "subscribers.csv")
)

recharges = pd.read_csv(
    os.path.join(CLEAN_DIR, "recharges.csv")
)

plans = pd.read_csv(
    os.path.join(CLEAN_DIR, "plans.csv")
)

print("Cleaned datasets loaded successfully.")

print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)
print("Plans:", plans.shape)

# CREATE SQLITE DATABASE AND TABLES

connection = sqlite3.connect(DB_PATH)

subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

print("\nSQLite database created successfully.")
print("Database location:", DB_PATH)

#LOAD SQL QUERIES FROM FILE


# --------------------------------------------------
# 4. LOAD SQL QUERIES FROM FILE
# --------------------------------------------------

with open(SQL_FILE, "r", encoding="utf-8") as file:
    sql_content = file.read()

queries = {}

# Split SQL file using query markers
query_parts = re.split(
    r"--\s*QUERY:\s*(Q[1-4])",
    sql_content,
    flags=re.IGNORECASE
)

for i in range(1, len(query_parts), 2):

    query_name = query_parts[i].strip().upper()
    query_text = query_parts[i + 1].strip()

    if query_text:
        queries[query_name] = query_text

print("\nQueries loaded:", list(queries.keys()))

# Verify all four queries exist
required_queries = ["Q1", "Q2", "Q3", "Q4"]

for query_name in required_queries:
    if query_name not in queries:
        raise ValueError(
            f"{query_name} not found in sql/queries.sql. "
            "Check the query markers."
        )

# Confirm Premium plan using Pandas groupby
successful_recharges = recharges[
    recharges["status"].astype(str).str.strip().str.lower()
    == "success"
].copy()

pandas_q1 = (
    successful_recharges
    .merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="subscriber_id",
        how="inner"
    )
    .merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id",
        how="inner"
    )
    .groupby("plan_name")
    .agg(
        total_revenue=("amount_inr", "sum"),
        average_recharge=("amount_inr", "mean"),
        unique_subscribers=("subscriber_id", "nunique")
    )
    .reset_index()
)

pandas_q1["average_recharge"] = (
    pandas_q1["average_recharge"].round(2)
)

premium_check = pandas_q1[
    pandas_q1["plan_name"] == "Premium"
]

print("\nPandas groupby verification - Premium:")
print(premium_check.to_string(index=False))

# Q2 - SUBSCRIBERS WHO NEVER SUCCESSFULLY RECHARGED

print("\n" + "=" * 65)
print("Q2 - SUBSCRIBERS WHO NEVER SUCCESSFULLY RECHARGED")
print("=" * 65)

q2_result = pd.read_sql_query(
    queries["Q2"],
    connection
)

print("Subscribers who never successfully recharged:",
      len(q2_result))

zero_tenure_count = (
    q2_result["tenure_months"] == 0
).sum()

print("Subscribers with zero tenure:", zero_tenure_count)

# Q3 - RANKING WITHIN EACH CITY

print("\n" + "=" * 65)
print("Q3 - RANKING WITHIN EACH CITY")
print("=" * 65)

q3_result = pd.read_sql_query(
    queries["Q3"],
    connection
)

# Number of subscribers with RANK() = 1 in each city
rank_one_counts = (
    q3_result[q3_result["rank_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
    .reset_index(name="rank_1_subscribers")
)

print("\nSubscribers with RANK() = 1 by city:")
print(rank_one_counts.to_string(index=False))


# ROW_NUMBER() = 1 count in each city
row_number_one_counts = (
    q3_result[q3_result["row_number_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print("\nSubscribers with ROW_NUMBER() = 1 by city:")
print(row_number_one_counts.to_string())


# Kolkata first four rows
kolkata_top_four = (
    q3_result[
        q3_result["city"] == "Kolkata"
    ]
    .sort_values("row_number_position")
    .head(4)
)

print("\nKolkata - First four rows:")
print(kolkata_top_four.to_string(index=False))

# Q4 - RUNNING TOTAL

print("\n" + "=" * 65)
print("Q4 - RUNNING TOTAL FOR TP00010")
print("=" * 65)

q4_result = pd.read_sql_query(
    queries["Q4"],
    connection
)

print(q4_result.to_string(index=False))

print("\nNumber of successful recharges:",
      len(q4_result))

if not q4_result.empty:
    print(
        "Final running total:",
        q4_result["running_total"].iloc[-1]
    )

# CLOSE DATABASE CONNECTION

connection.close()

print("\nAll four SQL queries executed successfully.")
