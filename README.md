**Part-A**
subscribers audit results
========== Subscribers AUDIT ==========
Shape: (2415, 17)

Data Types:
subscriber_id                  str
city                           str
plan_id                        str
tenure_months                int64
age                        float64
payment_mode                   str
auto_renew                     str
add_on_count                 int64
monthly_recharge_inr         int64
hours_watched_per_week     float64
hd_hours_per_week          float64
sports_hours_per_week      float64
channels_watched             int64
support_calls_90d            int64
closure_request_logged         str
next_cycle_recharge_inr    float64
churned                      int64
dtype: object

Missing Values:
subscriber_id                0
city                         0
plan_id                      0
tenure_months                0
age                         99
payment_mode               116
auto_renew                   0
add_on_count                 0
monthly_recharge_inr         0
hours_watched_per_week       0
hd_hours_per_week            0
sports_hours_per_week        0
channels_watched             0
support_calls_90d            0
closure_request_logged       0
next_cycle_recharge_inr    516
churned                      0
dtype: int64

Missing Percentage:
subscriber_id               0.00
city                        0.00
plan_id                     0.00
tenure_months               0.00
age                         4.10
payment_mode                4.80
auto_renew                  0.00
add_on_count                0.00
monthly_recharge_inr        0.00
hours_watched_per_week      0.00
hd_hours_per_week           0.00
sports_hours_per_week       0.00
channels_watched            0.00
support_calls_90d           0.00
closure_request_logged      0.00
next_cycle_recharge_inr    21.37
churned                     0.00
dtype: float64

Exact Duplicates:
15
Distinct subscriber IDs: 2400
Blank age: 99
Age values outside 10-100: 6
Blank payment mode: 116
Distinct raw city spellings: 22
Distinct raw auto_renew spellings: 6
Blank next cycle recharge: 516

Recharges audit report

Shape: (13055, 6)

Data Types:
recharge_id      str
subscriber_id    str
recharge_date    str
amount_inr       str
status           str
channel          str
dtype: object

Missing Values:
recharge_id      0
subscriber_id    0
recharge_date    0
amount_inr       0
status           0
channel          0
dtype: int64

Missing Percentage:
recharge_id      0.0
subscriber_id    0.0
recharge_date    0.0
amount_inr       0.0
status           0.0
channel          0.0
dtype: float64

Exact Duplicates:
60

RECHARGE REFERENCE CHECKS
Distinct recharge IDs: 12995
Amount values that are not plain numbers: 366
Distinct raw status spellings: 6
Rows with unknown subscriber IDs: 10


SQL Output
-------------
Query-1

plan_name  total_revenue  average_recharge  unique_subscribers
  Premium      1471199.0            860.35                 339
  
Query-2

An INNER JOIN returns only records that have matching rows in both tables. These 76 subscribers have no successful recharge records, so they would be excluded from the result.

A LEFT JOIN keeps all subscribers from the subscribers table, including those without successful recharges, and shows NULL for the missing recharge details

Subscribers who never successfully recharged: 76
Subscribers with zero tenure: 68

Query-3

     city  rank_1_subscribers
Bengaluru                  10
  Chennai                  10
    Delhi                   5
Hyderabad                   5
  Kolkata                   2
   Mumbai                   6
     Pune                   4

Query-4

subscriber_id recharge_id recharge_date  amount_inr  running_total
      TP00010     R000053    2025-10-15       498.0          498.0
      TP00010     R000055    2025-12-15       498.0          996.0
      TP00010     R000056    2026-01-15       498.0         1494.0
      TP00010     R000057    2026-02-15       498.0         1992.0
      TP00010     R000058    2026-03-13       498.0         2490.0

Number of successful recharges: 5
Final running total: 2490.0

**Part-B**
Framing question	                                               Answer
1. What decision does the prediction drive?	                    The prediction helps the retention team identify subscribers                                                                 who are likely to churn in April 2026 so that they can                                                                       prioritize proactive retention efforts.
   
2. Who acts on the prediction, and what do they do differently? The retention team uses churn predictions to prioritize                                                                      high-risk subscribers, contact them, understand their                                                                        concerns,and offer suitable retention deals where                                                                            appropriate.
   
3. What is the exact target column?	                            churned — the column indicating whether a subscriber churned                                                                 in April 2026.
   
4. Is the target a number, a category, or absent?	              It is a binary categorical target with two classes: 1                                                                        (churned) and 0 (not churned).
   
5. What does a wrong prediction cost?	                          False Negative: Missing a subscriber who actually leaves                                                                     costs INR 1,200 in lost revenue. False Positive: Offering a                                                                  retention deal to a subscriber who would have stayed costs                                                                   INR 300.

The target dataset is imbalanced because only 21.42% of subscribers churned, while 78.58% did not churn. Therefore, accuracy alone is not a sufficient evaluation metric. The model should also be evaluated using precision, recall, F1-score, and a confusion matrix.

Since missing an actual churner costs INR 1,200, compared with INR 300 for an unnecessary retention offer, the business should pay particular attention to identifying actual churners (recall)
