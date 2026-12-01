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
