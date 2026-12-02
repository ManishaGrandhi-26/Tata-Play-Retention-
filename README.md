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

Subscribers shape: (2400, 17)
Recharges shape: (12985, 6)

RECHARGE FEATURE CHECK
Missing recency_days: 76
Expected missing recency_days: 76

MODELLING TABLE
Rows: 2400
Churners: 514
Churn percentage: 21.42

DATA SPLIT
Training | Rows: 1440 | Churners: 308
Validation | Rows: 480 | Churners: 103
Test | Rows: 480 | Churners: 103

RANDOM FOREST WITH LEAKAGE
Accuracy: 0.983
Churn F1: 0.961

RANDOM FOREST WITHOUT LEAKAGE
Accuracy: 0.823
Churn F1: 0.514

PREPROCESSING RESULTS
Output columns: 31
Learned median age: 38.0
Scaler mean tenure_months: 22.65
Full-data mean tenure_months: 22.46
Training missing values: 0
Validation missing values: 0
Test missing values: 0

MAJORITY CLASS BASELINE
Accuracy: 0.785
Churn F1: 0.0

LOGISTIC REGRESSION
Validation accuracy: 0.833
Validation precision: 0.646
Validation recall: 0.495
Validation churn F1: 0.56

UNRESTRICTED DECISION TREE
Training accuracy: 1.0
Validation churn F1: 0.459

DEFAULT RANDOM FOREST
Training accuracy: 1.0
Validation churn F1: 0.514

DECISION TREE DEPTH RESULTS
 max_depth  training_accuracy  validation_churn_f1
         1              0.815                0.434
         2              0.832                0.413
         3              0.839                0.408
         4              0.844                0.422
         5              0.862                0.529
         6              0.883                0.545
         7              0.908                0.488
         8              0.924                0.489
         9              0.944                0.468
        10              0.957                0.440

LOGISTIC REGRESSION GRID SEARCH
Combinations: 5
Model fits: 25
Best parameters: {'classifier__C': 100}
Best mean CV F1: 0.507
CV F1 standard deviation: 0.035

RANDOM FOREST GRID SEARCH
Combinations: 45
Model fits: 225
Best parameters: {'classifier__max_depth': 8, 'classifier__max_features': 5, 'classifier__n_estimators': 100}
Best mean CV F1: 0.439
CV F1 standard deviation: 0.061

LOGISTIC REGRESSION VALIDATION COST CURVE
 tn  fp  fn  tp   cost  threshold
199 178  10  93  65400       0.10
241 136  17  86  61200       0.15
265 112  19  84  56400       0.20
287  90  28  75  60600       0.25
300  77  32  71  61500       0.30
313  64  36  67  62400       0.35
328  49  41  62  63900       0.40
339  38  46  57  66600       0.45
348  29  53  50  72300       0.50
354  23  57  46  75300       0.55
360  17  62  41  79500       0.60
365  12  64  39  80400       0.65
367  10  69  34  85800       0.70
370   7  72  31  88500       0.75
375   2  76  27  91800       0.80
377   0  82  21  98400       0.85
377   0  91  12 109200       0.90
Best threshold: 0.2
Minimum validation cost: INR 56400

RANDOM FOREST VALIDATION COST CURVE
 tn  fp  fn  tp   cost  threshold
141 236   5  98  76800       0.10
209 168  11  92  63600       0.15
251 126  15  88  55800       0.20
284  93  22  81  54300       0.25
308  69  27  76  53100       0.30
325  52  36  67  58800       0.35
339  38  39  64  58200       0.40
349  28  48  55  66000       0.45
361  16  59  44  75600       0.50
366  11  72  31  89700       0.55
374   3  83  20 100500       0.60
376   1  89  14 107100       0.65
377   0  91  12 109200       0.70
377   0  99   4 118800       0.75
377   0 102   1 122400       0.80
377   0 102   1 122400       0.85
377   0 103   0 123600       0.90
Best threshold: 0.3
Minimum validation cost: INR 53100

TUNED LOGISTIC REGRESSION
Threshold: 0.2
TN / FP / FN / TP: 275 / 102 / 17 / 86
Precision: 0.457
Recall: 0.835
F1: 0.591
Total cost: INR 51000

TUNED RANDOM FOREST
Threshold: 0.3
TN / FP / FN / TP: 310 / 67 / 29 / 74
Precision: 0.525
Recall: 0.718
F1: 0.607
Total cost: INR 54900

REFERENCE POLICIES
Test churners: 103
Test non-churners: 377
No-action cost: INR 123600
Offer-everybody cost: INR 113100

SELECTED MODEL
Model: Random Forest
Selected using validation cost.
Validation cost: INR 53100
Selected threshold: 0.3

FINAL TEST REQUIREMENT CHECK
Test cost <= 60% of no-action cost: True
Test recall >= 0.55: True
Test F1 >= 0.50: True

TOP FIVE RANDOM FOREST FEATURES
               feature  importance
num__support_calls_90d      0.1961
     num__recency_days      0.0906
    num__tenure_months      0.0818
     num__n_success_6m      0.0786
num__hd_hours_per_week      0.0668

LOGISTIC REGRESSION COEFFICIENTS
               feature  coefficient
num__support_calls_90d       1.0747
           feature  coefficient
num__tenure_months      -0.5112
         feature  coefficient
num__n_failed_6m       0.2111

MODEL SAVED
D:\impdocs\tata-play-retention\outputs\churn_model.joblib
D:\impdocs\tata-play-retention\outputs\churn_threshold.txt
Original and reloaded probabilities identical: True
Original and reloaded predictions identical: True

TEST SCORES EXPORTED
File: D:\impdocs\tata-play-retention\outputs\test_scores.csv
Rows: 480
Columns: ['subscriber_id', 'churn_probability', 'churned']
  subscriber_id  churn_probability  churned
0       TP02319           0.053717        0
1       TP00393           0.121005        0
2       TP01980           0.137223        0
3       TP00432           0.080790        0
4       TP01395           0.227682        0

**Part-C**
Collinearity: The viewing-related variables are highly correlated, meaning they contain overlapping information. This can make individual Linear Regression coefficients unstable even when overall predictions remain accurate.

Lasso: Lasso performs feature selection by shrinking some coefficients to exactly zero. It removes redundant predictors when other correlated features already provide similar information.

Stability: Linear Regression's hours-watched coefficient has a population standard deviation of approximately 1.95 across the five samples, compared with approximately 0.90 for Ridge. Ridge therefore produces more stable coefficients when the predictors are correlated.

Revenue at risk: Revenue at risk is calculated by multiplying each test subscriber's churn probability by their predicted next-cycle recharge amount. The top-15 list is built from test-set subscribers whose outcomes are already known, so it illustrates the prioritisation method and is not a forward-looking evaluation.

Important: The test-set subscribers are used here because the assignment explicitly asks for a priority list from Part B's 480 test scores. This is a demonstration of the method, not a claim that those subscribers' future churn outcomes are unknown.
