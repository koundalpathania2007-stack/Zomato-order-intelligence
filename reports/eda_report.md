# Part A: Exploratory Data Analysis (EDA) Report

## 1. High-Level Summary
- **Total Clean Orders Analyzed:** 12,000
- **Overall Cancellation Rate:** 6.53%
- **Average Delivery ETA:** 53.9 minutes
- **Average Order Value:** ₹1018.38

## 2. Cancellation Drivers

### Weather Impact
| Weather Condition | Cancellation Rate (%) |
| :--- | :--- |
| Clear | 5.91% |
| Heavy_rain | 14.47% |
| Rain | 5.68% |

### City Breakdown
| City | Cancellation Rate (%) |
| :--- | :--- |
| Bengaluru | 6.50% |
| Delhi | 5.69% |
| Hyderabad | 6.31% |
| Mumbai | 7.39% |
| Pune | 6.63% |

### Peak Hour & Payment Insights
- **Peak Hour Cancellation Rate:** 6.71% vs Non-Peak: 6.42%
- **Payment Method Breakdown (`payment_mode`):**
  - CARD: 4.93%
  - COD: 13.46%
  - UPI: 5.00%
  - WALLET: 4.15%

## 3. Visual Artifacts
Key diagnostic plots saved at: `reports/eda_visualizations.png`
